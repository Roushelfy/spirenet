from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest
import torch

from spire.learner import FileWeightPublisher, FileWeightSource, Learner, PPOConfig, _Accum
from spire.mode_diagnostics import ModeDiagnostics
from spire.proto import parse_frame
from spire.rollout import SegmentEnd, build_batch
from spire.schema import G, Kind
from spire.specialists import RoutedSpireNet
from spire.synth import random_frame
from spire.tokenize import Ent, Tokenizer
from test_rollout import make_segment
from test_specialists import make_model


def learner_with_pair(vocab, control="global"):
    tokenizer = Tokenizer(vocab)
    net = make_model(tokenizer)
    cfg = PPOConfig(lr=0.004, kl_lr_target=0.004 if control == "expert-kl-lr" else None,
                    weight_decay=0.1, expert_update_control=control)
    return Learner(RoutedSpireNet(net, copy.deepcopy(net)), tokenizer, cfg, device="cpu", fast=False)


def rollout(learner, gen, modes):
    rng = np.random.default_rng(43)
    tokenizer = learner.tokenizer
    segment = make_segment(rng, len(modes), SegmentEnd.TERMINAL)
    segment.win = np.zeros(len(modes), np.float32)
    segment.win_mask = np.ones(len(modes), bool)
    segment.floors_left = np.zeros(len(modes), np.float32)
    segment.hp_post = np.zeros(len(modes), np.float32)
    segment.hp_mask = np.zeros(len(modes), bool)
    slot = tokenizer.layout.slot(Ent.GLOBAL, G.IN_COMBAT)
    for i, name in enumerate(modes):
        kind = Kind.COMBAT if name == "combat" else Kind.REWARD
        sample = tokenizer.encode(parse_frame(random_frame(gen, rng, kind, n_seats=1)))
        sample.raw[0, slot] = name == "combat"
        segment.samples[i] = sample
        segment.combat_id[i] = 0 if name == "combat" else -1
        segment.kinds[i] = kind
        segment.n_legal[i] = sample.n_actions
    return build_batch([segment], learner.cfg.gae, learner.version)


def minibatch(learner, rb, *, blocked=frozenset(), stats=None):
    training = learner._tensors(rb)
    diagnostics = ModeDiagnostics(learner.model, rb.in_combat, rb.advantages, training.adv, rb.returns,
                                  teacher_policy=learner.policy_teacher is not None)
    stats = _Accum(learner.device) if stats is None else stats
    learner._minibatch(rb.samples, np.arange(len(rb)), None, training, stats, 0,
                       diagnostics=diagnostics, blocked_experts=blocked)
    return diagnostics.result()


def capture_part(learner, name):
    return copy.deepcopy((list(learner.model.experts[name].buffers()), learner.model.experts[name].state_dict(),
                          list(learner.ema.experts[name].buffers()), learner.ema.experts[name].state_dict(),
                          learner.opt.by_expert[name].state_dict(), learner.expert_ema_steps[name]))


@pytest.mark.parametrize(("modes", "blocked", "accepted"), [
    (("combat",), (), ("combat",)),
    (("macro",), (), ("macro",)),
    (("combat", "macro"), (), ("combat", "macro")),
    (("combat", "macro"), ("combat",), ("macro",)),
    (("combat", "macro"), ("combat", "macro"), ()),
])
def test_accepted_experts_control_adam_ema_and_exposures(vocab, gen, modes, blocked, accepted):
    learner = learner_with_pair(vocab, "expert-clip")
    minibatch(learner, rollout(learner, gen, ("combat", "macro")))
    names = ("combat", "macro")
    before = {name: capture_part(learner, name) for name in names}
    for name in names:
        assert any(torch.count_nonzero(state["exp_avg"]) for state in learner.opt.by_expert[name].state.values())
    result = minibatch(learner, rollout(learner, gen, modes), blocked=frozenset(blocked))
    step = result["minibatches"][0]
    assert step["accepted_experts"] == list(accepted)
    expected_caps = dict.fromkeys(accepted, learner.cfg.grad_clip / math.sqrt(len(accepted))) if accepted else {}
    assert step["expert_grad_clip_caps"] == expected_caps
    for name in names:
        row = result["modes"][name]
        assert row["backward_exposures"]["value"] == int(name in modes)
        assert row["applied_exposures"]["value"] == int(name in accepted)
        assert result["partitions"][name]["optimizer_steps"] == int(name in accepted)
        if name in accepted:
            assert learner.expert_ema_steps[name] == 2
            assert step["post_clip_grad_norm"][name] <= step["expert_grad_clip_caps"][name] + 1e-6
        else:
            torch.testing.assert_close(capture_part(learner, name), before[name], rtol=0, atol=0)
            assert all(p.grad is None for p in learner.model.experts[name].parameters())


def test_nonfinite_gradient_rejects_the_complete_minibatch_even_if_expert_is_blocked(vocab, gen):
    learner = learner_with_pair(vocab, "expert-clip")
    rb = rollout(learner, gen, ("combat", "macro"))
    minibatch(learner, rb)
    before = {name: capture_part(learner, name) for name in ("combat", "macro")}
    bias = learner.model.experts["combat"].aux_head[-1][-1].bias
    with bias.register_hook(lambda gradient: torch.full_like(gradient, torch.nan)):
        result = minibatch(learner, rb, blocked=frozenset({"combat"}))
    assert result["minibatches"][0]["accepted_experts"] == []
    assert result["modes"]["macro"]["backward_exposures"]["value"] == 1
    assert result["modes"]["macro"]["applied_exposures"]["value"] == 0
    for name in before:
        torch.testing.assert_close(capture_part(learner, name), before[name], rtol=0, atol=0)


def test_expert_kl_scales_retain_independently_and_reset(vocab):
    learner = learner_with_pair(vocab, "expert-kl-lr")
    stats = _Accum(learner.device)

    def rates(acc, macro, combat):
        learner._minibatch_expert_lr(torch.tensor(0.02), torch.tensor([macro, combat]), acc, ("combat", "macro"))
        acc.minibatches += 1
        return [float(learner.opt.by_expert[name].param_groups[0]["lr"]) for name in ("macro", "combat")]

    assert rates(stats, (0.04, 2), (0.001, 1)) == pytest.approx([0.0008, 0.004])
    assert rates(stats, (0., 0), (0.016, 1)) == pytest.approx([0.0008, 0.001])
    assert rates(stats, (0.001, 1), (0.001, 1)) == pytest.approx([0.0008, 0.001])
    assert rates(_Accum(learner.device), (0., 0), (0.001, 1)) == pytest.approx([0.004, 0.004])


def test_expert_kl_uses_policy_rows_and_value_only_expert_keeps_stepping(vocab, gen, tmp_path):
    learner = learner_with_pair(vocab, "expert-kl-lr")
    rb = rollout(learner, gen, ("combat", "macro"))
    rb.n_legal[1] = 1
    result = minibatch(learner, rb)
    combat = result["modes"]["combat"]
    macro = result["modes"]["macro"]
    lrs = result["minibatches"][0]["applied_lrs"]
    assert combat["approximate_kl"]["count"] == 1
    assert macro["approximate_kl"]["count"] == 0 and macro["approximate_kl"]["mean"] is None
    assert macro["applied_exposures"]["policy"] == 0 and macro["applied_exposures"]["value"] == 1
    assert macro["value_only"] == dict.fromkeys(
        ("unique_backward", "backward_exposures", "unique_applied", "applied_exposures"), 1
    )
    combat_scale = min(1., learner.cfg.kl_lr_target / combat["approximate_kl"]["mean"])
    assert lrs["combat"] == pytest.approx([learner.cfg.lr * combat_scale] * len(lrs["combat"]))
    assert lrs["macro"] == pytest.approx([learner.cfg.lr] * len(lrs["macro"]))

    checkpoint = tmp_path / "expert-kl.pt"
    learner.save(checkpoint)
    resumed = learner_with_pair(vocab, "expert-kl-lr")
    resumed.load(checkpoint)
    minibatch(learner, rb)
    minibatch(resumed, rb)
    for name in ("combat", "macro"):
        torch.testing.assert_close(capture_part(resumed, name), capture_part(learner, name), rtol=0, atol=0)


def test_pair_clock_metadata_and_lag_survive_resume(vocab, gen, tmp_path):
    learner = learner_with_pair(vocab)
    directory = tmp_path / "published"
    learner.publisher = FileWeightPublisher(directory)
    learner.version = 3
    learner.expert_ema_steps = {"combat": 5, "macro": 1}
    learner.publish()
    learner.version = 4
    learner.expert_ema_steps = {"combat": 7, "macro": 1}
    learner.publish()
    pointer = json.loads((directory / "LATEST").read_text())
    publication = torch.load(directory / pointer["file"], weights_only=True)
    assert pointer["version"] == publication["version"] == 4
    assert pointer["expert_ema_steps"] == publication["expert_ema_steps"] == {"combat": 7, "macro": 1}
    version, weights = FileWeightSource(directory).poll(3)
    assert version == 4
    torch.testing.assert_close(weights, learner.acting_state_dict())

    rb = rollout(learner, gen, ("combat", "macro", "combat", "macro"))
    rb.staleness[:] = [1, 0, 2, 1]
    kept = np.array([0, 1, 2])
    policy_keep = np.array([True, False, True, True])
    expected = learner._mode_inputs(rb, rb.in_combat, kept, policy_keep)
    combat, macro = expected["modes"]["combat"], expected["modes"]["macro"]
    assert combat["accepted_rows"] == combat["older_pair_version_rows"] == 2
    assert combat["expert_clock_unobserved_rows"] == 1
    assert combat["pair_version_lag"]["mean"] == 1.5
    assert combat["expert_update_clock_lag"]["combat"]["mean"] == 2.0
    assert combat["expert_update_clock_lag"]["macro"]["mean"] == 0.0
    assert macro["matched_pair_version_rows"] == macro["confidence_dropped_rows"] == 1
    assert macro["confidence_policy_filtered_rows"] == 1

    checkpoint = tmp_path / "learner.pt"
    learner.save(checkpoint)
    restored = learner_with_pair(vocab)
    restored.load(checkpoint)
    assert restored._mode_inputs(rb, rb.in_combat, kept, policy_keep) == expected
