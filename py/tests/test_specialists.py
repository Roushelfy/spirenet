from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from spire.actor import TorchPolicy
from spire.learner import Learner, PPOConfig, _Accum
from spire.model import ModelConfig, SpireNet
from spire.proto import parse_frame
from spire.rollout import GAEConfig, SegmentEnd, gae
from spire.schema import G, Kind
from spire.specialists import RoutedSpireNet, SharedHeadSpireNet
from spire.synth import FrameGen, random_frame
from spire.tokenize import Ent, Tokenizer
from spire.vocab import Vocab
from test_rollout import make_segment


def make_model(tok: Tokenizer) -> SpireNet:
    cfg = ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=8, d_cond=8, d_static=16)
    return SpireNet(tok.layout, cfg)


def test_mixed_batch_ownership_and_initial_parity(vocab: Vocab, gen: FrameGen) -> None:
    tok = Tokenizer(vocab)
    rng = np.random.default_rng(9)
    mode_slot = tok.layout.slot(Ent.GLOBAL, G.IN_COMBAT)
    samples = [tok.encode(parse_frame(random_frame(gen, rng, kind, n_seats=1)))
               for kind in (Kind.MAP, Kind.CARD_SELECT, Kind.REWARD, Kind.COMBAT)]
    # Nested card selection belongs to the active combat despite its decision kind.
    for sample, mode in zip(samples, (0, 1, 0, 1)):
        sample.raw[0, mode_slot] = mode
    original = make_model(tok).eval()
    pair = RoutedSpireNet(copy.deepcopy(original), copy.deepcopy(original)).eval()
    device = torch.device("cpu")
    with torch.no_grad():
        expected = original(tok.collate(samples))
        actual = pair.forward_samples(tok, samples, device)
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key])
        pair.experts["combat"].aux_head[-1][-1].bias[0].add_(3)
        changed = pair.forward_samples(tok, samples, device)
    torch.testing.assert_close(changed["pwin_logit"] - actual["pwin_logit"], torch.tensor([0., 3., 0., 3.]))
    single_policy = TorchPolicy(original, tok, mode="greedy")
    routed_policy = TorchPolicy(pair, tok, mode="greedy")
    counts = np.array([sample.n_actions for sample in samples])
    expected_policy = single_policy.finish(single_policy.launch(samples, counts))
    routed = routed_policy.finish(routed_policy.launch(samples, counts))
    np.testing.assert_array_equal(routed.actions, expected_policy.actions)
    np.testing.assert_allclose(routed.logp, expected_policy.logp, atol=1e-6)


def test_expert_optimizer_and_ema_are_independent(vocab: Vocab, tmp_path: Path) -> None:
    tok = Tokenizer(vocab)
    original = make_model(tok)
    pair = RoutedSpireNet(original, copy.deepcopy(original))
    learner = Learner(pair, tok, device="cpu", fast=False)
    macro_before = copy.deepcopy(pair.experts["macro"].state_dict())
    ema_before = copy.deepcopy(learner.ema.experts["macro"].state_dict())
    optimizers = learner.opt.by_expert
    combat_bias = pair.experts["combat"].aux_head[-1][-1].bias
    old_combat = combat_bias.detach().clone()
    combat_bias.sum().backward()
    _, accepted, _ = learner.opt.prepare_step(learner.cfg.grad_clip)
    assert accepted == ("combat",)
    learner.opt.step(accepted)
    learner._ema_step(accepted_experts=accepted)
    assert not torch.equal(old_combat, combat_bias)
    assert optimizers["combat"].state and not optimizers["macro"].state
    assert learner.expert_ema_steps == {"combat": 1, "macro": 0}
    for name, tensor in pair.experts["macro"].state_dict().items():
        torch.testing.assert_close(tensor, macro_before[name], atol=0, rtol=0)
        torch.testing.assert_close(learner.ema.experts["macro"].state_dict()[name], ema_before[name], atol=0, rtol=0)

    checkpoint = tmp_path / "experts.pt"
    learner.save(checkpoint)
    fresh = Learner(RoutedSpireNet(make_model(tok), make_model(tok)), tok, device="cpu", fast=False)
    fresh.load(checkpoint)
    torch.testing.assert_close(fresh.model.state_dict(), learner.model.state_dict())
    torch.testing.assert_close(fresh.ema.state_dict(), learner.ema.state_dict())
    torch.testing.assert_close(fresh.opt.state_dict(), learner.opt.state_dict())
    assert fresh.expert_ema_steps == learner.expert_ema_steps


def test_combat_learning_rate_scale_survives_checkpoint_and_kl_guard(vocab: Vocab, tmp_path: Path) -> None:
    tok = Tokenizer(vocab)
    cfg = PPOConfig(lr=0.004, combat_expert_lr_mult=0.5, kl_lr_target=0.004)
    with pytest.raises(ValueError, match="independent combat and macro experts"):
        Learner(make_model(tok), tok, cfg=cfg, device="cpu", fast=False)
    pair = RoutedSpireNet(make_model(tok), make_model(tok))
    learner = Learner(pair, tok, cfg=cfg, device="cpu", fast=False)
    for expert, expected in (("combat", 0.002), ("macro", 0.004)):
        assert all(g["lr"] == expected for g in learner.opt.by_expert[expert].param_groups)
    learner._minibatch_lr(torch.tensor(0.008), _Accum(learner.device))
    for expert, expected in (("combat", 0.001), ("macro", 0.002)):
        assert all(float(g["lr"]) == pytest.approx(expected) for g in learner.opt.by_expert[expert].param_groups)
    checkpoint = tmp_path / "combat-learning-rate.pt"
    learner.save(checkpoint)
    fresh = Learner(RoutedSpireNet(make_model(tok), make_model(tok)), tok, cfg=cfg, device="cpu", fast=False)
    fresh.load(checkpoint)
    for expert, expected in (("combat", 0.002), ("macro", 0.004)):
        assert all(g["lr"] == expected for g in fresh.opt.by_expert[expert].param_groups)


def test_shared_head_parity_and_routing(vocab: Vocab, gen: FrameGen) -> None:
    tok = Tokenizer(vocab)
    rng = np.random.default_rng(12)
    slot = tok.layout.slot(Ent.GLOBAL, G.IN_COMBAT)
    frames = [parse_frame(random_frame(gen, rng, Kind.CARD_SELECT, n_seats=1)) for _ in range(2)]
    samples = [tok.encode(frame) for frame in frames]
    samples[0].raw[0, slot] = 0
    samples[1].raw[0, slot] = 1
    batch = tok.collate(samples)
    original = make_model(tok).eval()
    shared = SharedHeadSpireNet(tok.layout, original.config).eval()
    shared.load_initial_ema(original.state_dict())
    expected = original(batch)
    actual = shared(batch)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], atol=0, rtol=0)
    mask = actual["logits"].isfinite()
    with torch.no_grad():
        shared.macro_score[-1].weight.neg_()
    changed = shared(batch)
    torch.testing.assert_close(changed["logits"][0][mask[0]], -actual["logits"][0][mask[0]])
    torch.testing.assert_close(changed["logits"][1], actual["logits"][1])
    torch.testing.assert_close(changed["value"], actual["value"])
    changed["logits"][0][mask[0]].sum().backward()
    assert torch.count_nonzero(shared.act_score[-1].weight.grad) == 0
    assert torch.count_nonzero(shared.macro_score[-1].weight.grad) > 0


def test_gae_bootstraps_at_mode_handoffs() -> None:
    segment = make_segment(np.random.default_rng(3), 4, SegmentEnd.CUT)
    segment.combat_id[:] = [-1, 0, 0, -1]
    segment.rewards[:] = [1, 2, 3, 4]
    segment.values[:] = [7, 9, 11, 20]
    segment.bootstrap_value = 12  # the cut's first unseen frame is the next combat
    cfg = GAEConfig(gamma=0.5, macro_micro=True, lam_macro=0, lam_micro=0, stitch_segments=True)
    _, returns = gae([segment], cfg)
    np.testing.assert_allclose(returns, [5.25, 7.5, 13, 10])
    segment.end = SegmentEnd.TERMINAL
    _, terminal_returns = gae([segment], cfg)
    np.testing.assert_allclose(terminal_returns, [5.25, 7.5, 13, 4])


def test_cuda_eager_readback_matches_blocking(vocab: Vocab, gen: FrameGen) -> None:
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("CUDA eager readback requires a GPU")
    tok = Tokenizer(vocab)
    rng = np.random.default_rng(712)
    kinds = (Kind.MAP, Kind.COMBAT, Kind.REWARD, Kind.CARD_SELECT, Kind.COMBAT)
    frames = [parse_frame(random_frame(gen, rng, k, n_seats=1)) for k in kinds]
    enc = tok.encode_batch(frames)
    samples = enc.samples()
    slot = tok.layout.slot(Ent.GLOBAL, G.IN_COMBAT)
    for sample, mode in zip(samples, (0, 1, 0, 1, 1)):
        sample.raw[0, slot] = mode
    counts = np.array([s.n_actions for s in samples])
    single = make_model(tok).cuda().eval()
    pair = RoutedSpireNet(copy.deepcopy(single), copy.deepcopy(single)).eval()
    opt = dict(mode="sample", use_graphs=False, seed=28, combat_temperature=0.85,
               exploration_by_kind=((int(Kind.MAP), 0.1),), exploration_choice_uniform=True,
               include_pwin=True, high_priority=True)
    for net in (single, pair):
        blocking = TorchPolicy(net, tok, **opt)
        async_policy = TorchPolicy(net, tok, eager_async=True, **opt)
        block_launches = [blocking.launch_encoded(enc, 0, len(samples), counts) for _ in range(3)]
        async_launches = [async_policy.launch_encoded(enc, 0, len(samples), counts) for _ in range(3)]
        assert all(h.event is not None and h.out.is_pinned() for h in async_launches)
        for normal, scheduled in zip(block_launches, async_launches):
            expected, observed = blocking.finish(normal), async_policy.finish(scheduled)
            np.testing.assert_array_equal(np.isfinite(observed.logits), np.isfinite(expected.logits))
            np.testing.assert_array_equal(observed.actions, expected.actions)
            for name in ("logits", "logp_all", "logp", "value", "pwin_logit"):
                np.testing.assert_allclose(getattr(observed, name), getattr(expected, name), atol=0, rtol=0)


def test_cuda_routed_graphs_preserve_policy_probabilities(vocab: Vocab, gen: FrameGen) -> None:
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("routed graphs require CUDA")
    tok = Tokenizer(vocab)
    rng = np.random.default_rng(29)
    kinds = (Kind.MAP, Kind.COMBAT, Kind.REWARD, Kind.CARD_SELECT, Kind.COMBAT, Kind.MAP)
    frames = [parse_frame(random_frame(gen, rng, k, n_seats=1)) for k in kinds]
    enc = tok.encode_batch(frames)
    samples = enc.samples()
    slot = tok.layout.slot(Ent.GLOBAL, G.IN_COMBAT)
    for sample, mode in zip(samples, (0, 1, 0, 1, 1, 0)):
        sample.raw[0, slot] = mode
    counts = np.array([x.n_actions for x in samples])
    pair = RoutedSpireNet(make_model(tok), make_model(tok)).cuda().eval()
    opt = dict(mode="sample", seed=117, combat_temperature=0.85, route_min_group=3, route_max_batch=4,
               exploration_by_kind=((int(Kind.MAP), 0.2),), exploration_choice_uniform=True,
               include_pwin=True, high_priority=True)
    eager = TorchPolicy(pair, tok, use_graphs=False, **opt)
    graphed = TorchPolicy(pair, tok, use_graphs=True, **opt)
    first_seen = graphed.launch_encoded(enc, 0, len(samples), counts)
    pending = graphed.launch_encoded(enc, 0, len(samples), counts)
    for handle in (first_seen, pending):
        reference = eager.finish(eager.launch_encoded(enc, 0, len(samples), counts))
        result = graphed.finish(handle)
        legal = np.isfinite(reference.logits)
        np.testing.assert_array_equal(np.isfinite(result.logits), legal)
        np.testing.assert_allclose(result.logp_all[legal], reference.logp_all[legal], atol=0.008, rtol=0)
        np.testing.assert_allclose(np.where(legal, np.exp(result.logp_all), 0).sum(1), 1, atol=1e-6)
        np.testing.assert_array_equal(result.actions, reference.actions)
        np.testing.assert_allclose(result.logp, result.logp_all[np.arange(len(samples)), result.actions], atol=0)
        np.testing.assert_allclose(result.value, reference.value, atol=0.008, rtol=0)
    with torch.no_grad():
        pair.experts["macro"].aux_head[-1][-1].bias[0].add_(1.0)
    third = graphed.finish(graphed.launch_encoded(enc, 0, len(samples), counts))
    np.testing.assert_allclose(third.pwin_logit - result.pwin_logit, [1, 0, 1, 0, 0, 1], atol=0.003)
    stats = graphed.route_graph_stats()
    assert all(0 < data['captures'] < data['batches'] for data in stats.values())
