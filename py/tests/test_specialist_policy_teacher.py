from __future__ import annotations

import copy
from dataclasses import replace

import pytest
import torch

from spire.kickstart import policy_teacher_kl
from spire.learner import Learner
from test_specialist_update_controls import capture_part, learner_with_pair, minibatch, rollout


def with_teacher(base, teacher, coefficient, *, digest="test-teacher"):
    cfg = replace(base.cfg, policy_teacher="A0.pt", policy_teacher_coef=coefficient)
    return Learner(copy.deepcopy(base.model), base.tokenizer, cfg, device="cpu", fast=False, teacher=teacher,
                   teacher_sha256=digest, mode_diagnostics=True)


def test_teacher_kl_has_zero_gradient_on_identical_legal_policies():
    logits = torch.tensor([[0.4, -0.2, float("-inf")], [float("-inf"), 1.1, float("-inf")]], requires_grad=True)
    kl, _ = policy_teacher_kl(logits, logits.detach())
    torch.testing.assert_close(kl, torch.zeros_like(kl), rtol=0, atol=0)
    kl.sum().backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits), rtol=0, atol=1e-7)


def test_zero_coefficient_preserves_the_matched_update(vocab, gen):
    plain = learner_with_pair(vocab)
    teacher = copy.deepcopy(plain.model.experts["macro"])
    treated = with_teacher(plain, teacher, 0.0)
    calls = []
    rb = rollout(plain, gen, ("combat", "macro"))
    with teacher.register_forward_pre_hook(lambda *_: calls.append(True)):
        plain_metrics = minibatch(plain, rb)
        treated_metrics = minibatch(treated, rb)
    assert not calls
    assert plain_metrics == treated_metrics
    for mode in ("combat", "macro"):
        torch.testing.assert_close(capture_part(plain, mode), capture_part(treated, mode), atol=0, rtol=0)
    assert plain.state()["counters"]["expert_ema_steps"] == treated.state()["counters"]["expert_ema_steps"]


def test_mixed_teacher_rows_keep_order_mask_and_apply_only_to_accepted_experts(vocab, gen, tmp_path):
    base = learner_with_pair(vocab)
    teacher = copy.deepcopy(base.model.experts["macro"])
    with torch.no_grad():
        teacher.act_score[-1].weight.mul_(-30)
    treated = with_teacher(base, teacher, 0.05)
    rb = rollout(treated, gen, ("macro", "combat", "macro", "combat"))
    before = copy.deepcopy(teacher.state_dict())
    with torch.no_grad():
        routed = treated._forward(treated.model, rb.samples, teacher)
        teacher_batch = treated.tokenizer.collate(rb.samples)
        reference_logits = teacher(teacher_batch)["logits"]
    assert torch.equal(torch.isfinite(routed["logits"]), torch.isfinite(routed["teacher_logits"]))
    torch.testing.assert_close(routed["teacher_logits"], reference_logits, atol=1e-7, rtol=1e-5)

    matched = with_teacher(base, copy.deepcopy(teacher), 0.0)
    minibatch(matched, rb)
    minibatch(treated, rb)
    for mode in ("combat", "macro"):
        assert any(not torch.equal(left, right) for left, right in
                   zip(treated.model.experts[mode].parameters(), matched.model.experts[mode].parameters(), strict=True))
    combat_before = capture_part(treated, "combat")
    result = minibatch(treated, rb, blocked=frozenset({"combat"}))
    assert result["minibatches"][0]["accepted_experts"] == ["macro"]
    for mode, expected_applied in (("combat", 0), ("macro", 2)):
        metrics = result["modes"][mode]
        assert metrics["teacher_policy_kl"]["count"] == 2
        assert metrics["teacher_policy_kl"]["mean"] > 0
        assert metrics["backward_exposures"]["teacher_policy"] == 2
        assert metrics["applied_exposures"]["teacher_policy"] == expected_applied
        weighted = metrics["weighted_loss_sums"]["teacher_policy"]
        assert weighted == pytest.approx(0.05 * 2 * metrics["teacher_policy_kl"]["mean"] / len(rb))
        assert metrics["applied_weighted_loss_sums"]["teacher_policy"] == (weighted if expected_applied else 0)
    torch.testing.assert_close(capture_part(treated, "combat"), combat_before, atol=0, rtol=0)
    torch.testing.assert_close(teacher.state_dict(), before, atol=0, rtol=0)
    assert all(parameter.grad is None and not parameter.requires_grad for parameter in teacher.parameters())
    assert not teacher.training

    checkpoint = tmp_path / "routed.pt"
    treated.save(checkpoint)
    resumed = with_teacher(base, copy.deepcopy(teacher), 0.05)
    resumed.load(checkpoint)
    minibatch(treated, rb)
    minibatch(resumed, rb)
    for mode in ("combat", "macro"):
        torch.testing.assert_close(capture_part(treated, mode), capture_part(resumed, mode), atol=0, rtol=0)
    with pytest.raises(ValueError, match="teacher checkpoint identity changed"):
        with_teacher(base, copy.deepcopy(teacher), 0.05, digest="other-teacher").load(checkpoint)


def test_teacher_legal_mask_mismatch_fails_before_adam_step(vocab, gen):
    base = learner_with_pair(vocab)
    teacher = copy.deepcopy(base.model.experts["macro"])
    treated = with_teacher(base, teacher, 0.05)
    rb = rollout(treated, gen, ("combat", "macro"))

    def restrict(_model, _inputs, output):
        output["logits"][0, 0] = float("-inf")

    with teacher.register_forward_hook(restrict), pytest.raises(ValueError, match="legal action mask"):
        minibatch(treated, rb)
    assert treated.expert_ema_steps == {"combat": 0, "macro": 0}
    assert all(not optimizer.state for optimizer in treated.opt.by_expert.values())
