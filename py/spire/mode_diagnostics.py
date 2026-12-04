"""Opt-in read-only optimizer and exposure accounting for eager PPO."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from .specialists import RoutedSpireNet, SharedHeadSpireNet


OBJECTIVES = ("policy", "value", "win", "floors", "hp", "removal")
LOSS_TERMS = (*OBJECTIVES, "entropy_bonus")


def distribution(values: np.ndarray) -> dict[str, float | int | None]:
    if not len(values):
        return {"count": 0, "mean": None, "p01": None, "p50": None, "p99": None}
    q = np.quantile(values, (0.01, 0.5, 0.99))
    return {"count": len(values), "mean": float(values.mean()),
            "p01": float(q[0]), "p50": float(q[1]), "p99": float(q[2])}


def parameter_partitions(model: nn.Module) -> dict[str, list[nn.Parameter]]:
    if isinstance(model, RoutedSpireNet):
        return {mode: list(expert.parameters()) for mode, expert in model.experts.items()}
    if not isinstance(model, SharedHeadSpireNet):
        return {"shared": list(model.parameters())}
    result: dict[str, list[nn.Parameter]] = {"shared": [], "combat_head": [], "macro_head": []}
    for name, parameter in model.named_parameters():
        prefix = name.partition(".")[0]
        if prefix in {"act_refs", "act_ctx", "act_score"}:
            result["combat_head"].append(parameter)
        elif prefix in {"macro_refs", "macro_ctx", "macro_score"}:
            result["macro_head"].append(parameter)
        else:
            result["shared"].append(parameter)
    return result


def norm(tensors: Sequence[Tensor]) -> float:
    if not tensors:
        return 0.0
    norms = [torch.linalg.vector_norm(tensor.detach().float()) for tensor in tensors]
    return float(torch.linalg.vector_norm(torch.stack(norms)))


class ModeDiagnostics:
    def __init__(self, model: nn.Module, in_combat: np.ndarray, advantage: np.ndarray,
                 normalized_advantage: Tensor, returns: np.ndarray, *, teacher_policy: bool = False,
                 stage_parameters: Mapping[str, list[nn.Parameter]] | None = None) -> None:
        self.mode = in_combat
        self.advantage, self.normalized_advantage = advantage, normalized_advantage.detach().cpu().numpy()
        self.returns = returns
        self.parameters = parameter_partitions(model)
        self.owners = {id(p): name for name, params in self.parameters.items() for p in params}
        self.initial = {id(p): p.detach().clone() for params in self.parameters.values() for p in params}
        self.stage_parameters = stage_parameters
        self.teacher_policy = teacher_policy
        self.objectives = (*OBJECTIVES, "teacher_policy") if teacher_policy else OBJECTIVES
        self.loss_terms = (*LOSS_TERMS, "teacher_policy") if teacher_policy else LOSS_TERMS
        self.backward = np.zeros((len(in_combat), len(self.objectives)), dtype=np.int32)
        self.applied = np.zeros_like(self.backward)
        self.value_only_backward = np.zeros(len(in_combat), dtype=np.int32)
        self.value_only_applied = np.zeros_like(self.value_only_backward)
        self.pending: list[tuple[np.ndarray, np.ndarray]] = []
        self.policy_stats: dict[bool, list[np.ndarray]] = {False: [], True: []}
        self.loss_sums = np.zeros((2, len(self.loss_terms)), dtype=np.float64)
        self.pending_loss_sums = np.zeros_like(self.loss_sums)
        self.applied_loss_sums = np.zeros_like(self.loss_sums)
        self.steps: list[dict] = []

    def micro(self, rows: np.ndarray, masks: Sequence[Tensor], statistics: Sequence[Tensor],
              losses: Sequence[Tensor], *, teacher_kl: Tensor | None = None,
              teacher_rows: Tensor | None = None) -> None:
        """Record one completed backward micro-batch using the original rollout row IDs."""
        if self.teacher_policy:
            assert teacher_kl is not None and teacher_rows is not None
            masks = (*masks, masks[0])
            statistics = (*statistics, teacher_kl)
            losses = (*losses, teacher_rows)
        mask = torch.stack(tuple(masks), dim=1).detach().cpu().numpy().astype(bool)
        stats = torch.stack(tuple(statistics), dim=1).detach().float().cpu().numpy()
        contributions = torch.stack(tuple(losses), dim=1).detach().float().cpu().numpy()
        self.backward[rows] += mask
        self.value_only_backward[rows] += mask[:, 1] & ~mask[:, 0]
        self.pending.append((rows, mask))
        for mode in (False, True):
            selected = self.mode[rows] == mode
            self.policy_stats[mode].append(stats[selected & mask[:, 0]])
            mode_losses = contributions[selected].sum(axis=0, dtype=np.float64)
            self.loss_sums[int(mode)] += mode_losses
            self.pending_loss_sums[int(mode)] += mode_losses

    def gradient_norms(self) -> dict[str, float]:
        return {name: norm([p.grad for p in params if p.grad is not None])
                for name, params in self.parameters.items()}

    def finish_minibatch(self, ok: bool, pre_clip: dict[str, float], global_norm: float | None,
                         max_norm: float | None, groups: Sequence[Mapping], *,
                         accepted_experts: tuple[str, ...] | None = None,
                         expert_caps: Mapping[str, float] | None = None) -> None:
        if ok:
            applied_modes = np.array([accepted_experts is None or name in accepted_experts
                                      for name in ("macro", "combat")])
            for rows, masks in self.pending:
                applied_rows = applied_modes[self.mode[rows].astype(np.intp)]
                self.applied[rows] += masks & applied_rows[:, None]
                self.value_only_applied[rows] += applied_rows & masks[:, 1] & ~masks[:, 0]
            self.applied_loss_sums[applied_modes] += self.pending_loss_sums[applied_modes]
        self.pending.clear()
        self.pending_loss_sums.fill(0)
        lrs: dict[str, list[float]] = {name: [] for name in self.parameters}
        if ok:
            for group in groups:
                active = {self.owners[id(p)] for p in group["params"] if p.grad is not None}
                for owner in active:
                    lrs[owner].append(float(group["lr"]))
        self.steps.append({
            "optimizer_step": ok, "applied_lrs": lrs,
            "accepted_experts": list(accepted_experts) if accepted_experts is not None else None,
            "pre_clip_grad_norm": {name: value if np.isfinite(value) else None for name, value in pre_clip.items()},
            "post_clip_grad_norm": self.gradient_norms() if ok else {},
            "expert_grad_clip_caps": dict(expert_caps or {}),
            "global_pre_clip_norm": global_norm,
            "global_clip_factor": min(1.0, max_norm / (global_norm + 1e-6))
            if ok and global_norm is not None and max_norm is not None else None,
        })

    def result(self) -> dict:
        modes = {}
        for combat, name in ((True, "combat"), (False, "macro")):
            mask = self.mode == combat
            rows = self.backward[mask]
            applied = self.applied[mask]
            statistics = (np.concatenate(self.policy_stats[combat])
                          if self.policy_stats[combat] else np.zeros((0, 4 + self.teacher_policy), dtype=np.float32))
            mode_index = int(combat)
            modes[name] = {
                "unique_backward": dict(zip(self.objectives, np.count_nonzero(rows, axis=0).tolist())),
                "backward_exposures": dict(zip(self.objectives, rows.sum(axis=0).tolist())),
                "unique_applied": dict(zip(self.objectives, np.count_nonzero(applied, axis=0).tolist())),
                "applied_exposures": dict(zip(self.objectives, applied.sum(axis=0).tolist())),
                "value_only": {
                    "unique_backward": int(np.count_nonzero(self.value_only_backward[mask])),
                    "backward_exposures": int(self.value_only_backward[mask].sum()),
                    "unique_applied": int(np.count_nonzero(self.value_only_applied[mask])),
                    "applied_exposures": int(self.value_only_applied[mask].sum()),
                },
                "weighted_loss_sums": dict(zip(self.loss_terms, self.loss_sums[mode_index].tolist())),
                "applied_weighted_loss_sums": dict(zip(self.loss_terms, self.applied_loss_sums[mode_index].tolist())),
                "advantage_input": distribution(self.advantage[mask]),
                "advantage_after_normalization": distribution(self.normalized_advantage[mask]),
                "return": distribution(self.returns[mask]),
                "approximate_kl": distribution(statistics[:, 0]),
                "importance_ratio": distribution(statistics[:, 1]),
                "clip_rate": float(statistics[:, 2].mean()) if len(statistics) else None,
                "behavior_entropy": distribution(statistics[:, 3]),
            }
            if self.teacher_policy:
                modes[name]["teacher_policy_kl"] = distribution(statistics[:, 4])
        partitions = {name: {
            "optimizer_steps": sum(name in step["accepted_experts"] if step["accepted_experts"] is not None
                                   else bool(step["applied_lrs"][name]) for step in self.steps),
            "parameter_displacement_l2": norm([p.detach() - self.initial[id(p)] for p in params]),
        } for name, params in self.parameters.items()}
        result = {"modes": modes, "partitions": partitions, "minibatches": self.steps}
        if self.stage_parameters is not None:
            result["parameter_stage"] = {
                name: {"trainable_parameters": sum(p.numel() for p in params if p.requires_grad),
                       "parameter_displacement_l2": norm([p.detach() - self.initial[id(p)] for p in params])}
                for name, params in self.stage_parameters.items()
            }
        return result
