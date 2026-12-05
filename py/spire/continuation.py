"""Registered, exact-budget forks from full PPO checkpoints."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import nn

from .model import SpireNet
from .specialists import RoutedSpireNet

if TYPE_CHECKING:
    from .learner import Learner

ARMS = ("C-CONT", "C-UNFREEZE10", "A1-CONT")
BOUNDARY = 100_000
MILESTONES = (BOUNDARY, 250_000, 500_000, 1_000_000)
SUFFIX = ("blocks.6.", "blocks.7.", "out_norm.", "act_refs.", "act_ctx.", "act_score.", "val_dist.", "aux_head.")
ROUND_PROTOCOL = "c_continuation_round_v1"
EXPERTS = ("combat", "macro")
STAGES = ("all", "suffix_only", "frozen")


def file_sha256(path: str | Path) -> str:
    with open(path, "rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def object_sha256(value: Any) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def ownership(name: str) -> tuple[str, str]:
    root, expert, relative = name.split(".", 2)
    if root != "experts" or expert not in ("combat", "macro"):
        raise ValueError(f"Unexpected C tensor owner: {name}")
    scope = "suffix" if relative.startswith(SUFFIX) else "prefix"
    return expert, scope


def tensor_manifest(model: nn.Module) -> dict:
    routed = isinstance(model, RoutedSpireNet)
    if routed:
        if tuple(model.experts) != ("combat", "macro"):
            raise ValueError("Continuation requires the existing combat/macro pair")
        experts = tuple(model.experts.values())
    elif type(model) is SpireNet:
        experts = (model,)
    else:
        raise ValueError("Continuation requires the native SpireNet or C pair")
    for expert in experts:
        if len(expert.blocks) != 8 or expert.val_dist is None or expert.value_head is not None:
            raise ValueError("Continuation requires the registered eight-layer distributional-value model")

    def records(tensors, *, persistent) -> list[dict]:
        result = []
        for name, tensor in tensors:
            owner, stage = ownership(name) if routed else ("shared", "all")
            result.append({"name": name, "shape": list(tensor.shape), "dtype": str(tensor.dtype),
                           "count": tensor.numel(), "owner": owner, "stage": stage,
                           "persistent": name in persistent})
        return result

    persisted = model.state_dict().keys()
    return {"architecture": "combat_macro" if routed else "shared",
            "parameters": records(model.named_parameters(), persistent=persisted),
            "buffers": records(model.named_buffers(), persistent=persisted)}


def stream_seeds(seed: int) -> dict[str, int]:
    labels = ("torch", "shuffle", "confidence")
    children = np.random.SeedSequence((seed, 0x434F4E54)).spawn(len(labels))
    return {"actor_environment": seed} | {
        label: int(child.generate_state(1, dtype=np.uint64)[0]) & ((1 << 63) - 1)
        for label, child in zip(labels, children, strict=True)
    }


def fork_rng(learner: Learner, streams: Mapping[str, int]) -> None:
    torch.manual_seed(streams["torch"])
    learner.rng = np.random.default_rng(streams["shuffle"])
    learner.confident_seed = streams["confidence"]


class ParameterStage:
    """The original optimizer groups stay intact across freezing and unfreezing."""

    def __init__(self, model: RoutedSpireNet, ema: RoutedSpireNet, *, frozen: bool = False,
                 experts: Mapping[str, str] | None = None) -> None:
        stages = dict(experts) if experts is not None else dict.fromkeys(model.experts, "suffix_only" if frozen else "all")
        if stages.keys() != model.experts.keys() or any(stage not in STAGES for stage in stages.values()):
            raise ValueError("A parameter stage requires an explicit supported schedule for both experts")
        self.frozen_experts = frozenset(name for name, stage in stages.items() if stage == "frozen")

        def is_frozen(name: str) -> bool:
            owner, scope = ownership(name)
            return stages[owner] == "frozen" or (stages[owner] == "suffix_only" and scope == "prefix")

        self.partitions: dict[str, list[nn.Parameter]] = {
            f"{expert}_{scope}": [] for expert in model.experts for scope in ("prefix", "suffix")
        }
        self.frozen_buffers: list[tuple[str, torch.Tensor, int]] = []
        self.frozen_parameters = frozenset(
            name for name, _ in model.named_parameters() if is_frozen(name)
        )
        self.frozen_ema_buffers = frozenset(
            name for name, _ in model.named_buffers() if is_frozen(name)
        )
        for name, parameter in model.named_parameters():
            self.partitions["_".join(ownership(name))].append(parameter)
            parameter.requires_grad_(name not in self.frozen_parameters)
            parameter.grad = None
        for root, net in (("online", model), ("ema", ema)):
            for name, buffer in net.named_buffers():
                if name in self.frozen_ema_buffers:
                    self.frozen_buffers.append((f"{root}.{name}", buffer, buffer._version))

    def verify(self) -> None:
        for parameters in self.partitions.values():
            if any(not param.requires_grad and param.grad is not None for param in parameters):
                raise RuntimeError("A frozen C parameter acquired a gradient")
        for name, buffer, version in self.frozen_buffers:
            if buffer._version != version:
                raise RuntimeError(f"Frozen stage altered buffer {name}")


@dataclass(frozen=True)
class Branch:
    path: Path
    sha256: str
    spec: dict

    @classmethod
    def load(cls, path: str | Path, seed: int, routed: bool) -> Branch:
        spec_path = Path(path)
        raw = spec_path.read_bytes()
        spec = json.loads(raw)
        if spec.get("mode") == ROUND_PROTOCOL:
            result = RoundBranch(spec_path, sha256(raw).hexdigest(), spec)
            result.validate(seed, routed)
            return result
        if (spec["arm"] not in ARMS or spec["seed"] != seed or routed != (spec["arm"] != "A1-CONT")
                or spec["milestones"] != list(MILESTONES) or spec["streams"] != stream_seeds(seed)):
            raise ValueError("Continuation metadata disagrees with the registered arm, seed or budget")
        return cls(spec_path, sha256(raw).hexdigest(), spec)

    @property
    def stops(self) -> tuple[int, ...]:
        return MILESTONES

    def registered_base_lr(self, fresh_parent: bool) -> tuple[float, float] | None:
        return None

    def stage(self, decisions: int) -> str:
        return "suffix_only" if self.spec["arm"] == "C-UNFREEZE10" and decisions < BOUNDARY else "all"

    def load_checkpoint(self, src: Path, decisions: int) -> bool:
        fresh_parent = str(src) == self.spec["parent"]["path"]
        if fresh_parent and (decisions or file_sha256(src) != self.spec["parent"]["sha256"]):
            raise ValueError("The initial parent hash or local decision counter changed")
        return fresh_parent

    def verify_parent(self, extra: dict) -> None:
        if "continuation" in extra:
            raise ValueError("The legacy continuation must start from a non-branch checkpoint")

    def configure_stage(self, learner: Learner, decisions: int) -> None:
        if isinstance(learner.model, RoutedSpireNet):
            assert isinstance(learner.ema, RoutedSpireNet)
            learner.parameter_stage = ParameterStage(
                learner.model, learner.ema, frozen=self.stage(decisions) == "suffix_only",
            )

    def start(self, learner: Learner, extra: dict, *, fresh_parent: bool, decisions: int, run_start: int) -> None:
        if object_sha256(tensor_manifest(learner.model)) != self.spec["parameter_manifest_sha256"]:
            raise ValueError("Actual model parameters or buffers differ from the continuation registration")
        initial = self.spec["parent"]["counters"]
        observed = {key: getattr(learner, key) for key in initial}
        if fresh_parent:
            self.verify_parent(extra)
            if observed != initial:
                raise ValueError("The loaded parent does not match the registered counters")
            fork_rng(learner, self.spec["streams"])
        else:
            prior = extra.get("continuation", {})
            if (prior.get("registration_sha256") != self.sha256 or prior.get("local_decisions") != decisions
                    or not prior.get("fork_initialized") or prior.get("stage_for_next_update") != self.stage(decisions)
                    or (decisions in self.stops and not prior.get("exact_budget_stop"))
                    or prior.get("run_start", run_start) >= run_start):
                raise ValueError("A continuation checkpoint does not match the saved branch start and decisions")
            learner.confident_seed = self.spec["streams"]["confidence"]
        self.configure_stage(learner, decisions)

    def checkpoint(self, local: int, start_decisions: int, run_start: int, complete: bool) -> dict:
        return {
            "registration": str(self.path), "registration_sha256": self.sha256,
            "parent_sha256": self.spec["parent"]["sha256"],
            "source_commit": self.spec["source_commit"], "config_sha256": self.spec["config_sha256"],
            "parameter_manifest_sha256": self.spec["parameter_manifest_sha256"],
            "arm": self.spec["arm"], "seed": self.spec["seed"], "streams": self.spec["streams"],
            "fork_initialized": True, "local_decisions": local, "parent_decisions": 1_000_000,
            "lineage_decisions": 1_000_000 + local, "run_start": run_start,
            "stage_this_start": self.stage(start_decisions), "stage_for_next_update": self.stage(local),
            "exact_budget_stop": complete, "boundary_transition": local == BOUNDARY and complete,
        }


class RoundBranch(Branch):
    """An independently registered C fork with absolute rates and per-expert schedules."""

    @property
    def stops(self) -> tuple[int, ...]:
        return tuple(self.spec["stops"])

    def validate(self, seed: int, routed: bool) -> None:
        spec = self.spec
        if (not routed or spec["architecture"] != "combat_macro" or spec["role"] not in ("control", "candidate")
                or spec["seed"] != seed or spec["streams"] != stream_seeds(seed)
                or self.stops != MILESTONES or tuple(spec["screen_stops"]) != MILESTONES[1:]
                or not 1.875e-6 <= spec["base_lr"] <= 7.5e-6 or spec["parent"]["lineage_decisions"] < 1_000_000
                or spec["schedules"].keys() != set(EXPERTS)):
            raise ValueError("Invalid C round architecture, role, seed, LR or exact stop schedule")
        for schedule in spec["schedules"].values():
            starts = [entry["local_start"] for entry in schedule]
            if (not starts or starts[0] != 0 or starts != sorted(set(starts))
                    or not set(starts[1:]) <= set(self.stops[:-1])
                    or any(entry["part"] not in STAGES for entry in schedule)):
                raise ValueError("Expert stages must start at registered stops before the final update")
        if any(set(self.expert_stages(stop).values()) == {"frozen"} for stop in (0, *self.stops[:-1])):
            raise ValueError("Each stage must train at least one expert")

    def expert_stages(self, decisions: int) -> dict[str, str]:
        return {expert: next(entry["part"] for entry in reversed(schedule) if entry["local_start"] <= decisions)
                for expert, schedule in self.spec["schedules"].items()}

    def stage(self, decisions: int) -> str:
        stages = self.expert_stages(decisions)
        if stages["combat"] == stages["macro"]:
            return stages["combat"]
        return ",".join(f"{name}={stages[name]}" for name in EXPERTS)

    def registered_base_lr(self, fresh_parent: bool) -> tuple[float, float]:
        target = self.spec["base_lr"]
        return (self.spec["parent"]["base_lr"] if fresh_parent else target, target)

    def load_checkpoint(self, src: Path, decisions: int) -> bool:
        fresh = super().load_checkpoint(src, decisions)
        if fresh:
            receipt = self.spec["parent"]["receipt"]
            if file_sha256(receipt["path"]) != receipt["sha256"]:
                raise ValueError("Registered continuation parent receipt changed")
        return fresh

    def verify_parent(self, extra: dict) -> None:
        if object_sha256(extra.get("continuation")) != self.spec["parent"]["continuation_metadata_sha256"]:
            raise ValueError("Parent lineage or prior branch registration differs from the registered receipt")

    def configure_stage(self, learner: Learner, decisions: int) -> None:
        assert isinstance(learner.model, RoutedSpireNet) and isinstance(learner.ema, RoutedSpireNet)
        learner.parameter_stage = ParameterStage(learner.model, learner.ema, experts=self.expert_stages(decisions))

    def checkpoint(self, local: int, start_decisions: int, run_start: int, complete: bool) -> dict:
        record = super().checkpoint(local, start_decisions, run_start, complete)
        lineage = self.spec["parent"]["lineage_decisions"]
        ended = local == self.stops[-1]
        return record | {
            "mode": ROUND_PROTOCOL, "role": self.spec["role"], "base_lr": self.spec["base_lr"],
            "parent_provenance": self.spec["parent"]["receipt"], "parent_decisions": lineage,
            "lineage_decisions": lineage + local, "stage_for_next_update": None if ended else self.stage(local),
            "experts_this_start": self.expert_stages(start_decisions),
            "experts_for_next_update": None if ended else self.expert_stages(local),
            "boundary_transition": complete and not ended and self.stage(start_decisions) != self.stage(local),
        }
