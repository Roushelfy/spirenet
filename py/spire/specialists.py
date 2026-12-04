"""Independent combat and macro experts for the eager PPO and inference paths."""
from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .model import ModelConfig, SpireNet
from .schema import G
from .tokenize import Batch, Ent, Sample, Tokenizer, TokenLayout
from .vocab import Catalog


class SharedHeadSpireNet(SpireNet):
    """Shared trunk, values and auxiliary heads, with separate complete action scorers."""

    def __init__(self, layout: TokenLayout, cfg: ModelConfig, catalog: Catalog | None = None) -> None:
        super().__init__(layout, cfg, catalog)
        self.macro_refs = copy.deepcopy(self.act_refs)
        self.macro_ctx = copy.deepcopy(self.act_ctx)
        self.macro_score = copy.deepcopy(self.act_score)
        self._combat_slot = layout.slot(Ent.GLOBAL, G.IN_COMBAT)

    def load_initial_ema(self, weights: dict[str, Tensor]) -> None:
        heads = {"act_refs.": "macro_refs.", "act_ctx.": "macro_ctx.", "act_score.": "macro_score."}
        macro = {dst + key[len(src):]: value for src, dst in heads.items()
                 for key, value in weights.items() if key.startswith(src)}
        self.load_state_dict({**weights, **macro}, strict=True)

    def _action_scores(self, actions: Tensor, refs: Tensor, g: Tensor, delta: Tensor | None,
                       batch: Batch) -> Tensor:
        n, tokens = batch["tok_mask"].shape
        dest = batch["dest"]
        global_rows = (dest < n * tokens) & (dest % tokens == 0)
        owners = torch.where(global_rows, dest // tokens, n)
        is_combat = (batch["raw"][:, self._combat_slot] != 0) & global_rows
        combat_mask = torch.zeros(n + 1, device=dest.device, dtype=dest.dtype).scatter_add_(
            0, owners, is_combat.to(dest.dtype))[:n].bool()
        combat = super()._action_scores(actions, refs, g, delta, batch)
        macro = self._score_with_head(actions, refs, g, delta, self.macro_refs, self.macro_ctx, self.macro_score)
        return torch.where(combat_mask[:, None], combat, macro)


class RoutedSpireNet(nn.Module):
    """Owns the pair as one publishable model; tokenization and game state live in the caller."""

    def __init__(self, combat: SpireNet, macro: SpireNet) -> None:
        super().__init__()
        if combat.config != macro.config or combat.layout_hash != macro.layout_hash:
            raise ValueError("combat and macro models require the same model and vocabulary configuration")
        self.experts = nn.ModuleDict({"combat": combat, "macro": macro})

    @property
    def config(self) -> ModelConfig:
        return self.experts["combat"].config

    @property
    def rules_mode(self) -> str:
        return self.experts["combat"].rules_mode

    @rules_mode.setter
    def rules_mode(self, mode: str) -> None:
        for net in self.experts.values():
            net.rules_mode = mode

    @property
    def val_edges(self) -> Tensor:
        return self.experts["combat"].val_edges

    @property
    def n_params(self) -> int:
        return sum(net.n_params for net in self.experts.values())

    def load_initial_ema(self, weights: dict[str, Tensor]) -> None:
        for net in self.experts.values():
            net.load_state_dict(weights, strict=True)

    @staticmethod
    def combat_rows(tokenizer: Tokenizer, samples: Sequence[Sample]) -> np.ndarray:
        mode_slot = tokenizer.layout.slot(Ent.GLOBAL, G.IN_COMBAT)
        return np.fromiter((bool(s.raw[0, mode_slot]) for s in samples), bool, len(samples))

    def forward_samples(self, tokenizer: Tokenizer, samples: Sequence[Sample],
                        device: torch.device, *, teacher: nn.Module | None = None) -> dict[str, Tensor]:
        """Collate only the selected expert's rows, then restore the original batch order."""
        combat = self.combat_rows(tokenizer, samples)
        rows, outputs = [], []
        for name, mask in (("combat", combat), ("macro", ~combat)):
            selected = np.flatnonzero(mask)
            if len(selected):
                batch = {k: v.to(device, non_blocking=True)
                         for k, v in tokenizer.collate([samples[i] for i in selected]).items()}
                rows.append(selected)
                out = self.experts[name](batch)
                if teacher is not None:
                    with torch.no_grad():
                        out["teacher_logits"] = teacher(batch)["logits"]
                    if out["teacher_logits"].shape != out["logits"].shape:
                        raise ValueError("teacher must score the same public action rows as each expert")
                outputs.append(out)
        if len(outputs) == 1:
            return outputs[0]
        restore = torch.as_tensor(np.argsort(np.concatenate(rows)), device=device)
        actions = max(out["logits"].shape[1] for out in outputs)
        logit_keys = ("logits", "teacher_logits") if teacher is not None else ("logits",)
        for out in outputs:
            for key in logit_keys:
                logits = out[key]
                out[key] = F.pad(logits, (0, actions - logits.shape[1]), value=-torch.inf)
        return {key: torch.cat([out[key] for out in outputs]).index_select(0, restore) for key in outputs[0]}


class ExpertOptimizers:
    """Two AdamW instances with a single group list and atomic checkpoint representation."""

    def __init__(self, net: RoutedSpireNet, make_optimizer: Callable[[nn.Module], torch.optim.AdamW]) -> None:
        self.by_expert = {name: make_optimizer(expert) for name, expert in net.experts.items()}

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return [group for opt in self.by_expert.values() for group in opt.param_groups]

    def zero_grad(self, *, set_to_none: bool) -> None:
        for opt in self.by_expert.values():
            opt.zero_grad(set_to_none=set_to_none)

    def prepare_step(self, max_norm: float, *, blocked: frozenset[str] = frozenset(),
                     separate_clip: bool = False) -> tuple[float, tuple[str, ...], dict[str, float]]:
        """Check all backward gradients, then select and clip the experts that can step."""
        unknown = blocked.difference(self.by_expert)
        if unknown:
            raise ValueError(f"unknown blocked experts: {sorted(unknown)}")
        params = {name: [p for group in opt.param_groups for p in group["params"] if p.grad is not None]
                  for name, opt in self.by_expert.items()}
        all_active = [p for part in params.values() for p in part]
        global_clip = not (blocked or separate_clip)
        if global_clip:
            total = float(torch.nn.utils.clip_grad_norm_(all_active, max_norm))
        else:
            total = float(torch.nn.utils.get_total_norm([p.grad for p in all_active]))
        if not math.isfinite(total):
            return total, (), {}
        accepted = tuple(name for name, part in params.items() if part and name not in blocked)
        for name in blocked:
            self.by_expert[name].zero_grad(set_to_none=True)
        if not accepted:
            return total, accepted, {}
        if separate_clip:
            cap = max_norm / math.sqrt(len(accepted))
            for name in accepted:
                torch.nn.utils.clip_grad_norm_(params[name], cap)
            return total, accepted, dict.fromkeys(accepted, cap)
        if not global_clip:
            torch.nn.utils.clip_grad_norm_([p for name in accepted for p in params[name]], max_norm)
        return total, accepted, dict.fromkeys(accepted, max_norm)

    def step(self, accepted: tuple[str, ...]) -> None:
        for name in accepted:
            self.by_expert[name].step()

    def state_dict(self) -> dict[str, Any]:
        groups, state = [], {}
        offset = 0
        for opt in self.by_expert.values():
            saved = opt.state_dict()
            for group in saved["param_groups"]:
                groups.append({**group, "params": [idx + offset for idx in group["params"]]})
            state.update({idx + offset: value for idx, value in saved["state"].items()})
            offset += sum(len(group["params"]) for group in saved["param_groups"])
        return {"param_groups": groups, "state": state}

    def load_state_dict(self, saved: dict[str, Any]) -> None:
        groups = saved["param_groups"]
        if len(groups) != len(self.param_groups):
            raise ValueError("invalid expert optimizer group count")
        start = 0
        for opt in self.by_expert.values():
            end = start + len(opt.param_groups)
            selected = groups[start:end]
            ids = {idx for group in selected for idx in group["params"]}
            opt.load_state_dict({"param_groups": selected,
                                 "state": {idx: saved["state"][idx] for idx in ids if idx in saved["state"]}})
            start = end
