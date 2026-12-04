"""Independent combat and macro experts for the eager PPO and inference paths."""
from __future__ import annotations

import copy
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

    def forward_samples(self, tokenizer: Tokenizer, samples: Sequence[Sample],
                        device: torch.device) -> dict[str, Tensor]:
        """Collate only the selected expert's rows, then restore the original batch order."""
        mode_slot = tokenizer.layout.slot(Ent.GLOBAL, G.IN_COMBAT)
        combat = np.fromiter((bool(s.raw[0, mode_slot]) for s in samples), bool, len(samples))
        rows, outputs = [], []
        for name, mask in (("combat", combat), ("macro", ~combat)):
            selected = np.flatnonzero(mask)
            if len(selected):
                batch = tokenizer.collate([samples[i] for i in selected])
                rows.append(selected)
                outputs.append(self.experts[name]({k: v.to(device, non_blocking=True) for k, v in batch.items()}))
        if len(outputs) == 1:
            return outputs[0]
        restore = torch.as_tensor(np.argsort(np.concatenate(rows)), device=device)
        actions = max(out["logits"].shape[1] for out in outputs)
        for out in outputs:
            logits = out["logits"]
            out["logits"] = F.pad(logits, (0, actions - logits.shape[1]), value=-torch.inf)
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

    def step(self) -> None:
        for opt in self.by_expert.values():
            if any(p.grad is not None for group in opt.param_groups for p in group["params"]):
                opt.step()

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
