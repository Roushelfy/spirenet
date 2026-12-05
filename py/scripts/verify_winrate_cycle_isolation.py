"""Exercise both frozen-expert directions on real combat, macro, and mixed PPO rows."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts.verify_continuation_replay import buffer_state, optimizer_parameter_ids
from scripts.verify_specialist_resume import build_learner, load_batches, require_equal
from scripts.verify_winrate_cycle_round import frozen_equal
from scripts.winrate_fixed_pair import freeze, reference
from scripts.winrate_shards import digest, read
from spire.continuation import EXPERTS, ParameterStage
from spire.learner import _Accum
from spire.mode_diagnostics import ModeDiagnostics
from spire.tokenize import Tokenizer
from spire.train import load_config, load_vocab


def check(registration: Path) -> dict:
    plan = read(registration)
    for name in ("checkpoint", "config", "fixture"):
        item = plan[name]
        if digest(Path(item["path"])) != item["sha256"]:
            raise ValueError(f"Isolation replay {name} changed")
    cfg = load_config(plan["config"]["path"])
    vocab, catalog = load_vocab(cfg)
    tokenizer = Tokenizer(vocab, cfg.tokenizer)
    path = Path(plan["checkpoint"]["path"])
    original = torch.load(path, map_location="cpu", weights_only=True)
    batches = load_batches(Path(plan["fixture"]["path"]).parent)
    result = {}
    for frozen in EXPERTS:
        active = next(name for name in EXPERTS if name != frozen)
        learner = build_learner(cfg, tokenizer, catalog, path)
        stage = ParameterStage(learner.model, learner.ema, experts={frozen: "frozen", active: "all"})
        learner.parameter_stage = stage
        initial_buffers = buffer_state(learner, stage.frozen_ema_buffers)
        ids = optimizer_parameter_ids(learner, original["optimizer"])
        learner.ensure_shaping_start()
        # Compute GAE on intact segments, then pick rows for individual minibatches.
        prepared = learner.prepare(batches[0], learner.version)
        rb = prepared.rb
        modes = learner.model.combat_rows(tokenizer, rb.samples)
        rows = {name: np.flatnonzero(modes == (name == "combat"))[:32] for name in EXPERTS}
        if any(len(row) < 32 for row in rows.values()):
            raise ValueError("The real replay batch lacks either expert's decisions")
        learner._set_tempered(prepared.tempered)
        if learner.rules_mode != "mask":
            learner._rules_begin()
        learner.model.train()
        tens = learner._tensors(rb, prepared.reference)
        checked = {}
        for name, selected in [*rows.items(), ("mixed", np.sort(np.concatenate(list(rows.values()))))]:
            clock = learner.expert_ema_steps.copy()
            stats = _Accum(learner.device)
            diagnostics = ModeDiagnostics(learner.model, modes, rb.advantages, tens.adv, rb.returns,
                                          stage_parameters=stage.partitions)
            learner._minibatch(rb.samples, selected, prepared.sizes, tens, stats, 0, diagnostics=diagnostics)
            detail = diagnostics.result()["modes"]
            if (learner.expert_ema_steps[frozen] != clock[frozen] or detail[frozen]["applied_exposures"]["value"]
                    or detail[frozen]["backward_exposures"]["value"]
                    or (learner.expert_ema_steps[active] > clock[active]) != (name != frozen)
                    or bool(detail[active]["applied_exposures"]["value"]) != (name != frozen)
                    or stats.skipped):
                raise ValueError(f"Unexpected optimizer/EMA update for frozen {frozen} on {name} rows")
            stage.verify()
            comparisons = frozen_equal(original, learner.state(), ids, stage.frozen_parameters)
            comparisons["buffers"] = require_equal(initial_buffers, buffer_state(learner, stage.frozen_ema_buffers),
                                                   "frozen online and EMA buffers")
            checked[name] = {"rows": len(selected), "exact_tensors": comparisons,
                             "applied": {key: detail[key]["applied_exposures"] for key in EXPERTS}}
        full = learner.update(batches[0])
        stage.verify()
        frozen_equal(original, learner.state(), ids, stage.frozen_parameters)
        if full["nonfinite_skipped"] or full["illegal_chosen"]:
            raise ValueError("Full real PPO batch reported a nonfinite update or illegal action")
        if any(full["optimization_modes"]["modes"][frozen]["applied_exposures"].values()):
            raise ValueError("Full real PPO batch updated the frozen expert")
        result[frozen] = {"minibatches": checked, "full_update": {
            "samples": full["samples"], "gae_cut_segments": full["gae_cut_segments"],
            "gae_joined_cuts": full["gae_joined_cuts"], "expert_ema_steps": learner.expert_ema_steps}}
        del learner
    answer = {"passed": True, "new_rollout_games": 0, "registration": reference(registration), "frozen": result}
    freeze(registration.parent / "result.json", answer)
    return answer


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("registration", type=Path)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    print(check(p.parse_args().registration)["passed"])
