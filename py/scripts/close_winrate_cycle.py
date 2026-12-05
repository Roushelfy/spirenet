"""Reconcile the C cycle's immutable decisions, evaluated games, and Slurm ledger."""
from __future__ import annotations

import argparse
from pathlib import Path

from scripts.winrate_cycle_slurm import accounting, ledger
from scripts.winrate_fixed_pair import freeze, reference
from scripts.winrate_fixed_pair_slurm import TERMINAL
from scripts.winrate_shards import read
from spire.evalpanel import wilson_interval


def close(root: Path) -> dict:
    protocol = read(root / "protocol.json")
    budget = protocol["budget"]
    rounds_path = root / "rounds/closeout.json"
    rounds = read(rounds_path)["rounds"]
    d0 = root / "diagnostics/disposition.json"
    d1 = root / "midpoint/decision.json"
    nomination = root / "nomination/decision.json"
    nomination_scores = root / "nomination/scored.json"
    confirmation = root / "confirmation/ledger.json"
    final_ledger = read(confirmation)
    final = root / "confirmation/decision.json"

    resource_rows = ledger(root)
    usage, statuses = accounting(resource_rows)
    if (not statuses or any(item not in TERMINAL for item in statuses.values())
            or usage.get("reserved_gpu_seconds", 0) or usage.get("reserved_cpu_seconds", 0)):
        raise ValueError("Reconcile all jobs before closing the C cycle")
    final_replay_budget = sum(row["wall_minutes"] * len(row["indices"]) * 60
                              for row in resource_rows if row["stage"].startswith("replay"))
    if (usage["gpu_seconds"] > budget["gpu_seconds"] or usage["cpu_seconds"] > budget["cpu_seconds"]
            or final_replay_budget > budget["fixed_replay_gpu_seconds"]
            or any(row["requested_slots_before"] + len(row["indices"]) > budget["rtx_mid_requested_gpus"]
                   for row in resource_rows)):
        raise ValueError("The cycle allocation exceeded its registered budget")
    round_evidence, decisions = {}, 0
    g0 = read(root / "diagnostics/trace-comparison.json")["games"]
    by_stage = {"d0": g0, "d1": read(d1)["total_games"], "nomination": read(nomination)["total_games"]}
    for number in rounds:
        folder = root / "rounds" / number
        stage = read(folder / "protocol.json")
        result = read(folder / "decision.json")
        screen = read(folder / "screening/scored.json")["results"]
        by_stage[f"r{number}"] = sum(item["games"] for item in screen.values()) + result["ranking_games"]
        if stage["decision_budget"] > budget["decisions_per_round"] or by_stage[f"r{number}"] > budget["games_per_round"]:
            raise ValueError(f"Round {number} exceeded its registered allocation")
        decisions += stage["decision_budget"]
        round_evidence[number] = {"training": reference(folder / "training-audit.json"),
                                  "registration": reference(folder / "protocol.json"),
                                  "curves": reference(folder / "screen-curves.csv"),
                                  "result": reference(folder / "decision.json")}
    active_incumbent = read(root / "references.json")["incumbent"]
    deployment = {"state": "retain_validated_incumbent", "policy": active_incumbent}
    used = 0
    integration = None
    if final_ledger["state"] == "registered":
        result = read(final)
        used = result["hypothesis_tests_used"]
        by_stage["confirmation"] = result["total_games"]
        if result["paired"]["passes_all"]:
            integration_path = root / "confirmation/integration/result.json"
            integration = read(integration_path)
            if not integration["passed"]:
                raise ValueError("The registered winner requires passing Advisor inference integration")
            deployment = {"state": "candidate_qualified_for_promotion", "policy": result["candidate"],
                          "ema_export": integration["export"], "integration": reference(integration_path)}
    caps = {"d0": "d0_games", "d1": "d1_games", "nomination": "nomination_games", "confirmation": "confirmation_games"}
    if (sum(by_stage.values()) > budget["all_games"] or decisions > budget["new_decisions"]
            or any(by_stage.get(stage, 0) > budget[key] for stage, key in caps.items())
            or used > budget["final_tests"]):
        raise ValueError("The cycle decisions, games or hypothesis tests exceed the protocol")
    common = read(nomination_scores)["results"]
    common = [item | {"wilson95": list(wilson_interval(item["wins"], item["games"]))}
              for item in sorted(common.values(), key=lambda row: (-row["wins"], row["model"]["id"]))]
    result = {"cycle": reference(root / "protocol.json"), "job_ledger": reference(root / "job-submissions.jsonl"),
              "d0": reference(d0), "d1": reference(d1), "rounds": round_evidence, "round_closeout": reference(rounds_path),
              "nomination": reference(nomination), "common_development_scores": common,
              "confirmation_ledger": reference(confirmation), "confirmation_result": reference(final) if used else None,
              "new_training_decisions": decisions, "evaluation_games": by_stage,
              "total_evaluation_games": sum(by_stage.values()), "fixed_replay_gpu_seconds_reserved": final_replay_budget,
              "whole_cycle_allocation_usage": usage,
              "stage_allocation_usage": {stage: accounting([row for row in resource_rows if row["stage"] == stage])[0]
                                         for stage in dict.fromkeys(row["stage"] for row in resource_rows)},
              "final_hypothesis_tests_used": used, "deployment": deployment}
    freeze(root / "closeout.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(close(p.parse_args().root)["deployment"]["state"])
