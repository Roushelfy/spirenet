"""Nominate on one common panel and register at most one sealed C/incumbent test."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts.winrate_confirmation import ALPHA, BOOTSTRAP_STUDIES, paired_confirmation, plan_power
from scripts.winrate_cycle_evaluation import EVALUATOR_WALL_MIN, collect, grid
from scripts.winrate_cycle_slurm import accounting, ledger
from scripts.winrate_fixed_pair import (
    ANALYSIS_SEED, N_CEILING, POWER_SEED, evaluate_finite_rule, freeze, reference,
)
from scripts.winrate_shards import digest, load_panel, read
from spire.evalpanel import wilson_interval

FINAL_RETRIES = 8


def nomination_grid(root: Path, rounds: list[str], closeout: Path) -> dict:
    protocol = read(root / "protocol.json")
    refs = read(root / "references.json")
    anchor, incumbent = refs["anchor"], refs["incumbent"]
    anchor = {"id": "C-anchor", "checkpoint": anchor["path"], "sha256": anchor["sha256"],
              "version": anchor["version"], "lineage_decisions": anchor["decisions"]}
    incumbent = incumbent | {"id": "A0"}
    models = [anchor, incumbent]
    midpoint_path = root / "midpoint/decision.json"
    midpoint = read(midpoint_path)
    dependencies = {"midpoint": reference(midpoint_path), "rounds": {}, "cycle_round_closeout": reference(closeout)}
    if midpoint["nominee"]:
        models.append(midpoint["nominee"]["model"] | {"id": "D1-nominee"})
    for number in rounds:
        result = root / "rounds" / number / "decision.json"
        models.append(read(result)["round_nominee"] | {"id": f"R{number}-nominee"})
        dependencies["rounds"][number] = reference(result)
    unique = {}
    for model in models:
        if digest(Path(model["checkpoint"])) != model["sha256"]:
            raise ValueError(f"Nomination policy changed: {model['id']}")
        prior = unique.setdefault(model["sha256"], model)
        if prior["version"] != model["version"]:
            raise ValueError("Deduplicated models disagree on policy version")
    evaluator = read(root / "diagnostics/disposition.json")["evaluator"]
    return grid(root, "nomination", root / "nomination/grid.json", protocol["panels"]["nomination"],
                list(unique.values()), evaluator, games_max=6144, retry_shards=4, dependencies=dependencies)


def final_grid(root: Path) -> dict:
    folder = root / "confirmation"
    folder.mkdir(exist_ok=True)
    ledger_path = folder / "ledger.json"
    if ledger_path.exists():
        previous = read(ledger_path)
        if previous["state"] == "registered":
            register_sealed_shards(root, folder, previous)
        return previous
    nomination_ref = root / "nomination/grid.json"
    outcomes, wins = collect(nomination_ref)
    scored = outcomes["results"]
    threshold = max(scored[key]["wins"] for key in ("C-anchor", "A0"))
    candidates = [row for key, row in scored.items() if key not in ("C-anchor", "A0") and row["wins"] > threshold]
    finalist = min(candidates, key=lambda row: (-row["wins"], row["model"]["lineage_decisions"],
                                               row["model"]["sha256"]), default=None)
    decision_path = root / "nomination/decision.json"
    freeze(decision_path, {"scored": reference(root / "nomination/scored.json"),
                           "anchor": scored["C-anchor"], "incumbent": scored["A0"], "finalist": finalist,
                           "total_games": sum(row["games"] for row in scored.values())})
    decision = {"nomination": reference(decision_path), "hypothesis_tests_allocated": 1,
                "prior_fixed_test": "C-fixed versus A0 completed separately, incumbent retained"}
    if finalist is None:
        decision |= {"state": "skipped", "reason": "No new finalist strictly exceeded both references",
                     "hypothesis_tests_used": 0}
        freeze(ledger_path, decision)
        return decision
    winner = finalist["model"]
    joint = np.stack((wins[winner["id"]], wins["A0"]), axis=1)
    plan = plan_power(joint, rng_seed=POWER_SEED, pool_size=N_CEILING, minimum=4096)
    n = plan["fixed_n"]
    if n is not None:
        plan["finite_rule_check"] = evaluate_finite_rule(plan)
    freeze(folder / "power.json", plan)
    decision["power"] = reference(folder / "power.json")
    cycle = read(root / "protocol.json")
    usage, _ = accounting(ledger(root))
    remaining_seconds = (2 * n // 256 + FINAL_RETRIES) * EVALUATOR_WALL_MIN * 60 if n else 0
    if (n is None or plan["finite_rule_check"]["finite_expected_power_conditional_bounds"][0] < 0.8
            or usage.get("gpu_seconds", 0) + usage.get("reserved_gpu_seconds", 0) + remaining_seconds
            > cycle["budget"]["gpu_seconds"]
            or usage.get("cpu_seconds", 0) + usage.get("reserved_cpu_seconds", 0) + remaining_seconds * 8
            > cycle["budget"]["cpu_seconds"]):
        decision |= {"state": "deferred", "reason": "Registered power and finite test could not fit the remaining caps",
                     "hypothesis_tests_used": 0}
        freeze(ledger_path, decision)
        return decision
    reserve = cycle["panels"]["final-reserve"]
    prefix = load_panel(reserve)
    if len(prefix["seeds"]) != N_CEILING:
        raise ValueError("Final reserve differs from the cycle registration")
    prefix["seeds"] = prefix["seeds"][:n]
    prefix["name"] = "confirmation"
    freeze(folder / "sealed-prefix.json", prefix)
    decision |= {
        "state": "registered", "n": n, "candidate": winner, "incumbent": scored["A0"]["model"],
        "reserve": reserve, "prefix": reference(folder / "sealed-prefix.json"),
        "analysis": {"bootstrap_resamples": BOOTSTRAP_STUDIES, "rng_seed": ANALYSIS_SEED,
                     "quantiles": [ALPHA, 1 - ALPHA], "method": "inverted_cdf", "success_lower_bound": ">0"},
        "compute": {"wall_minutes": EVALUATOR_WALL_MIN, "gpu_seconds": remaining_seconds,
                    "cpu_seconds": remaining_seconds * 8, "max_retry_allocations": FINAL_RETRIES},
    }
    freeze(ledger_path, decision)
    register_sealed_shards(root, folder, decision)
    return decision


def register_sealed_shards(root: Path, folder: Path, decision: dict) -> None:
    evaluator = read(root / "diagnostics/disposition.json")["evaluator"]
    grid(root, "confirmation", folder / "grid.json", decision["prefix"],
         [decision["candidate"], decision["incumbent"]], evaluator, games_max=2 * decision["n"],
         retry_shards=FINAL_RETRIES, dependencies={"single_test": reference(folder / "ledger.json"),
                                                  "nomination": decision["nomination"],
                                                  "reserve": decision["reserve"], "power": decision["power"]})


def final_result(root: Path) -> dict:
    folder = root / "confirmation"
    plan = read(folder / "ledger.json")
    if plan["state"] != "registered":
        raise ValueError("This cycle has no registered hypothesis test")
    outcomes, wins = collect(folder / "grid.json")
    pair = (plan["candidate"]["id"], plan["incumbent"]["id"])
    n = plan["n"]
    if set(wins) != set(pair) or any(len(wins[key]) != n for key in pair):
        raise ValueError("Final pair or paired sample count differs from the sealed registration")
    stats = paired_confirmation(np.stack([wins[key] for key in pair], axis=1), seed=plan["analysis"]["rng_seed"],
                                resamples=plan["analysis"]["bootstrap_resamples"])
    absolute = {key: {"wins": outcomes["results"][key]["wins"], "games": n,
                      "win_rate": stats["absolute_win_rates"][i],
                      "wilson95": list(wilson_interval(outcomes["results"][key]["wins"], n))}
                for i, key in enumerate(pair)}
    result = {"registration": reference(folder / "ledger.json"), "scored": reference(folder / "scored.json"),
              "hypothesis_tests_used": 1, "paired": stats, "absolute": absolute, "total_games": 2 * n,
              "incumbent": plan["incumbent"], "candidate": plan["candidate"],
              "decision": "integration_required" if stats["passes_all"] else "retain_incumbent"}
    freeze(folder / "decision.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest="action", required=True)
    nomination = action.add_parser("register-nomination")
    nomination.add_argument("root", type=Path)
    nomination.add_argument("closeout", type=Path)
    nomination.add_argument("rounds", nargs="*")
    for name in ("register-final", "analyze-final"):
        phase = action.add_parser(name)
        phase.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.action == "register-nomination":
        print(len(nomination_grid(args.root, args.rounds, args.closeout)["tasks"]))
    elif args.action == "register-final":
        print(final_grid(args.root)["state"])
    else:
        print(final_result(args.root)["decision"])
