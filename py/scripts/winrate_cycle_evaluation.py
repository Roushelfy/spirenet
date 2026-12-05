"""Register and collect fixed-evaluator C cycle development and confirmation shards."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.winrate_fixed_pair import freeze, reference
from scripts.winrate_shards import digest, load_panel, read, verify_completed

SHARD_SIZE = 256
EVALUATOR_WALL_MIN = 14
FINAL_RESERVE_SECONDS = (28 + 136) * EVALUATOR_WALL_MIN * 60


def grid(root: Path, stage: str, output: Path, panel: dict, models: list[dict], source: dict, *,
         games_max: int, retry_shards: int, dependencies: dict) -> dict:
    policy = read(root / "diagnostics/disposition.json")
    if policy["status"] != "released" or source != policy["evaluator"]:
        raise ValueError("Evaluation requires the evaluator released after D0")
    seeds = load_panel(panel)["seeds"]
    if len({model["id"] for model in models}) != len(models):
        raise ValueError("Evaluation grid contains duplicate policy identifiers")
    if len(seeds) * len(models) > games_max or len(seeds) % SHARD_SIZE:
        raise ValueError("Evaluation exceeds its prospective completed-game allocation")
    path = output.parent
    path.mkdir(parents=True, exist_ok=True)
    options = {"weights": "ema", "inference": "greedy_eager", "precision": "bf16", "hosts": 64, "reset_flags": 15131,
               "max_episode_decisions": 30000, "shard_size": SHARD_SIZE, "max_attempts": 2,
               "round_budget_s": EVALUATOR_WALL_MIN * 60 - 45,
               "retry_policy": "Only unresolved infrastructure games may be replayed with the original identity."}
    tasks = []
    for model in models:
        for offset in range(0, len(seeds), SHARD_SIZE):
            key = f"{model['id']}-{offset:05d}"
            tasks.append({"id": key, "checkpoint": model, "start": offset, "stop": offset + SHARD_SIZE,
                          "output": str(path / "scores" / key)})
    registered = {
        "mode": "c_cycle_pinned_evaluation_v1", "stage": stage, "cycle_protocol_sha256": digest(root / "protocol.json"),
        "panel": panel, "evaluator": source, "dependencies": dependencies, "evaluation": options, "tasks": tasks,
        "compute": {"wall_minutes": EVALUATOR_WALL_MIN, "games_max": games_max, "max_retry_allocations": retry_shards,
                    "gpu_seconds": (len(tasks) + retry_shards) * EVALUATOR_WALL_MIN * 60,
                    "cpu_seconds": (len(tasks) + retry_shards) * EVALUATOR_WALL_MIN * 480,
                    "historical_slow_shard_seconds": 635, "headroom": 0.25},
    }
    if stage.startswith("r03-") or stage in {"nomination", "confirmation"}:
        registered["long_game_retry"] = {
            "decision_cap": options["max_episode_decisions"], "wall_minutes": 28,
            "requires_unresolved_singleton": True, "enemy": "SPECTRAL_KNIGHT",
            "minimum_observed_decisions": 5000, "minimum_play_card_share": 0.90,
            "reason": "Two documented long-card loops exhausted the standard attempt and required longer singleton wall time.",
        }
    freeze(output, registered)
    return registered


def collect(grid_path: Path) -> tuple[dict, dict]:
    plan = read(grid_path)
    seeds = load_panel(plan["panel"])
    rows_by_model, models, receipts = {}, {}, {}
    for item in plan["tasks"]:
        ckpt = item["checkpoint"]
        key = ckpt["id"]
        if models.setdefault(key, ckpt) != ckpt:
            raise ValueError(f"Policy {key} changed during evaluation")
        scored = verify_completed(item, seeds, plan["panel"]["sha256"], plan["evaluator"]["source"]["sha256"])
        rows = rows_by_model.setdefault(key, {})
        for row in scored["episodes"]:
            if row["seed"] in rows:
                raise ValueError(f"Repeated scored game {key} {row['seed']}")
            rows[row["seed"]] = row
        receipts.setdefault(key, []).append(reference(Path(item["output"]) / "completed.json"))
    results, wins = {}, {}
    for key, rows in rows_by_model.items():
        if list(rows) != seeds["seeds"]:
            raise ValueError(f"Incomplete or reordered scored seeds for {key}")
        outcomes = Counter(row["result"] for row in rows.values())
        wins[key] = np.asarray([row["result"] == "win" for row in rows.values()], dtype=np.int8)
        results[key] = {"model": models[key], "wins": outcomes["win"], "games": len(rows), "outcomes": outcomes,
                        "receipts": receipts[key]}
    evidence = {"grid": reference(grid_path), "panel": plan["panel"], "results": results}
    freeze(grid_path.parent / "scored.json", evidence)
    return evidence, wins


def contrast(delta: np.ndarray, seeds: list[int], *, rng_seed: int, replicates: int = 100_000) -> dict:
    rng = np.random.default_rng(rng_seed)
    patterns, frequencies = np.unique(delta.T, axis=0, return_counts=True)
    n_runs, n_games = delta.shape
    continuation = rng.multinomial(n_runs, np.full(n_runs, 1 / n_runs), replicates)
    game = rng.multinomial(n_games, frequencies / n_games, replicates)
    draws = np.einsum("ri,rj,ij->r", continuation, game, patterns.T) / (n_runs * n_games)
    return {"mean_difference": float(delta.mean()),
            "ci95_descriptive": np.quantile(draws, (0.025, 0.975), method="inverted_cdf").tolist(),
            "seed_differences": dict(zip(map(str, seeds), delta.mean(axis=1).tolist(), strict=True)),
            "positive_seeds": int((delta.mean(axis=1) > 0).sum())}


def midpoint_grid(root: Path) -> dict:
    source = read(root / "diagnostics/disposition.json")["evaluator"]
    archived = read(root / "midpoint/frozen-policies.json")
    anchor = read(root / "references.json")["anchor"]
    models = [model | {"id": f"{model['recipe']}-{model['training_seed']}"} for model in archived["policies"]]
    models.append({"id": "C-anchor", "recipe": "anchor", "training_seed": None, "label": "fixed",
                   "checkpoint": anchor["path"], "sha256": anchor["sha256"], "version": anchor["version"],
                   "lineage_decisions": 1000000})
    for model in models:
        if digest(Path(model["checkpoint"])) != model["sha256"]:
            raise ValueError(f"D1 checkpoint changed {model['id']}")
    return grid(root, "d1", root / "midpoint/grid.json", archived["panel"], models, source, games_max=7168,
                retry_shards=4, dependencies={"d0": reference(root / "diagnostics/disposition.json"),
                                               "checkpoint_receipts": reference(root / "midpoint/frozen-policies.json")})


def midpoint_result(root: Path) -> dict:
    scores, vectors = collect(root / "midpoint/grid.json")
    seed_ids = [54001, 54002, 54003]
    modes = ("C-CONT", "C-UNFREEZE10")
    wins = {mode: np.stack([vectors[f"{mode}-{seed}"] for seed in seed_ids]) for mode in modes}
    parent = vectors["C-anchor"]
    rows = scores["results"]
    candidate = min((row for key, row in rows.items() if key != "C-anchor"),
                    key=lambda row: (-row["wins"], row["model"]["training_seed"], row["model"]["recipe"]))
    winner = candidate if candidate["wins"] > rows["C-anchor"]["wins"] else None
    report = {
        "total_games": sum(row["games"] for row in rows.values()), "screening_source": "completed U curves",
        "scores": reference(root / "midpoint/scored.json"), "control": rows["C-anchor"],
        "best_midpoint": candidate, "nominee": winner,
        "working_parent": (winner or rows["C-anchor"])["model"],
        "arm_summary": {mode: {"mean": float(wins[mode].mean()), "worst_seed": float(wins[mode].mean(axis=1).min())}
                        for mode in modes},
        "comparisons": {f"{mode} minus C-anchor": contrast(wins[mode] - parent, seed_ids, rng_seed=55011 + i)
                        for i, mode in enumerate(modes)} | {
            "C-UNFREEZE10 minus C-CONT": contrast(wins[modes[1]] - wins[modes[0]], seed_ids, rng_seed=55013)},
    }
    freeze(root / "midpoint/decision.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register-midpoint", "analyze-midpoint"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.action == "register-midpoint":
        print(len(midpoint_grid(args.root)["tasks"]))
    else:
        print(midpoint_result(args.root)["working_parent"]["id"])
