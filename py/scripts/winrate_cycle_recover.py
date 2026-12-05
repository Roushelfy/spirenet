"""Recover a single unscored long game within the original development allocation."""
from __future__ import annotations

import argparse
from pathlib import Path
from math import ceil

from scripts.winrate_fixed_pair import freeze, reference
from scripts.winrate_fixed_pair_slurm import TERMINAL
from scripts.winrate_shards import collect_attempts, digest, load_panel, read, run_shard, shard_seeds


def inspect(path: Path, index: int) -> tuple[dict, dict, list, dict, list]:
    grid = read(path)
    task = grid["tasks"][index]
    panel = load_panel(grid["panel"])
    seeds = shard_seeds(task, panel)
    scored, attempts = collect_attempts(Path(task["output"]), task, panel["name"], seeds,
                                        grid["evaluator"]["source"]["sha256"])
    return grid, task, seeds, scored, attempts


def register(root: Path, project: Path, path: Path, index: int) -> dict:
    from scripts.winrate_cycle_evaluation import FINAL_RESERVE_SECONDS
    from scripts.winrate_cycle_slurm import accounting, admission_lock, admit_locked, ledger

    with admission_lock(project):
        grid, task, seeds, scored, attempts = inspect(path, index)
        stage = grid["stage"]
        if not stage.startswith("r") or not stage.endswith(("-screening", "-ranking")):
            raise ValueError("The development recovery cannot amend the sealed confirmation")
        if len(scored) != len(seeds) - 1 or len(attempts) != grid["evaluation"]["max_attempts"]:
            raise ValueError("A long-game recovery requires one unresolved seed and exhausted standard attempts")
        original_rows = [row for row in ledger(root) if row["stage"] == stage]
        targeted = [row for row in original_rows if index in row["indices"]]
        if len(targeted) != len(attempts):
            raise ValueError("The unresolved task's attempts differ from the original allocation ledger")
        _, statuses = accounting(targeted)
        if any(status not in TERMINAL for status in statuses.values()):
            raise ValueError("All earlier attempts must finish before recovery")
        last_path = Path(attempts[-1]["launch"]).parent / load_panel(grid["panel"])["name"] / "result.json"
        last = read(last_path)
        if last["stop_reason"] != "round_budget" or not last["partial"] or last["completed_episodes"]:
            raise ValueError("A long-game recovery requires an unscored singleton stopped only by wall time")
        attempt_path = Path(attempts[-1]["launch"]).parent
        last_log = attempt_path / load_panel(grid["panel"])["name"] / "result.episodes.jsonl"
        wall_minutes = ceil((1.25 * last["seconds"] * grid["evaluation"]["max_episode_decisions"]
                             / last["decisions"] + 45) / 60)
        earlier_wall = sum(len(row["indices"]) * row["wall_minutes"] * 60 for row in original_rows)
        recoveries = [row for row in ledger(root) if row["stage"] == f"{stage}-recovery"]
        withdrawn = []
        recovery_wall = 0
        for row in recoveries:
            usage, status = accounting([row])
            if all(state == "CANCELLED" for state in status.values()) and not usage["gpu_seconds"]:
                withdrawn.append(row)
            elif index in row["indices"]:
                raise ValueError("The singleton already received its prospectively registered extended recovery")
            else:
                recovery_wall += len(row["indices"]) * row["wall_minutes"] * 60
        future_wall = FINAL_RESERVE_SECONDS
        if stage.endswith("-screening"):
            folder = path.parent.parent
            plan = read(folder / "protocol.json")
            future_wall += plan["compute"]["evaluation_gpu_seconds"] - grid["compute"]["gpu_seconds"]
        if earlier_wall + recovery_wall + wall_minutes * 60 > grid["compute"]["gpu_seconds"]:
            raise RuntimeError("The measured tail and 25% allowance do not fit the original stage budget")
        recovery = {
            "mode": "pinned_development_singleton_recovery_v1", "original_grid": reference(path), "index": index,
            "task_id": task["id"], "unresolved_seed": next(seed for seed in seeds if seed not in scored),
            "preserved_games": len(scored), "previous_attempts": attempts, "last_result": reference(last_path),
            "last_log": reference(last_log), "observed_seconds": last["seconds"], "observed_decisions": last["decisions"],
            "headroom": 0.25, "original_stage_ceiling_gpu_seconds": grid["compute"]["gpu_seconds"],
            "already_allocated_stage_wall_seconds": earlier_wall + recovery_wall,
            "fresh_shard_wall_minutes": wall_minutes, "fresh_wall_limit_s": wall_minutes * 60 - 45,
            "analysis": reference(Path(__file__).resolve()), "evaluator": grid["evaluator"],
            "prior_allocations": targeted, "withdrawn_unstarted_allocations": withdrawn,
        }
        suffix = f"-after-{withdrawn[-1]['job']}" if withdrawn else ""
        path = path.parent / f"long-game-recovery-{index}{suffix}.json"
        freeze(path, recovery)
        return admit_locked(root, project, f"{stage}-recovery", path, [index], wall_minutes=wall_minutes,
                            remaining_reserve_seconds=future_wall,
                            launcher=Path(__file__).with_name("winrate_cycle_recover.sbatch"))


def recover(path: Path) -> None:
    plan = read(path)
    files = [plan[name] for name in ("analysis", "original_grid", "last_result", "last_log")]
    if any(digest(Path(item["path"])) != item["sha256"] for item in files):
        raise ValueError("Recovery inputs changed after the prospective amendment")
    grid, task, seeds, scored, attempts = inspect(Path(plan["original_grid"]["path"]), plan["index"])
    if (task["id"] != plan["task_id"] or grid["evaluator"] != plan["evaluator"]
            or attempts != plan["previous_attempts"] or len(scored) != plan["preserved_games"]
            or [seed for seed in seeds if seed not in scored] != [plan["unresolved_seed"]]):
        raise ValueError("Recovery requires the exact registered unresolved seed and immutable earlier outcomes")
    source = grid["evaluator"]["source"]
    if digest(Path(source["path"])) != source["sha256"]:
        raise ValueError("Recovery would use a different scoring source")
    engine = Path(grid["evaluator"]["path"]) / "py/scripts/eval_combat_macro.py"
    run_shard(task, grid["panel"], engine, Path(source["path"]), len(attempts) + 1,
              plan["fresh_wall_limit_s"], grid["evaluation"]["hosts"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="action", required=True)
    submit = actions.add_parser("submit")
    for argument in ("root", "project", "grid"):
        submit.add_argument(argument, type=Path)
    submit.add_argument("index", type=int)
    worker = actions.add_parser("worker")
    worker.add_argument("amendment", type=Path)
    args = p.parse_args()
    if args.action == "submit":
        print(register(args.root, args.project, args.grid, args.index))
    else:
        recover(args.amendment)
