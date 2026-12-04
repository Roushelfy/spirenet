"""Run and verify frozen win-rate shards, keeping already-scored games on retry."""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import time

SCORED_RESULTS = frozenset({
    "win", "loss", "aborted", "error", "overflow", "lost", "truncated", "decision_cap", "turn_cap", "pile_cap",
})


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_panel(registration: dict) -> dict:
    path = Path(registration["path"])
    if digest(path) != registration["sha256"]:
        raise ValueError(f"{path} differs from the registered panel")
    panel = read(path)
    seeds = panel["seeds"]
    if (len(seeds) != registration["count"] or len(set(seeds)) != len(seeds)
            or panel["lineups"] != ["IRONCLAD"] or panel["ascensions"] != [10]):
        raise ValueError(f"{path} is not the registered distinct Ironclad A10 panel")
    return panel


def shard_seeds(task: dict, panel: dict) -> list[str]:
    lo, hi = task["start"], task["stop"]
    if not 0 <= lo < hi <= len(panel["seeds"]):
        raise ValueError(f"invalid shard offsets: {lo}, {hi}")
    return panel["seeds"][lo:hi]


def scored_episodes(path: Path, expected: list[str], *, interrupted: bool) -> tuple[dict, int]:
    """Ignore shutdown placeholders. Keep finalized invalid/cap outcomes in the denominator."""
    if not path.exists():
        return {}, 0
    scored = {}
    allowed = set(expected)
    decisions = 0
    with path.open("rb") as stream:
        for payload in stream:
            try:
                row = json.loads(payload)
            except json.JSONDecodeError:
                if interrupted and not payload.endswith(b"\n"):
                    break
                raise
            if (row["seed"] not in allowed or row["lineup"] != "IRONCLAD" or row["ascension"] != 10):
                raise ValueError(f"{path} contains an unexpected episode")
            decisions += int(row["decisions"])
            result = row["result"]
            if result == "shutdown":
                continue
            if result not in SCORED_RESULTS or row["seed"] in scored:
                raise ValueError(f"{path} contains a duplicate game or an unknown result {result!r}")
            scored[row["seed"]] = row
    return scored, decisions


def source_files(path: Path) -> None:
    subprocess.run(["sha256sum", "-c", "--quiet", str(path)], check=True)


def check_eval_policy(result: dict, launch: dict, version: int) -> None:
    need = {
        "checkpoint": launch["checkpoint"], "checkpoint_sha256": launch["checkpoint_sha256"],
        "panel_sha256": launch["panel_sha256"], "range": [launch["start"], launch["stop"]],
        "version": version, "weights": "ema", "inference": "greedy_eager", "reset_flags": 15131,
        "hosts": launch["hosts"], "max_episode_decisions": 30000,
        "round_budget_s": launch["round_budget_s"],
    }
    if any(result["policy"].get(key) != value for key, value in need.items()):
        raise ValueError("evaluation result differs from its launch contract")


def collect_attempts(output: Path, task: dict, panel_name: str, expected: list[str], source_sha: str
                     ) -> tuple[dict, list[dict]]:
    scored, attempts = {}, []
    checkpoint = task["checkpoint"]
    for folder in sorted((output/"attempts").glob("[0-9]*")):
        launch = read(folder/"launch.json")
        allowed = [seed for seed in expected if seed not in scored]
        if (launch["seeds"] != allowed or launch["checkpoint"] != checkpoint["checkpoint"]
                or launch["checkpoint_sha256"] != checkpoint["sha256"] or launch["source_sha256"] != source_sha
                or launch["task"] != task["id"]):
            raise ValueError(f"{folder} does not preserve the original task or previously scored outcomes")
        launch_panel = Path(launch["panel"])
        if (digest(launch_panel) != launch["panel_sha256"]
                or read(launch_panel)["seeds"][launch["start"]:launch["stop"]] != allowed):
            raise ValueError(f"{folder} evaluated a different attempt seed set")
        result_path = folder/panel_name/"result.json"
        raw_path = folder/panel_name/"result.episodes.jsonl"
        ended = folder/"process.json"
        process = read(ended) if ended.exists() else None
        try:
            result = read(result_path) if result_path.exists() else None
        except json.JSONDecodeError:
            if process is not None and process["exit_code"] == 0:
                raise
            result = None
        games, minimum_decisions = scored_episodes(raw_path, allowed, interrupted=result is None)
        if result:
            check_eval_policy(result, launch, checkpoint["version"])
            observed = {row["seed"]: row for row in result["episodes"]}
            if observed != games or len(observed) != len(result["episodes"]):
                raise ValueError(f"{result_path} disagrees with the durable episode log")
            if (result["partial"] != (len(games) < len(allowed))
                    or result["completed_episodes"] != len(games)
                    or result["expected_episodes"] != len(allowed)):
                raise ValueError(f"{result_path} has inconsistent partial status")
        if any(row.get("version_last", -1) not in (-1, checkpoint["version"]) for row in games.values()):
            raise ValueError(f"{folder} changed evaluation weight versions")
        scored.update(games)
        attempts.append({
            "launch": str(folder/"launch.json"), "launch_sha256": digest(folder/"launch.json"),
            "result_sha256": digest(result_path) if result_path.exists() else None,
            "log_sha256": digest(raw_path) if raw_path.exists() else None,
            "scored_games": len(games), "expected_games": len(allowed),
            "observed_decisions": result["decisions"] if result else minimum_decisions,
            "decision_count_complete": result is not None,
            "process": process,
        })
    return scored, attempts


def run_shard(task: dict, panel_ref: dict, engine: Path, source_manifest: Path,
              max_attempts: int, round_budget: int, hosts: int) -> None:
    panel = load_panel(panel_ref)
    expected = shard_seeds(task, panel)
    checkpoint = task["checkpoint"]
    source_files(source_manifest)
    source_sha = digest(source_manifest)
    if digest(Path(checkpoint["checkpoint"])) != checkpoint["sha256"]:
        raise ValueError("checkpoint changed after phase registration")
    output = Path(task["output"])
    output.mkdir(parents=True, exist_ok=True)
    with (output/"evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        scored, attempts = collect_attempts(output, task, panel["name"], expected, source_sha)
        if len(scored) < len(expected):
            if len(attempts) >= max_attempts:
                raise RuntimeError("attempt limit reached with missing scored games")
            attempt_root = output/"attempts"
            attempt_root.mkdir(exist_ok=True)
            attempt = attempt_root/f"{len(attempts):03d}"
            pending = [seed for seed in expected if seed not in scored]
            with TemporaryDirectory(dir=attempt_root, prefix=".prepare-") as temporary:
                staging = Path(temporary)/"launch"
                staging.mkdir()
                if attempts:
                    panel_path = attempt/"retry-panel.json"
                    atomic_json(staging/panel_path.name, {**panel, "seeds": pending})
                    panel_hash = digest(staging/panel_path.name)
                    lo, hi = 0, len(pending)
                else:
                    panel_path = Path(panel_ref["path"])
                    panel_hash = panel_ref["sha256"]
                    lo, hi = task["start"], task["stop"]
                launch = {
                    "task": task["id"], "seeds": pending, "source_sha256": source_sha,
                    "checkpoint": checkpoint["checkpoint"], "checkpoint_sha256": checkpoint["sha256"],
                    "panel": str(panel_path), "panel_sha256": panel_hash, "start": lo, "stop": hi,
                    "weights": "ema", "inference": "greedy_eager", "reset_flags": 15131,
                    "round_budget_s": round_budget, "hosts": min(hosts, len(pending)),
                    "job": os.environ.get("SLURM_JOB_ID"),
                }
                atomic_json(staging/"launch.json", launch)
                staging.rename(attempt)
            began = time()
            process = subprocess.run([
                sys.executable, "-B", str(engine), "--checkpoint", launch["checkpoint"],
                "--checkpoint-sha256", launch["checkpoint_sha256"], "--panel", str(panel_path),
                "--panel-sha256", launch["panel_sha256"], "--start", str(lo), "--stop", str(hi),
                "--envs", str(hosts), "--time-limit", str(round_budget), "--out", str(attempt),
            ])
            atomic_json(attempt/"process.json", {"exit_code": process.returncode, "wall_seconds": time()-began})
            scored, attempts = collect_attempts(output, task, panel["name"], expected, source_sha)
        if len(scored) != len(expected):
            raise RuntimeError(f"{task['id']} has {len(scored)}/{len(expected)} finalized games")
        outcome = [scored[seed] for seed in expected]
        atomic_json(output/"completed.json", {
            "task": task["id"], "panel_sha256": panel_ref["sha256"], "source_sha256": source_sha,
            "start": task["start"], "stop": task["stop"], "checkpoint": checkpoint,
            "episodes": outcome, "outcomes": dict(Counter(row["result"] for row in outcome)),
            "attempts": attempts, "retry_decisions_complete": all(x["decision_count_complete"] for x in attempts),
        })


def verify_completed(task: dict, panel: dict, panel_sha: str, source_sha: str) -> dict:
    output = Path(task["output"])
    expected = shard_seeds(task, panel)
    result = read(output/"completed.json")
    required = {
        "task": task["id"], "panel_sha256": panel_sha, "source_sha256": source_sha,
        "start": task["start"], "stop": task["stop"], "checkpoint": task["checkpoint"],
    }
    if any(result.get(key) != value for key, value in required.items()):
        raise ValueError(f"{output} completed shard has the wrong task identity")
    scored, attempts = collect_attempts(output, task, panel["name"], expected, source_sha)
    if (set(scored) != set(expected) or result["episodes"] != [scored[seed] for seed in expected]
            or result["attempts"] != attempts):
        raise ValueError(f"{output} fails complete-case and attempt provenance checks")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--jobs-sha256", required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    args = parser.parse_args()
    if digest(args.jobs) != args.jobs_sha256:
        raise ValueError("frozen job index changed")
    jobs = read(args.jobs)
    if not 0 <= args.index < len(jobs["tasks"]):
        raise ValueError("out-of-range shard task index")
    options = jobs["evaluation"]
    task = jobs["tasks"][args.index]
    run_shard(task, jobs["panel"], args.engine, args.source_manifest,
              options["max_attempts"], task.get("round_budget_s", options["round_budget_s"]), options["hosts"])


if __name__ == "__main__":
    main()
