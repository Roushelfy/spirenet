"""Audit interrupted evaluation shards against the frozen grid and GPU budget."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

from scripts.winrate_shards import (
    atomic_json, collect_attempts, digest, load_panel, read, shard_seeds, source_files, verify_completed,
)

TERMINAL = frozenset({
    "BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY",
    "PREEMPTED", "REVOKED", "SPECIAL_EXIT", "TIMEOUT",
})


@dataclass(frozen=True)
class Allocation:
    """A single allocated or reserved element of a submitted GPU array."""

    job: str
    index: int
    stage: str
    limits_minutes: int

    @property
    def task_id(self) -> str:
        return f"{self.job}_{self.index}"


def indices(value: str) -> list[int]:
    groups = value.split("%", 1)[0].split(",")
    result = []
    for group in groups:
        first, sep, last = group.partition("-")
        start = int(first)
        end = int(last) if sep else start
        if not 0 <= start <= end:
            raise ValueError("invalid array index")
        result.extend(range(start, end+1))
    if len(result) != len(set(result)):
        raise ValueError("overlapping array elements")
    return result


def stage_allocations(records: list[dict]) -> list[Allocation]:
    state = []
    for row in records:
        if row.get("gpu", False):
            array = row["array"]
            minutes = row["limits_minutes"]
            stage = row["kind"]
        elif "command" in row:
            command = row["command"]
            if "--gpus=1" not in command:
                continue
            array = next(value.removeprefix("--array=") for value in command if value.startswith("--array="))
            minutes = int(next(value.removeprefix("--time=") for value in command if value.startswith("--time=")))
            stage = "final"
        else:
            continue
        state.extend(Allocation(row["job"], index, stage, minutes) for index in indices(array))
    if len(state) != len({item.task_id for item in state}):
        raise ValueError("scheduler journal lists an allocation twice")
    return state


def accounting(root: Path) -> tuple[list[Allocation], dict[str, tuple[str, int]]]:
    records = [json.loads(row) for row in (root/"job-submissions.jsonl").read_text().splitlines() if row.strip()]
    allocations = stage_allocations(records)
    ids = sorted({item.job for item in allocations})
    if not ids:
        raise ValueError("no registered GPU allocations")
    result = subprocess.run(
        ["sacct", "-n", "-X", "-P", "-j", ",".join(ids), "--format=JobID,State%40,ElapsedRaw"],
        text=True, check=True, capture_output=True,
    )
    states = {}
    for row in result.stdout.splitlines():
        task, state, elapsed = row.split("|")[:3]
        if state:
            states[task] = (state.split()[0], int(elapsed or 0))
    return allocations, states


def evaluate_recovery(root: Path, stage: str, allocations: list[Allocation],
                      states: dict[str, tuple[str, int]]) -> dict:
    grid, protocol = read(root/f"{stage}-jobs.json"), read(root/"protocol.json")
    if grid["stage"] != stage or grid["protocol_sha256"] != digest(root/"protocol.json"):
        raise ValueError("scheduler grid does not match the frozen phase")
    panel = load_panel(grid["panel"])
    source_sha = digest(root/"inputs.SHA256SUMS")
    budget = protocol["compute"]
    cap = (budget["initial_scheduled_gpu_hour_ceiling"] + budget["reserved_retry_gpu_hours"]
           if stage == "final" else budget["phase_gpu_hour_cap"])
    spent, reserved = 0, 0
    scheduled = defaultdict(list)
    for item in allocations:
        state, elapsed = states.get(item.task_id, ("UNCONFIRMED", 0))
        spent += elapsed
        if state not in TERMINAL:
            reserved += max(0, 60*item.limits_minutes-elapsed)
        if item.stage == stage:
            scheduled[item.index].append((item, state))
    if scheduled.keys() != set(range(len(grid["tasks"]))):
        raise ValueError("registered Slurm tasks do not cover the exact evaluation grid")
    retry, waiting, exhausted, finalize, complete = [], [], [], [], []
    for index, task in enumerate(grid["tasks"]):
        out = Path(task["output"])
        attempts = scheduled[index]
        pending = [item.task_id for item, state in attempts if state not in TERMINAL]
        if (out/"completed.json").is_file():
            verify_completed(task, panel, grid["panel"]["sha256"], source_sha)
            complete.append(index)
        elif pending:
            waiting.append({"index":index, "scheduler_tasks":pending})
        else:
            expected = shard_seeds(task,panel)
            games, receipts = collect_attempts(out,task,panel["name"],expected,source_sha)
            initial_minutes = attempts[0][0].limits_minutes
            retry_minutes = budget.get("retry_wall_minutes",initial_minutes) if stage=="final" else initial_minutes
            item = {
                "index":index, "task":task["id"], "scored_games":len(games), "missing_games":len(expected)-len(games),
                "minutes":retry_minutes, "recorded_attempts":len(receipts),
                "scheduled_tasks":[{"id":allocation.task_id,"state":state} for allocation,state in attempts],
            }
            if not item["missing_games"]:
                finalize.append(item)
            elif len(receipts) >= grid["evaluation"]["max_attempts"]:
                exhausted.append(item)
            else:
                retry.append(item)
    added = sum(60*item["minutes"] for item in retry)
    return {
        "stage":stage, "grid_sha256":digest(root/f"{stage}-jobs.json"), "phase_budget_gpu_hours":cap,
        "spent_gpu_seconds":spent, "committed_gpu_seconds":reserved, "additional_gpu_seconds_if_all_retries_submitted":added,
        "fits_registered_budget":spent+reserved+added <= 3600*cap,
        "complete":complete, "waiting":waiting, "retry":retry, "exhausted":exhausted, "finalize_on_cpu":finalize,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",type=Path)
    parser.add_argument("stage",choices=("screening","ranking","final"))
    parser.add_argument("--out",type=Path)
    parser.add_argument("--require-complete",action="store_true")
    args = parser.parse_args()
    source_files(args.phase/"inputs.SHA256SUMS")
    source_files(args.phase/f"{args.stage}-jobs.SHA256SUMS")
    allocations, states = accounting(args.phase)
    plan = evaluate_recovery(args.phase,args.stage,allocations,states)
    if args.out:
        atomic_json(args.out,plan)
    print(json.dumps(plan,indent=2))
    if args.require_complete and any(plan[key] for key in ("waiting","retry","exhausted","finalize_on_cpu")):
        raise SystemExit("the stage still has unverified receipts")


if __name__ == "__main__":
    main()
