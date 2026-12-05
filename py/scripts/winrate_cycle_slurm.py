"""Maintain allocation accounting and admit immutable C-cycle jobs."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
from math import ceil
import os
from pathlib import Path
import sys

from scripts.winrate_fixed_pair import command
from scripts.winrate_fixed_pair_slurm import TERMINAL, requested_gpu_slots, slurm_accounting
from scripts.winrate_shards import collect_attempts, digest, load_panel, read, shard_seeds


@contextmanager
def admission_lock(project: Path):
    with (project / ".rtx-mid-admission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def ledger(root: Path) -> list[dict]:
    path = root / "job-submissions.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    for row in rows:
        if digest(Path(row["registration"])) != row["registration_sha256"]:
            raise ValueError("Cycle allocation ledger points at changed protocol inputs")
    return rows


def accounting(rows: list[dict]) -> tuple[dict, dict]:
    total, actual = Counter(), {}
    limits = {(row["wall_minutes"], row["cpus"]) for row in rows}
    for minutes, cpus in limits:
        group = [row for row in rows if (row["wall_minutes"], row["cpus"]) == (minutes, cpus)]
        usage, statuses = slurm_accounting(group, minutes * 60, cpus)
        total.update(usage)
        for item in group:
            for index in item["indices"]:
                matches = statuses.get(index, ())
                name = f"{item['job']}_{index}"
                actual[name] = next(state for job, state in matches if job == name)
    return dict(total), actual


def admit_locked(root: Path, project: Path, stage: str, registration: Path, indices: list[int], *,
                 wall_minutes: int, remaining_reserve_seconds: int = 0,
                 launcher: Path | None = None, signal_before_timeout: bool = False) -> dict:
    rows = ledger(root)
    plan = read(root / "protocol.json")
    caps = plan["budget"]
    usage, _ = accounting(rows)
    cpus = 8
    seconds = wall_minutes * 60 * len(indices)
    if not indices or len(indices) != len(set(indices)):
        raise ValueError("A Slurm admission requires distinct nonempty task indices")
    requested = requested_gpu_slots()
    if requested + len(indices) > caps["rtx_mid_requested_gpus"]:
        raise RuntimeError(f"RTX Mid currently has {requested} requested slots")
    if (usage.get("gpu_seconds", 0) + usage.get("reserved_gpu_seconds", 0)
            + seconds + remaining_reserve_seconds > caps["gpu_seconds"]
            or usage.get("cpu_seconds", 0) + usage.get("reserved_cpu_seconds", 0)
            + (seconds + remaining_reserve_seconds) * cpus > caps["cpu_seconds"]):
        raise RuntimeError("Cycle allocation and reserve cannot fit within the whole-cycle cap")
    launcher = launcher or Path(__file__).with_name("winrate_cycle_eval.sbatch")
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    (root / "cache/cuda").mkdir(parents=True, exist_ok=True)
    registration_sha = digest(registration)
    notification = ["--signal=B:USR1@120"] if signal_before_timeout else []
    job = command(
        "sbatch", "--parsable", "--partition=rtx-mid", "--gpus=1", f"--cpus-per-task={cpus}", "--mem=36G",
        f"--time={wall_minutes}", f"--job-name=c-cycle-{stage.replace('/', '-')}",
        f"--array={','.join(map(str, indices))}", f"--output={logs}/%x-%A_%a.out", f"--error={logs}/%x-%A_%a.err",
        *notification, str(launcher), str(root), str(project), sys.executable, stage, str(registration), registration_sha,
    ).split(";")[0]
    if not job.isdecimal():
        raise RuntimeError(f"Unexpected Slurm job identifier {job!r}")
    result = {
        "job": job, "stage": stage, "indices": indices, "cpus": cpus, "wall_minutes": wall_minutes,
        "submitted_utc": datetime.now(timezone.utc).isoformat(), "requested_slots_before": requested,
        "registration": str(registration), "registration_sha256": registration_sha,
        "launcher_sha256": digest(launcher), "remaining_reserve_seconds": remaining_reserve_seconds,
        "prior_usage": usage,
    }
    with (root / "job-submissions.jsonl").open("a") as stream:
        stream.write(json.dumps(result) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return result


def advance_evaluation(root: Path, project: Path, registration: Path, *, reserve_after: int) -> dict:
    from scripts.winrate_shards import atomic_json

    with admission_lock(project):
        plan = read(registration)
        stage = plan["stage"]
        all_rows = ledger(root)
        rows = [row for row in all_rows if row["stage"] == stage]
        if any(row["registration"] != str(registration) for row in rows):
            raise ValueError(f"{stage} already has an allocation for different inputs")
        recoveries = [row for row in all_rows if row["stage"] == f"{stage}-recovery"]
        if any(read(Path(row["registration"]))["original_grid"]["sha256"] != digest(registration)
               for row in recoveries):
            raise ValueError(f"{stage} has a recovery for a different original grid")
        usage, status = accounting(rows + recoveries)
        recoveries = [row for row in recoveries
                      if any(status[f"{row['job']}_{index}"] != "CANCELLED" for index in row["indices"])]
        panel = load_panel(plan["panel"])
        source = plan["evaluator"]["source"]["sha256"]
        retries = sum(len(row["indices"]) for row in rows) - len({idx for row in rows for idx in row["indices"]})
        retries += ceil(sum(row["wall_minutes"] * len(row["indices"]) for row in recoveries)
                        / plan["compute"]["wall_minutes"])
        retry_limit = plan["compute"]["max_retry_allocations"]
        pending, retry, live, complete = [], [], [], []
        for index, task in enumerate(plan["tasks"]):
            attempts = [f"{row['job']}_{index}" for row in rows + recoveries if index in row["indices"]]
            output = Path(task["output"])
            if attempts and status[attempts[-1]] not in TERMINAL:
                live.append(index)
                continue
            if (output / "completed.json").is_file():
                if not attempts:
                    raise ValueError(f"{task['id']} ran outside the allocation ledger")
                complete.append(index)
                continue
            expected = shard_seeds(task, panel)
            scored, runs = collect_attempts(output, task, panel["name"], expected, source)
            if len(runs) > len(attempts):
                raise ValueError(f"{task['id']} ran outside the allocation ledger")
            if not attempts:
                pending.append(index)
                continue
            state = status[attempts[-1]]
            if len(attempts) >= 2:
                raise RuntimeError(f"{task['id']} exhausted the registered retries at {len(scored)}/{len(expected)} games")
            if state == "FAILED" and not scored:
                raise RuntimeError(f"{task['id']} failed before scoring. Inspect {attempts[-1]} before retrying")
            if runs and runs[-1]["process"] and runs[-1]["process"]["exit_code"] and not runs[-1]["result_sha256"]:
                raise RuntimeError(f"{task['id']} has no finalized evaluator result. Inspect {attempts[-1]} before retrying")
            retry.append(index)
        if len(retry) > retry_limit - retries:
            raise RuntimeError(f"{stage} has more unresolved tasks than its frozen retry allocation")
        room = read(root / "protocol.json")["budget"]["rtx_mid_requested_gpus"] - requested_gpu_slots()
        selected = (pending + retry)[:max(0, room)]
        submission = None
        if selected:
            wall = plan["compute"]["wall_minutes"]
            spare = retry_limit - retries - sum(index in retry for index in selected)
            phase_remaining = (len(pending) - sum(index in pending for index in selected) + spare) * wall * 60
            submission = admit_locked(root, project, stage, registration, selected, wall_minutes=wall,
                                      remaining_reserve_seconds=reserve_after + phase_remaining)
        snapshot = {"stage": stage, "completed": len(complete), "total": len(plan["tasks"]),
                    "active": len(live), "pending": len(pending), "retry_waiting": len(retry), "usage": usage,
                    "submission": submission}
        atomic_json(registration.parent / "allocation.json", snapshot)
        return snapshot
