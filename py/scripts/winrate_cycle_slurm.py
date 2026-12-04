"""Maintain allocation accounting and admit immutable C-cycle jobs."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import sys

from scripts.winrate_fixed_pair import command
from scripts.winrate_fixed_pair_slurm import requested_gpu_slots, slurm_accounting
from scripts.winrate_shards import digest, read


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
                 launcher: Path | None = None) -> dict:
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
    job = command(
        "sbatch", "--parsable", "--partition=rtx-mid", "--gpus=1", f"--cpus-per-task={cpus}", "--mem=36G",
        f"--time={wall_minutes}", f"--job-name=c-cycle-{stage.replace('/', '-')}",
        f"--array={','.join(map(str, indices))}", f"--output={logs}/%x-%A_%a.out", f"--error={logs}/%x-%A_%a.err",
        str(launcher), str(root), str(project), sys.executable, stage, str(registration), registration_sha,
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
