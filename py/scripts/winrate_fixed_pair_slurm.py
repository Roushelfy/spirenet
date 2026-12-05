"""Submit complete fixed-pair shards within one account's rtx-mid allocation."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
from getpass import getuser
import json
import os
from pathlib import Path
import re
import sys
from time import sleep

from scripts.winrate_fixed_pair import GPU_LIMIT, analyze, command, verify_registration
from scripts.winrate_shards import atomic_json, collect_attempts, digest, read, shard_seeds

TERMINAL = frozenset({
    "BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY",
    "PREEMPTED", "REVOKED", "TIMEOUT",
})


def requested_gpu_slots() -> int:
    tasks = command("squeue", "-h", "-r", "-u", getuser(), "-p", "rtx-mid", "-o", "%i").splitlines()
    total = 0
    for job in tasks:
        request = re.search(r"\bReqTRES=(\S+)", command("scontrol", "show", "job", job, "-o"))
        if request is None:
            raise RuntimeError(f"Cannot read resources for {job}")
        gpu = re.search(r"(?:^|,)gres/gpu=(\d+)(?:,|$)", request[1])
        total += int(gpu[1]) if gpu else 0
    return total


def slurm_accounting(ledger: list[dict], wall_seconds: int, cpus_per_task: int) -> tuple[dict, dict]:
    usage, recent = {"gpu_seconds": 0, "cpu_seconds": 0, "reserved_gpu_seconds": 0,
                     "reserved_cpu_seconds": 0}, {}
    if not ledger:
        return usage, recent
    data = command("sacct", "--array", "-X", "-n", "-P", "-j", ",".join(row["job"] for row in ledger),
                   "-o", "JobID,State,ElapsedRaw,AllocCPUS,AllocTRES")
    accounting = {}
    for line in data.splitlines():
        job, state, elapsed, cpus, tres = line.split("|")[:5]
        if state and elapsed and cpus:
            match = re.search(r"(?:^|,)gres/gpu=(\d+)(?:,|$)", tres)
            accounting[job] = (state.split()[0], int(elapsed), int(cpus), int(match[1]) if match else 0)
    for submitted in ledger:
        for index in submitted["indices"]:
            name = f"{submitted['job']}_{index}"
            state, seconds, cpus, gpus = accounting.get(name, ("UNKNOWN", 0, 0, 0))
            usage["gpu_seconds"] += seconds * gpus
            usage["cpu_seconds"] += seconds * cpus
            if state not in TERMINAL:
                usage["reserved_gpu_seconds"] += max(0, wall_seconds - seconds * gpus)
                usage["reserved_cpu_seconds"] += max(0, wall_seconds * cpus_per_task - seconds * cpus)
            recent.setdefault(index, []).append((name, state))
    return usage, recent


def check_runtime(root: Path, trainer: Path) -> None:
    import torch

    expected = read(root / "environment.json")
    gpu = command("nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                  "--format=csv,noheader,nounits")
    name, memory, driver = [value.strip() for value in gpu.split(",")]
    if (command("git", "-C", str(trainer), "rev-parse", "HEAD") != expected["trainer_commit"]
            or sys.version != expected["python"] or str(torch.__version__) != expected["torch"]
            or torch.version.cuda != expected["torch_cuda_build"] or not torch.cuda.is_available()
            or name.removeprefix("NVIDIA ") != expected["gpu_name"].removeprefix("NVIDIA ")
            or int(memory) != expected["gpu_memory_mib"]
            or driver != expected["gpu_driver"]):
        raise RuntimeError("Slurm runtime differs from the frozen hardware or Python environment")


def advance(root: Path, project: Path, dry_run: bool, amendment: Path | None = None) -> bool:
    plan, grid, panel = verify_registration(root)
    protocol_hash = digest(root / "protocol.json")
    ledger_path = root / "job-submissions.jsonl"
    ledger = [json.loads(line) for line in ledger_path.read_text().splitlines()] if ledger_path.exists() else []
    if any(row["protocol_sha256"] != protocol_hash for row in ledger):
        raise ValueError("Allocation ledger belongs to another registration")
    amendment_digest = None
    if amendment is not None:
        runtime = read(amendment)
        if runtime["protocol_sha256"] != protocol_hash:
            raise ValueError("Runtime amendment belongs to another registration")
        for record in (runtime["wrapper"], runtime["checker"]):
            if digest(Path(record["path"])) != record["sha256"]:
                raise ValueError("Runtime amendment wrapper or checker changed")
        amendment_digest = digest(amendment)
    caps = plan["compute"]
    minutes, cpus = caps["wall_minutes_per_shard"], caps["cpus_per_gpu"]
    usage, recent = slurm_accounting(ledger, minutes * 60, cpus)
    pending, unresolved = {}, {}
    complete = live = 0
    for index, task in enumerate(grid["tasks"]):
        allocated = recent.get(index, [])
        output = Path(task["output"])
        if allocated and allocated[-1][1] not in TERMINAL:
            live += 1
            continue
        if (output / "completed.json").exists():
            if not allocated:
                raise ValueError(f"{task['id']} completed outside the frozen ledger")
            complete += 1
            continue
        if not allocated and (output / "attempts").exists():
            raise ValueError(f"{task['id']} has game attempts outside the frozen ledger")
        expected = shard_seeds(task, panel)
        scored, attempts = collect_attempts(output, task, panel["name"], expected,
                                           digest(root / "inputs.SHA256SUMS"))
        if len(attempts) > len(allocated):
            raise ValueError(f"{task['id']} has unregistered launches")
        missing = [seed for seed in expected if seed not in scored]
        if len(allocated) >= caps["max_slurm_attempts_per_shard"]:
            unresolved[index] = {"allocation": allocated, "missing_seeds": missing}
        else:
            pending[index] = {"allocation": allocated, "missing_seeds": missing,
                              "preserved_games": len(scored)}
    occupied = requested_gpu_slots() if pending else None
    gpu_room = caps["gpu_seconds_ceiling"] - usage["gpu_seconds"] - usage["reserved_gpu_seconds"]
    cpu_room = caps["cpu_seconds_ceiling"] - usage["cpu_seconds"] - usage["reserved_cpu_seconds"]
    headroom = 0 if occupied is None else max(0, min(
        GPU_LIMIT - occupied, gpu_room // (minutes * 60), cpu_room // (minutes * 60 * cpus),
    ))
    selected = list(pending)[:headroom]
    snapshot = {**usage, "protocol_sha256": protocol_hash, "complete_shards": complete, "live_shards": live,
                "eligible_shards": len(pending), "exhausted_shards": unresolved,
                "account_rtx_mid_requested_gpus": occupied, "next_indices": selected}
    if dry_run:
        print(json.dumps(snapshot))
        return False
    atomic_json(root / "allocation.json", snapshot)
    if complete == len(grid["tasks"]):
        print(analyze(root)["decision"], flush=True)
        return True
    if selected:
        trainer = Path(plan["trainer"]["path"])
        for relative in ("logs", "cache/cuda", "tmp"):
            (root / relative).mkdir(parents=True, exist_ok=True)
        wrapper = str(trainer / "py/scripts/winrate_fixed_pair.sbatch")
        launch_args = [str(root), str(project), sys.executable, str(trainer),
                       digest(root / "registration.SHA256SUMS")]
        if amendment is not None:
            wrapper = runtime["wrapper"]["path"]
            launch_args.extend((str(amendment), amendment_digest))
        job = command(
            "sbatch", "--parsable", "--partition=rtx-mid", "--gpus=1", f"--cpus-per-task={cpus}",
            f"--mem={caps['memory_per_task']}", f"--time={minutes}", "--job-name=spire-Cfixed-V",
            f"--array={','.join(map(str, selected))}", f"--output={root}/logs/validation-%A_%a.out",
            f"--error={root}/logs/validation-%A_%a.err", wrapper, *launch_args,
        ).split(";")[0]
        if not job.isdecimal():
            raise RuntimeError(f"Slurm returned an invalid array identifier {job!r}")
        record = {"job": job, "protocol_sha256": protocol_hash, "indices": selected,
                  "runtime_amendment_sha256": amendment_digest,
                  "retries": {index: pending[index] for index in selected if pending[index]["allocation"]},
                  "submitted_utc": datetime.now(timezone.utc).isoformat()}
        with ledger_path.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        print(f"{job} admitted {len(selected)} shards ({occupied + len(selected)}/{GPU_LIMIT} GPUs)", flush=True)
    elif not live and (not pending or min(gpu_room // (minutes * 60), cpu_room // (minutes * 60 * cpus)) <= 0):
        raise RuntimeError("Validation is incomplete and the registered allocation disallows further attempts")
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check-runtime", "advance", "watch"))
    parser.add_argument("root", type=Path)
    parser.add_argument("project_or_trainer", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--runtime-amendment", type=Path)
    args = parser.parse_args()
    if args.action == "check-runtime":
        check_runtime(args.root, args.project_or_trainer)
        return
    lock_path = args.project_or_trainer / ".rtx-mid-admission.lock"
    while True:
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            finished = advance(args.root, args.project_or_trainer, args.dry_run, args.runtime_amendment)
        if finished or args.action != "watch" or args.dry_run:
            return
        sleep(30)


if __name__ == "__main__":
    main()
