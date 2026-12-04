"""Admit the continuation training and development grid under the shared RTX quota."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import sys
from time import sleep

from scripts.winrate_continuation_outcomes import STAGES, analyze, evaluation_models, frozen_task, grid, prepare_tasks
from scripts.winrate_continuation_wave import SUITES
from scripts.winrate_fixed_pair import GPU_LIMIT, command, reference
from scripts.winrate_fixed_pair_slurm import TERMINAL, requested_gpu_slots
from scripts.winrate_shards import (
    atomic_json, collect_attempts, digest, load_panel, read, shard_seeds, source_files,
)


def accounting(ledger: list[dict], cpus: int) -> tuple[dict, dict]:
    records = {}
    totals = Counter()
    if not ledger:
        return totals, records
    text = command("sacct", "-X", "-n", "-P", "-j", ",".join(item["job"] for item in ledger),
                   "-o", "JobID,State,ElapsedRaw,AllocCPUS,AllocTRES")
    for line in text.splitlines():
        job, state, seconds, allocated_cpus, tres = line.split("|")[:5]
        if state and seconds and allocated_cpus:
            match = re.search(r"(?:^|,)gres/gpu=(\d+)(?:,|$)", tres)
            records[job] = {"state": state.split()[0], "elapsed_seconds": int(seconds),
                            "allocated_cpus": int(allocated_cpus), "gpus": int(match[1]) if match else 0}
    for item in ledger:
        result = records.get(item["job"], {})
        replay = item["stage"].startswith("replay")
        prefix = "diagnostic" if replay else "scored"
        spent_gpu = result.get("elapsed_seconds", 0) * result.get("gpus", 0)
        spent_cpu = result.get("elapsed_seconds", 0) * result.get("allocated_cpus", 0)
        totals[f"{prefix}_gpu_seconds"] += spent_gpu
        totals[f"{prefix}_cpu_seconds"] += spent_cpu
        if result.get("state") not in TERMINAL:
            wall = item["wall_minutes"] * 60
            totals[f"{prefix}_gpu_reserved_seconds"] += max(0, wall - spent_gpu)
            totals[f"{prefix}_cpu_reserved_seconds"] += max(0, wall * cpus - spent_cpu)
    return dict(totals), records


def submit(root: Path, plan: dict, project: Path, stage: str, item: str, minutes: int, **fields) -> dict:
    trainer = Path(plan["trainer"]["path"])
    caps = plan["compute"]
    manifest = root / "inputs.SHA256SUMS"
    stdout = f"{root}/logs/{stage}-{item}-%j.out"
    stderr = f"{root}/logs/{stage}-{item}-%j.err"
    options = (
        "sbatch", "--parsable", "--partition=rtx-mid", "--gpus=1", f"--cpus-per-task={caps['cpus_per_gpu']}",
        f"--mem={caps['memory_per_task']}", f"--time={minutes}", f"--job-name=spire-U-{stage}",
        f"--output={stdout}", f"--error={stderr}",
    )
    if stage == "train":
        launcher = trainer / "py/scripts/winrate_continuation.sbatch"
        if "launcher_amendment" in fields:
            amendment_path = Path(fields["launcher_amendment"]["path"])
            if digest(amendment_path) != fields["launcher_amendment"]["sha256"]:
                raise ValueError("Continuation launcher amendment changed")
            amendment = read(amendment_path)
            launcher = Path(amendment["wrapper"]["path"])
            if (amendment["protocol_sha256"] != digest(root / "protocol.json")
                    or digest(launcher) != amendment["wrapper"]["sha256"]):
                raise ValueError("Continuation launcher is outside the frozen amendment")
        fields["launcher_sha256"] = digest(launcher)
        args = ("--signal=B:USR1@120", str(launcher),
                str(root), str(project), sys.executable, str(trainer), digest(manifest), stage, item)
    elif stage == "replay-repair":
        amendment_path = root / "replay-amendment/manifest.json"
        amendment = read(amendment_path)
        checker = Path(amendment["checker"]["path"])
        if (amendment["protocol_sha256"] != digest(root / "protocol.json")
                or digest(checker) != amendment["checker"]["sha256"]):
            raise ValueError("Replay repair changed its diagnostic implementation")
        fields["amendment_sha256"] = digest(amendment_path)
        fixture = Path(plan["replay"][item]["path"]).parent
        script = " && ".join((
            shlex.join(("cd", str(trainer / "py"))),
            shlex.join(("export", f"PYTHONPATH={trainer}/py", "PYTHONDONTWRITEBYTECODE=1", "OMP_NUM_THREADS=2",
                        "OPENBLAS_NUM_THREADS=2", "CUBLAS_WORKSPACE_CONFIG=:4096:8", f"TMPDIR={root}/tmp")),
            shlex.join(("sha256sum", "-c", "--quiet", str(manifest))),
            "printf '%s  %s\\n' " + shlex.join((amendment["checker"]["sha256"], str(checker)))
            + " | sha256sum -c --quiet",
            shlex.join((sys.executable, "-B", "-m", "scripts.winrate_fixed_pair_slurm", "check-runtime",
                        str(root), str(trainer))),
            shlex.join(("exec", sys.executable, "-B", str(checker), item, str(root), str(fixture),
                        str(root / f"diagnostics/{item}-repaired"))),
        ))
        args = ("--wrap=" + script,)
    else:
        jobs = root / "scoring-submissions" / stage / f"{item}.json"
        fields["grid_sha256"] = digest(jobs)

        def shell(*pieces) -> str:
            return shlex.join(map(str, pieces))

        script = " && ".join((
            shell("cd", trainer / "py"),
            shell("export", f"PYTHONPATH={trainer}/py", "PYTHONDONTWRITEBYTECODE=1",
                  f"DOTNET_ROOT={project}/builds/dotnet9", f"SPIREHOST_GAME_DIR={project}/assets/game",
                  f"CUDA_CACHE_PATH={root}/cache/cuda", f"TMPDIR={root}/tmp",
                  "OPENBLAS_NUM_THREADS=2", "OMP_NUM_THREADS=2"),
            'export PATH="$DOTNET_ROOT:$PATH"',
            "printf '%s  %s\\n' " + shlex.join((digest(manifest), str(manifest))) + " | sha256sum -c --quiet",
            shell(sys.executable, "-B", "-m", "scripts.winrate_fixed_pair_slurm", "check-runtime", root, trainer),
            shell("exec", sys.executable, "-B", "-m", "scripts.winrate_shards",
                  "--jobs", jobs, "--jobs-sha256", fields["grid_sha256"], "--index", fields["index"],
                  "--engine", trainer / "py/scripts/eval_combat_macro.py", "--source-manifest", manifest),
        ))
        args = ("--wrap=" + script,)
    job = command(*options, *args).split(";")[0]
    if not job.isdecimal():
        raise ValueError(f"Slurm returned an invalid allocation identifier {job!r}")
    record = {"job": job, "stage": stage, "item": item, "wall_minutes": minutes,
              "protocol_sha256": digest(root / "protocol.json"), **fields,
              "submitted_utc": datetime.now(timezone.utc).isoformat()}
    ledger = root / "job-submissions.jsonl"
    with ledger.open("a") as stream:
        stream.write(json.dumps(record) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(f"{job} {stage} {item}", flush=True)
    return record


def recovery_state(root: Path, plan: dict, ledger: list[dict], actual: dict) -> dict:
    readiness = {}
    for suite in SUITES:
        choices = (
            ("replay-repair", root / f"diagnostics/{suite}-repaired/result.json"),
            ("replay", root / f"diagnostics/{suite}/result.json"),
        )
        for stage, path in choices:
            submitted = [item for item in ledger if item["stage"] == stage and item["item"] == suite]
            if not path.exists() or not submitted:
                continue
            last = submitted[-1]
            if actual.get(last["job"], {}).get("state") != "COMPLETED":
                continue
            replay = read(path)
            refs = read(Path(plan["references"]["path"]))
            if (not replay["passed"] or replay["suite"] != suite
                    or replay["parent_sha256"] != refs["parents"][suite]["sha256"]
                    or replay["fixture_collection_sha256"] != plan["replay"][suite]["sha256"]):
                raise ValueError(f"Replay receipt for {suite} changes its fixture or parent")
            readiness[suite] = reference(path) | {"slurm_job": last["job"]}
            break
    return readiness


def advance(root: Path, project: Path, dry_run: bool) -> bool:
    plan = read(root / "protocol.json")
    ledger_path = root / "job-submissions.jsonl"
    records = [json.loads(line) for line in ledger_path.read_text().splitlines()] if ledger_path.exists() else []
    protocol_sha = digest(root / "protocol.json")
    if any(item["protocol_sha256"] != protocol_sha for item in records):
        raise ValueError("Continuation allocation ledger changed protocols")
    caps = plan["compute"]
    cpus = caps["cpus_per_gpu"]
    spent, actual = accounting(records, cpus)
    last = {(item["stage"], item["item"]): item for item in records}
    readiness = recovery_state(root, plan, records, actual)
    warnings = {}
    trained = set()
    diagnostics, candidates = [], []
    launcher_repair_path = root / "train-launcher-amendment/manifest.json"
    launcher_repair = read(launcher_repair_path) if launcher_repair_path.exists() else {}
    amendment_path = root / "replay-amendment/manifest.json"
    if amendment_path.exists():
        amendment = read(amendment_path)
        for suite, original in amendment["original_jobs"].items():
            if suite in readiness:
                continue
            repaired = last.get(("replay-repair", suite))
            original_state = actual.get(original, {}).get("state")
            if repaired is None and original_state in TERMINAL - {"COMPLETED"}:
                diagnostics.append(("replay-repair", suite, amendment["wall_minutes_per_repair"], {}))
            elif repaired is not None:
                stat = actual.get(repaired["job"], {}).get("state")
                if stat in TERMINAL:
                    warnings[f"replay-{suite}"] = {"state": stat, "job": repaired["job"]}
    for run in plan["runs"]:
        name = run["name"]
        allocation = last.get(("train", name))
        endpoint = root / f"train/{name}/ckpt/d1m-continuation.json"
        if allocation is not None:
            stat = actual.get(allocation["job"], {}).get("state")
            if endpoint.exists() and stat == "COMPLETED":
                trained.add(name)
            elif stat in TERMINAL:
                if (stat == "FAILED" and allocation["job"] == launcher_repair.get("zero_decision_jobs", {}).get(name)
                        and not (root / f"train/{name}/train_state.json").exists()
                        and not (root / f"train/{name}/ckpt/latest.pt").exists()):
                    candidates.append(("train", name, run["wall_minutes"], {
                        "replay": readiness[run["suite"]], "suite": run["suite"], "prior_job": allocation["job"],
                        "launcher_amendment": reference(launcher_repair_path),
                    }))
                else:
                    warnings[name] = {"state": stat, "job": allocation["job"]}
        elif run["suite"] in readiness:
            candidates.append(("train", name, run["wall_minutes"],
                               {"replay": readiness[run["suite"]], "suite": run["suite"]}))
    eval_completed = eval_ready = 0
    eval_total = caps["development_completed_game_ceiling"] // plan["evaluation"]["shard_size"]
    for stage in STAGES:
        prepared = prepare_tasks(root, stage, evaluation_models(root, stage, ready_only=True))
        panel = load_panel(prepared["panel"])
        eval_ready += len(prepared["tasks"])
        for task in prepared["tasks"]:
            key = task["id"]
            allocation = last.get((stage, key))
            output = Path(task["output"])
            score = output / "completed.json"
            extra = {"index": 0, "suite": task["checkpoint"]["suite"]}
            if dry_run:
                gate_file = root / "scoring-submissions" / stage / f"{key}.json"
            else:
                gate_file = frozen_task(root, stage, prepared, task)
            if allocation is None:
                if score.exists():
                    raise ValueError(f"{key} evaluated outside the allocation ledger")
            else:
                if allocation["grid_sha256"] != digest(gate_file):
                    raise ValueError(f"{key} changed its registered game and policy pair")
                stat = actual.get(allocation["job"], {}).get("state")
                if stat not in TERMINAL:
                    continue
                if score.exists():
                    eval_completed += 1
                    continue
                attempts = sum(row["stage"] == stage and row["item"] == key for row in records)
                if attempts >= plan["evaluation"]["max_attempts"]:
                    warnings[key] = {"state": stat, "job": allocation["job"], "attempts": attempts}
                    continue
                expected = shard_seeds(task, panel)
                scored, _ = collect_attempts(output, task, panel["name"], expected, digest(root / "inputs.SHA256SUMS"))
                extra["prior_job"] = allocation["job"]
                extra["missing_seeds"] = [seed for seed in expected if seed not in scored]
            candidates.append((stage, key, caps["eval_wall_minutes_per_shard"], extra))
    if eval_ready > eval_total:
        raise ValueError("The available development shards exceed their registered game allocation")
    v_root = Path(plan["validation_protocol"]["path"]).parent
    v_status = read(v_root / "allocation.json")
    # Let V submit all of its available shards before admitting scored U work.
    v_priority = v_status.get("eligible_shards", 0) > 0
    gpus = requested_gpu_slots()
    slots = max(0, GPU_LIMIT - gpus)
    gpu_budget = (caps["gpu_seconds_ceiling"] - spent.get("scored_gpu_seconds", 0)
                  - spent.get("scored_gpu_reserved_seconds", 0))
    cpu_budget = (caps["cpu_seconds_ceiling"] - spent.get("scored_cpu_seconds", 0)
                  - spent.get("scored_cpu_reserved_seconds", 0))
    selected = []
    diagnostic_gpu_room = (caps["replay_diagnostic_gpu_seconds_ceiling"]
                           - spent.get("diagnostic_gpu_seconds", 0)
                           - spent.get("diagnostic_gpu_reserved_seconds", 0))
    diagnostic_cpu_room = (caps["replay_diagnostic_cpu_seconds_ceiling"]
                           - spent.get("diagnostic_cpu_seconds", 0)
                           - spent.get("diagnostic_cpu_reserved_seconds", 0))
    for stage, suite, minutes, fields in diagnostics:
        seconds = minutes * 60
        if slots <= 0:
            break
        if seconds > diagnostic_gpu_room or cpus * seconds > diagnostic_cpu_room:
            continue
        selected.append((stage, suite, minutes, fields))
        diagnostic_gpu_room -= seconds
        diagnostic_cpu_room -= cpus * seconds
        slots -= 1
    for stage, name, minutes, fields in candidates:
        seconds = minutes * 60
        if slots <= 0 or v_priority:
            break
        if seconds > gpu_budget or cpus * seconds > cpu_budget:
            continue
        selected.append((stage, name, minutes, fields))
        slots -= 1
        gpu_budget -= seconds
        cpu_budget -= cpus * seconds
    snapshot = {"protocol_sha256": protocol_sha, "readiness": readiness, "valid_training_endpoints": sorted(trained),
                "development_tasks_complete": eval_completed, "development_tasks_total": eval_total,
                "development_tasks_ready": eval_ready,
                "allocation_usage": spent, "allocations": actual, "blocked_items": warnings,
                "available_items": len(candidates), "giving_v_priority": v_priority,
                "account_rtx_mid_requested_gpus": gpus, "next_items": [item[1] for item in selected]}
    if dry_run:
        print(json.dumps(snapshot))
        return False
    atomic_json(root / "allocation.json", snapshot)
    if len(trained) == len(plan["runs"]) and eval_completed == eval_total:
        for stage in STAGES:
            grid(root, stage)
        analyze(root)
        return True
    if selected:
        source_files(root / "inputs.SHA256SUMS")
        for stage, name, minutes, fields in selected:
            submit(root, plan, project, stage, name, minutes, **fields)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    lock_path = args.project / ".rtx-mid-admission.lock"
    while True:
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            completed = advance(args.root, args.project, args.dry_run)
        if completed or not args.watch or args.dry_run:
            return
        sleep(30)


if __name__ == "__main__":
    main()
