"""Reconcile exact continuation stops, optimizer exposure, and allocated resource costs."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from statistics import mean

import torch

from scripts.verify_continuation_replay import optimizer_parameter_ids
from scripts.verify_specialist_resume import require_equal
from scripts.winrate_continuation_slurm import accounting
from scripts.winrate_continuation_wave import LABELS, freeze_stop
from scripts.winrate_fixed_pair import command, freeze, reference
from scripts.winrate_fixed_pair_slurm import TERMINAL
from scripts.winrate_shards import read
from spire.continuation import object_sha256
from spire.learner import Learner
from spire.tokenize import Tokenizer
from spire.train import build_net, load_config, load_vocab

MODES = ("combat", "macro")


def audit_boundary(root: Path) -> dict:
    protocol = read(root / "protocol.json")
    refs = read(Path(protocol["references"]["path"]))
    c = refs["parents"]["C"]
    parent = torch.load(c["path"], map_location="cpu", weights_only=True)
    cfg = load_config(c["training_config"]["path"])
    vocab, catalog = load_vocab(cfg)
    tokenizer = Tokenizer(vocab, cfg.tokenizer)
    learner = Learner(build_net(cfg, tokenizer, catalog), tokenizer, cfg.ppo, device="cpu",
                      fast=False, graphs=False)
    ids = optimizer_parameter_ids(learner, parent["optimizer"])
    del learner
    manifest = read(Path(c["parameter_manifest"]["path"]))
    prefixes = [item for item in manifest["parameters"] if item["stage"] == "prefix"]
    result = {}
    for run in protocol["runs"]:
        stop = freeze_stop(root, run["name"], "d100k", create=False)
        if not stop["continuation"]["boundary_transition"] or stop["continuation"]["run_start"] != 1:
            raise ValueError(f"{run['name']}: first exact-aligned boundary is absent")
        row = {"checkpoint": stop["checkpoint"], "native_ema_clocks": stop["counters"],
               "stage": stop["continuation"]["stage_this_start"]}
        if run["suite"] == "C":
            saved = torch.load(stop["checkpoint"]["path"], map_location="cpu", weights_only=True)
            changed = Counter()
            exact = Counter()
            for item in prefixes:
                name, owner = item["name"], item["owner"]
                if row["stage"] == "suffix_only":
                    index = ids[name]
                    for key in ("model", "ema"):
                        exact[f"{owner}_{key}"] += require_equal(parent[key][name], saved[key][name], name)
                    exact[f"{owner}_adam"] += require_equal(parent["optimizer"]["state"].get(index),
                                                           saved["optimizer"]["state"].get(index), name)
                else:
                    changed[owner] += not torch.equal(parent["model"][name], saved["model"][name])
            row["exact_frozen_tensors"] = dict(exact)
            row["changed_trainable_prefix_tensors"] = dict(changed)
            if row["stage"] == "all" and any(changed[mode] == 0 for mode in MODES):
                raise ValueError(f"{run['name']}: full continuation omitted an expert's prefix")
        result[run["name"]] = row
    evidence = {"protocol": reference(root / "protocol.json"), "c_parent": reference(Path(c["path"])),
                "exact_100k_stops": result}
    freeze(root / "stage-boundary-audit.json", evidence)
    return evidence


def job_starts(records: list[dict]) -> dict:
    starts = {}
    data = command("sacct", "-X", "-n", "-P", "-j", ",".join(record["job"] for record in records),
                   "-o", "JobID,Start,End")
    for line in data.splitlines():
        job, start, end = line.split("|")[:3]
        if start not in ("Unknown", "None", "") and end not in ("Unknown", "None", ""):
            starts[job] = (datetime.fromisoformat(start).timestamp(), datetime.fromisoformat(end).timestamp())
    return starts


def actual_cpu_seconds(records: list[dict]) -> dict[str, float]:
    """Allocation rows carry cumulative process CPU time; omit their nested job steps."""
    jobs = {record["job"] for record in records}
    data = command("sacct", "-n", "-P", "-j", ",".join(sorted(jobs)), "-o", "JobID,TotalCPU")
    totals = {}
    for line in data.splitlines():
        job, value = line.split("|")[:2]
        if job not in jobs or not value:
            continue
        days, clock = value.split("-", 1) if "-" in value else ("0", value)
        seconds = 0.0
        for field in clock.split(":"):
            seconds = 60 * seconds + float(field)
        totals[job] = int(days) * 86400 + seconds
    return totals


def audit_run(root: Path, plan: dict, run: dict, job_records: list[dict], resources: dict,
              accounting_starts: dict, recovery: dict | None) -> dict:
    name = run["name"]
    directory = root / "train" / name
    metrics = directory / "metrics.jsonl"
    with metrics.open() as stream:
        rows = [json.loads(line) for line in stream]
    learner = [row for row in rows if row["kind"] == "learner"]
    stops = [row for row in rows if row.get("what") == "stop"]
    starts = [row for row in rows if row.get("what") == "start"]
    lifetimes = []
    for start, stop in zip(starts, stops, strict=True):
        if stop["reason"] == "max_env_decisions":
            lifetimes.append((start, stop))
        elif (recovery is None or recovery["start_event"] != start or recovery["stop_event"] != stop
              or recovery["additional_decisions_in_failed_start"] != 0):
            raise ValueError(f"{name}: incomplete exact-budget process lifetime evidence")
    summaries = {}
    initial = run["initial_updates"]
    previous_updates = initial
    refs = read(Path(plan["references"]["path"]))
    parent_clock = refs["parents"][run["suite"]]["counters"]["ema_steps"]
    previous_clock = parent_clock
    totals = Counter()
    for label, (start, stop) in zip(LABELS, lifetimes, strict=True):
        receipt = freeze_stop(root, name, label, create=False)
        state = read(Path(receipt["train_state"]["path"]))
        updates = receipt["counters"]["updates"]
        clock = receipt["counters"]["ema_steps"]
        phase = [row for row in learner if previous_updates < row["updates"] <= updates]
        if (clock <= previous_clock or not phase
                or [row["updates"] for row in phase] != list(range(previous_updates + 1, updates + 1))):
            raise ValueError(f"{name}: clocks or applied update evidence were lost at {label}")
        stage = receipt["continuation"]["stage_this_start"]
        nonzero = Counter()
        for row in phase:
            if row.get("illegal_chosen", 0) or row.get("nonfinite_skipped", 0):
                raise ValueError(f"{name}: illegal action or nonfinite optimizer update")
            optimization = row["optimization_modes"]
            if run["suite"] == "A1":
                if set(optimization["partitions"]) != {"shared"} or "experts" in row:
                    raise ValueError(f"{name}: A1 lost its native single-model diagnostic contract")
            else:
                for expert in MODES:
                    prefix = optimization["parameter_stage"][f"{expert}_prefix"]
                    suffix = optimization["parameter_stage"][f"{expert}_suffix"]
                    active = prefix["trainable_parameters"] > 0
                    if active != (stage == "all") or (not active and prefix["parameter_displacement_l2"] != 0):
                        raise ValueError(f"{name}: {expert} violated its registered prefix stage")
                    nonzero[f"{expert}_prefix"] += prefix["parameter_displacement_l2"] > 0
                    nonzero[f"{expert}_suffix"] += suffix["parameter_displacement_l2"] > 0
            for mode in MODES:
                exposure = optimization["modes"][mode]
                totals[f"{mode}_unique_applied_value"] += exposure["unique_applied"]["value"]
                totals[f"{mode}_applied_value_exposures"] += exposure["applied_exposures"]["value"]
                totals[f"{mode}_unique_applied_policy"] += exposure["unique_applied"]["policy"]
                totals[f"{mode}_applied_policy_exposures"] += exposure["applied_exposures"]["policy"]
            totals["learner_input_rows"] += row["samples"]
            totals["confidence_filtered"] += row.get("conf_dropped", 0)
        if run["suite"] == "C" and any(not nonzero[f"{mode}_suffix"] or (
            stage == "all" and not nonzero[f"{mode}_prefix"]
        ) for mode in MODES):
            raise ValueError(f"{name}: neither side of the stage contract may silently omit learning")
        terminal_checkpoints = [row for row in rows if row["kind"] == "checkpoint"
                                and row["reason"] == "final" and row["updates"] == updates
                                and start["t"] <= row["t"] <= stop["t"]]
        if len(terminal_checkpoints) != 1:
            raise ValueError(f"{name}: cannot determine final queue exposure at {label}")
        ring = terminal_checkpoints[0]["ring_modes"]
        totals["stale_dropped"] += sum(ring["stale_dropped"].values())
        totals["capacity_dropped"] += sum(ring["capacity_dropped"].values())
        allocated_gpu_seconds = 0
        for allocation in job_records:
            job = allocation["job"]
            allocated = resources[job]
            seconds = allocated["elapsed_seconds"]
            if label != LABELS[-1] and seconds:
                seconds = max(0, min(seconds, stop["t"] - accounting_starts[job][0]))
            allocated_gpu_seconds += seconds * allocated["gpus"]
        summaries[label] = {
            "decision_stop": state["decisions"], "learner_updates": updates - initial, "ema_steps": clock,
            "phase": stage, "run_start": state["starts"], "learner_stage_displacements": dict(nonzero),
            "gpu_hours": allocated_gpu_seconds / 3600,
            "samples_and_exposures": dict(totals),
            "checkpoint": receipt["checkpoint"],
            "outcome_counters": {key: state[key] for key in (
                "aborted", "shutdown", "error", "lost", "overflow", "decision_cap", "turn_cap", "pile_cap",
            )},
        }
        previous_updates, previous_clock = updates, clock
    gpu = [item for row in rows if row["kind"] == "gpu" for item in row["gpus"]]
    sampled = {"samples": len(gpu)}
    if gpu:
        sampled.update(mean_utilization_percent=mean(item["util"] for item in gpu),
                       peak_memory_mib=max(item["mem_used_mb"] for item in gpu))
    return {"registered": run, "slurm": [row | resources[row["job"]] for row in job_records],
            "metrics": reference(metrics), "stops": summaries, "zero_decision_start_recovery": recovery,
            "gpu_samples": sampled}


def run(root: Path, *, train_only: bool = False) -> dict:
    protocol = read(root / "protocol.json")
    ledger_path = root / "job-submissions.jsonl"
    with ledger_path.open() as stream:
        ledger = [json.loads(line) for line in stream]
    totals, resources = accounting(ledger, protocol["compute"]["cpus_per_gpu"])
    train_jobs = [row for row in ledger if row["stage"] == "train"]
    for row in train_jobs if train_only else ledger:
        if resources.get(row["job"], {}).get("state") not in TERMINAL:
            raise ValueError("Wait for complete Slurm accounting before finalizing the resource audit")
    amendment = root / "roster-recovery/manifest.json"
    recoveries = read(amendment)["branches"] if amendment.exists() else {}
    audit_path = root / "training-lifetimes.json"
    audit_identity = {
        "protocol": reference(root / "protocol.json"),
        "train_allocations_sha256": object_sha256([row | resources[row["job"]] for row in train_jobs]),
        "roster_recovery": reference(amendment) if recoveries else None,
    }
    if audit_path.exists():
        saved = read(audit_path)
        if any(saved[key] != value for key, value in audit_identity.items()):
            raise ValueError("The audited training inputs changed")
        audits = saved["runs"]
    else:
        starts = job_starts(train_jobs)
        audits = {}
        for record in protocol["runs"]:
            name = record["name"]
            allocations = [row for row in train_jobs if row["item"] == name]
            recovery = recoveries.get(name)
            if recovery is not None and allocations[-1]["roster_recovery"]["sha256"] != reference(amendment)["sha256"]:
                raise ValueError(f"{name}: zero-decision startup recovery changed after submission")
            audits[name] = audit_run(root, protocol, record, allocations, resources, starts, recovery)
        freeze(audit_path, audit_identity | {"runs": audits})
    if sum(row["stops"]["d1m"]["decision_stop"] for row in audits.values()) != protocol["training_decisions"]:
        raise ValueError("Generated environment decisions exceed or fall short of the fixed matrix")
    if train_only:
        return {"runs": audits}
    cpu = actual_cpu_seconds(ledger)
    stages = {}
    for item in ledger:
        actual = resources[item["job"]]
        suite = item.get("suite", item["item"] if item["stage"].startswith("replay") else "")
        group = stages.setdefault(suite, {}).setdefault(item["stage"], Counter())
        group["jobs"] += 1
        group["gpu_seconds"] += actual["gpus"] * actual["elapsed_seconds"]
        group["allocated_cpu_seconds"] += actual["allocated_cpus"] * actual["elapsed_seconds"]
        if item["job"] in cpu:
            group["actual_cpu_seconds"] += cpu[item["job"]]
            group["allocations_with_cpu_measurement"] += 1
    notice = {"protocol": reference(root / "protocol.json"), "ledger": reference(ledger_path), "totals": totals,
              "training_lifetimes": reference(audit_path),
              "by_route_and_stage": stages, "runs": audits}
    freeze(root / "training-audit.json", notice)
    return notice


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("continuation_root", type=Path)
    parser.add_argument("--boundary-only", action="store_true")
    parser.add_argument("--training-only", action="store_true")
    args = parser.parse_args()
    if args.boundary_only:
        torch.set_num_threads(2)
        print(len(audit_boundary(args.continuation_root)["exact_100k_stops"]))
    elif args.training_only:
        print(len(run(args.continuation_root, train_only=True)["runs"]))
    else:
        print(json.dumps(run(args.continuation_root)["totals"]))
