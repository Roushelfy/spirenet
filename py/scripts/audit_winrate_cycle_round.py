"""Audit round milestone tensors, optimizer exposure, and allocated training time."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
from statistics import mean

import torch

from scripts.verify_continuation_replay import optimizer_parameter_ids
from scripts.verify_specialist_resume import require_equal
from scripts.verify_winrate_cycle_round import frozen_equal
from scripts.winrate_cycle_round import freeze_stop
from scripts.winrate_cycle_slurm import accounting, ledger
from scripts.winrate_fixed_pair import command, freeze, reference
from scripts.winrate_fixed_pair_slurm import TERMINAL
from scripts.winrate_shards import digest, read
from spire.continuation import EXPERTS, object_sha256, ownership, tensor_manifest
from spire.learner import Learner
from spire.tokenize import Tokenizer
from spire.train import build_net, load_config, load_vocab


def allocations(rows: list[dict]) -> dict:
    result = {}
    for row in command("sacct", "-X", "-n", "-P", "-j", ",".join(item["job"] for item in rows),
                       "-o", "JobID,State,Start,End,ElapsedRaw,AllocCPUS").splitlines():
        key, state, start, end, elapsed, cpus = row.split("|")[:6]
        if state.split()[0] not in TERMINAL:
            raise ValueError(f"Training job {key} still running")
        result[key] = {"state": state, "elapsed_seconds": int(elapsed), "allocated_cpus": int(cpus),
                       "start": None if start in {"Unknown", "None", ""} else datetime.fromisoformat(start).timestamp(),
                       "end": None if end in {"Unknown", "None", ""} else datetime.fromisoformat(end).timestamp()}
    return result


def model_contract(folder: Path, plan: dict) -> tuple[dict, dict, dict]:
    checkpoint = Path(plan["parent"]["path"])
    parent = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = load_config(plan["parent"]["config"]["path"])
    env = read(folder / "environment.json")
    ratings = Path(plan["trainer"]["path"]) / "py/configs/removal-ratings.json"
    if digest(ratings) != env["removal_rules"]["sha256"]:
        raise ValueError("The training checkout's removal ratings differ from the frozen runtime")
    cfg = replace(cfg, vocab=env["vocab"]["path"], catalog=env["catalog"]["path"],
                  tokenizer=replace(cfg.tokenizer, removal_ratings=str(ratings)))
    vocab, catalog = load_vocab(cfg)
    tokenizer = Tokenizer(vocab, cfg.tokenizer)
    learner = Learner(build_net(cfg, tokenizer, catalog), tokenizer, cfg.ppo, device="cpu", fast=False, graphs=False)
    ids = optimizer_parameter_ids(learner, parent["optimizer"])
    manifest = tensor_manifest(learner.model)
    branch = read(Path(plan["tasks"][0]["branch"]["path"]))
    if object_sha256(manifest) != branch["parameter_manifest_sha256"]:
        raise ValueError("The reconstructed model differs from the registered parameter manifest")
    return parent, ids, manifest


def check_initial_boundary(root: Path, number: str) -> dict:
    folder = root / "rounds" / number
    plan = read(folder / "protocol.json")
    parent, ids, manifest = model_contract(folder, plan)
    prefix = [row["name"] for row in manifest["parameters"] if row["stage"] == "prefix"]
    validated = {}
    for task in plan["tasks"]:
        stop = freeze_stop(folder, task["id"], "d100k", create=False)
        if any(stage != "suffix_only" for stage in stop["continuation"]["experts_this_start"].values()):
            raise ValueError("The initial round must start with both prefixes frozen")
        saved = torch.load(stop["checkpoint"]["path"], map_location="cpu", weights_only=True)
        validated[task["id"]] = {"checkpoint": stop["checkpoint"], "exact": frozen_equal(parent, saved, ids, prefix)}
    answer = {"protocol": reference(folder / "protocol.json"), "runs": validated}
    freeze(folder / "initial-boundary-audit.json", answer)
    return answer


def audit(root: Path, number: str) -> dict:
    folder = root / "rounds" / number
    plan = read(folder / "protocol.json")
    rows = [row for row in ledger(root) if row["stage"] == f"r{number}-training"]
    usage, statuses = accounting(rows)
    if not rows or not all(state in TERMINAL for state in statuses.values()):
        raise ValueError("Training must finish before the round audit")
    resources = allocations(rows)
    parent, ids, manifest = model_contract(folder, plan)
    exclusions = read(Path(plan["tasks"][0]["config"]["path"]))["exclude_seed_panels"]
    forbidden = {seed for path in exclusions for seed in read(Path(path))["seeds"]}
    audited = {}
    for i, task in enumerate(plan["tasks"]):
        run = folder / "train" / task["id"]
        if read(Path(task["config"]["path"]))["exclude_seed_panels"] != exclusions:
            raise ValueError("The balanced matrix uses different training seed exclusions")
        episode_log = run / "episodes.jsonl"
        seeds = {json.loads(line)["seed"] for line in episode_log.read_text().splitlines()}
        if seeds & forbidden:
            raise ValueError(f"{task['id']} used a registered excluded evaluation seed")
        events = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        updates = [event for event in events if event["kind"] == "learner"]
        stops = [event for event in events if event.get("what") == "stop" and event["reason"] == "max_env_decisions"]
        job_ids = [f"{item['job']}_{i}" for item in rows if i in item["indices"]]
        jobs = {key: resources[key] for key in job_ids}
        cumulative = Counter()
        previous = parent
        before = task["initial_updates"]
        recorded = {}
        for label, stop in zip(plan["stops"], stops, strict=True):
            receipt = freeze_stop(folder, task["id"], label, create=False)
            done = receipt["counters"]["updates"]
            phase = [event for event in updates if before < event["updates"] <= done]
            if not phase or [row["updates"] for row in phase] != list(range(before + 1, done + 1)):
                raise ValueError(f"{task['id']} lacks contiguous learner updates at {label}")
            scopes = receipt["continuation"]["experts_this_start"]

            def is_frozen(name: str) -> bool:
                expert, scope = ownership(name)
                return scopes[expert] == "frozen" or (scopes[expert] == "suffix_only" and scope == "prefix")

            saved = torch.load(receipt["checkpoint"]["path"], map_location="cpu", weights_only=True)
            frozen = frozen_equal(previous, saved, ids, [row["name"] for row in manifest["parameters"]
                                                         if is_frozen(row["name"])])
            frozen["persistent_buffers"] = sum(require_equal(previous[key][row["name"]], saved[key][row["name"]],
                                                             f"{task['id']} {label} {key}.{row['name']}")
                                               for row in manifest["buffers"] if row["persistent"]
                                               and is_frozen(row["name"]) for key in ("model", "ema"))
            clocks = {name: saved["counters"]["expert_ema_steps"][name] - previous["counters"]["expert_ema_steps"][name]
                      for name in EXPERTS}
            per_expert = {}
            for name, stage in scopes.items():
                if (stage == "frozen" and clocks[name] != 0) or (stage != "frozen" and clocks[name] <= 0):
                    raise ValueError(f"{task['id']} {label} has unexpected {name} EMA clock advancement")
                mode_data = [row["optimization_modes"]["modes"][name] for row in phase]
                area_stats = {}
                for scope in ("prefix", "suffix"):
                    distance = [row["optimization_modes"]["parameter_stage"][f"{name}_{scope}"]
                                ["parameter_displacement_l2"] for row in phase]
                    area_stats[scope] = sum(distance)
                    active = stage == "all" or (stage == "suffix_only" and scope == "suffix")
                    if bool(area_stats[scope]) != active:
                        raise ValueError(f"{task['id']} {label} has unexpected {name} {scope} displacement")
                for key in ("unique_applied", "applied_exposures"):
                    for objective in ("policy", "value"):
                        cumulative[f"{name}_{key}_{objective}"] += sum(item[key][objective] for item in mode_data)
                kl_rows = sum(item["approximate_kl"]["count"] for item in mode_data)
                weighted_kl = sum(item["approximate_kl"]["count"] * (item["approximate_kl"]["mean"] or 0)
                                  for item in mode_data)
                per_expert[name] = {"clock_steps": clocks[name], "displacement_l2_sum": area_stats,
                                    "value_loss_sum": sum(item["applied_weighted_loss_sums"]["value"]
                                                          for item in mode_data),
                                    "mean_approximate_kl": weighted_kl / kl_rows if kl_rows else None,
                                    "mean_explained_variance": mean(row["experts"][name]["explained_variance"]
                                                                    for row in phase)}
            checkpoint_event = next(row for row in events if row["kind"] == "checkpoint"
                                    and row["reason"] == "final" and row["updates"] == done
                                    and row["t"] <= stop["t"])
            ring = checkpoint_event["ring_modes"]
            for key in ("stale_dropped", "capacity_dropped"):
                cumulative[key] += sum(ring[key].values())
            cumulative["confidence_filtered"] += sum(row.get("conf_dropped", 0) for row in phase)
            cumulative["learner_input_rows"] += sum(row["samples"] for row in phase)
            gpu_seconds = sum(
                item["elapsed_seconds"] if label == "d1m"
                else min(item["elapsed_seconds"], max(0, stop["t"] - item["start"]))
                for item in jobs.values() if item["start"] is not None and item["allocated_cpus"]
            )
            recorded[label] = {"checkpoint": receipt["checkpoint"], "decisions": plan["stops"][label],
                               "lineage_decisions": receipt["continuation"]["lineage_decisions"],
                               "stage": scopes, "run_start": receipt["continuation"]["run_start"],
                               "frozen_exact_tensors": frozen, "allocated_gpu_hours": gpu_seconds / 3600,
                               "cumulative_exposure": dict(cumulative), "per_expert": per_expert}
            previous, before = saved, done
        audited[task["id"]] = {"metrics": reference(run / "metrics.jsonl"), "stops": recorded, "jobs": jobs,
                               "episode_log": reference(episode_log), "distinct_logged_seeds": len(seeds),
                               "process_lifetimes": [event for event in events
                                                     if event.get("what") in ("start", "stop")]}
    if sum(item["stops"]["d1m"]["decisions"] for item in audited.values()) != plan["decision_budget"]:
        raise ValueError("Training decisions disagree with the balanced round allocation")
    result = {"protocol": reference(folder / "protocol.json"), "usage": usage, "runs": audited,
              "excluded_evaluation_seeds": len(forbidden)}
    freeze(folder / "training-audit.json", result)
    return result


def curves(root: Path, number: str) -> Path:
    folder = root / "rounds" / number
    train = read(folder / "training-audit.json")["runs"]
    scores = read(folder / "screening/scored.json")["results"]
    rows = []
    for name, run in train.items():
        for milestone, stop in run["stops"].items():
            score = scores.get(f"{name}-{milestone}")
            exposure = stop["cumulative_exposure"]
            rows.append({"policy": name, "milestone": milestone, "local_decisions": stop["decisions"],
                         "lineage_decisions": stop["lineage_decisions"], "allocated_gpu_hours": stop["allocated_gpu_hours"],
                         "unique_applied_value_rows": sum(exposure[f"{mode}_unique_applied_value"] for mode in EXPERTS),
                         "unique_applied_policy_rows": sum(exposure[f"{mode}_unique_applied_policy"] for mode in EXPERTS),
                         "applied_value_exposures": sum(exposure[f"{mode}_applied_exposures_value"] for mode in EXPERTS),
                         "applied_policy_exposures": sum(exposure[f"{mode}_applied_exposures_policy"] for mode in EXPERTS),
                         "screen_wins": score["wins"] if score else None, "screen_games": score["games"] if score else None})
    path = folder / "screen-curves.csv"
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("round")
    parser.add_argument("--curves", action="store_true")
    parser.add_argument("--initial-boundary", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.curves:
        print(curves(args.root, args.round))
    elif args.initial_boundary:
        print(len(check_initial_boundary(args.root, args.round)["runs"]))
    else:
        print(audit(args.root, args.round)["usage"])
