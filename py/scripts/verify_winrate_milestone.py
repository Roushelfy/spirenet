"""Freeze and verify a full decision-budget milestone for equal-opportunity development scoring."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import os

import torch


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def verify(run: Path, label: str, target: int, *, freeze: bool, initial_updates: int | None = None) -> dict:
    if initial_updates is not None and initial_updates < 0:
        raise ValueError("initial_updates must be nonnegative")
    folder = run/"ckpt"
    manifest = folder/f"{label}.json"
    checkpoint = folder/f"{label}.pt"
    if manifest.exists():
        recorded = read_json(manifest)
        if recorded["decisions"] != target or recorded["sha256"] != digest(checkpoint):
            raise ValueError(f"{checkpoint} differs from its milestone manifest")
        if recorded.get("initial_updates", 0) != (initial_updates or 0):
            raise ValueError(f"{checkpoint} differs from its registered initial update count")
        return recorded
    if not freeze:
        raise FileNotFoundError(manifest)

    state = read_json(run/"train_state.json")
    if state["decisions"] != target or state["updates"] <= 0:
        raise ValueError(f"{run} did not reach the exact {target} decision milestone")
    with (run/"metrics.jsonl").open() as stream:
        events = [json.loads(line) for line in stream if line.strip()]
    if not events or (events[-1].get("what"), events[-1].get("reason")) != ("stop", "max_env_decisions"):
        raise ValueError(f"{run} did not exit at its exact decision limit")
    if not any(row["kind"] == "checkpoint" and row["reason"] == "final" and row["version"] == state["version"]
               for row in events):
        raise ValueError(f"{run} lacks the corresponding final checkpoint event")
    latest = folder/"latest.pt"
    saved = torch.load(latest, map_location="cpu", weights_only=True)
    counters = saved["counters"]
    if any(counters[key] != state[key] for key in ("version","updates","samples_seen")):
        raise ValueError(f"{latest} counters differ from state at the decision limit")
    if not all(torch.isfinite(tensor).all().item() for name in ("model","ema")
               for tensor in saved[name].values() if tensor.is_floating_point()):
        raise ValueError(f"{latest} contains non-finite weights")
    learner = [row for row in events if row["kind"] == "learner"]
    if initial_updates is not None:
        expected = range(initial_updates + 1, counters["updates"] + 1)
        if not expected or [row["updates"] for row in learner] != list(expected):
            raise ValueError(f"{run} has incomplete updates since the registered initial checkpoint")
    for row in learner:
        if row.get("nonfinite_skipped", 0) or row.get("illegal_chosen", 0):
            raise ValueError(f"{run} has a non-finite optimizer step or an illegal action at update {row['updates']}")
        for key in ("approx_kl", "grad_norm", "loss_pi", "loss_v"):
            val = row.get(key)
            if val is not None and not math.isfinite(val):
                raise ValueError(f"{run} has a non-finite {key} at update {row['updates']}")
        mode = row.get("optimization_modes", {})
        for area in mode.get("partitions", {}).values():
            if not math.isfinite(area["parameter_displacement_l2"]):
                raise ValueError(f"{run} has a non-finite optimizer displacement")
    file_hash = digest(latest)
    if checkpoint.exists():
        if digest(checkpoint) != file_hash:
            raise ValueError(f"{checkpoint} exists with different contents")
    else:
        os.link(latest, checkpoint)
    record = {
        "checkpoint":str(checkpoint),"sha256":file_hash,"decisions":target,"weights":"ema",
        "version":counters["version"],"updates":counters["updates"],"samples_seen":counters["samples_seen"],
        "learner_update_rows":len(learner),"training_events":len(events),
        "mode_diagnostic_updates":sum(bool(row.get("optimization_modes")) for row in learner),
    }
    if initial_updates is not None:
        record["initial_updates"] = initial_updates
    staging = manifest.with_suffix(".json.tmp")
    staging.write_text(json.dumps(record, indent=2)+"\n")
    staging.replace(manifest)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("label")
    parser.add_argument("target", type=int)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--initial-updates", type=int, help="registered learner update count of the starting checkpoint")
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(verify(args.run, args.label, args.target, freeze=args.freeze, initial_updates=args.initial_updates)))


if __name__ == "__main__":
    main()
