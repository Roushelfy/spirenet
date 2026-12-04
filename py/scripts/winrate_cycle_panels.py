"""Freeze the cycle's disjoint panel rosters and self-contained historical exclusions."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import secrets

import numpy as np

from scripts.winrate_fixed_pair import command, freeze, reference
from scripts.winrate_shards import digest, read
from spire.actor import canonical_seed, random_seed, seed_to_wire

ROUNDS = ("01", "02", "03")
COUNTS = {f"{number}-{stage}": count for number in ROUNDS
          for stage, count in (("screening", 256), ("ranking", 1024))} | {"nomination": 1024, "final-reserve": 16384}
SEED_IDS = {number: [55000 + 100 * index + i for i in (1, 2, 3)] for index, number in enumerate(ROUNDS)}


def inventories(project: Path, previous: Path, trainer: Path, root: Path) -> tuple[set, set, dict]:
    archived_paths = {}
    for item in read(previous / "continuation/seed-exclusions.json")["panels"]:
        archived_paths[Path(item["path"])] = item["sha256"]
    for item in read(previous / "validation/seed-exclusion.json")["sources"]:
        if item["kind"] == "panel":
            archived_paths[Path(item["path"])] = item["sha256"]
    rosters, episode_logs, collections, configs = set(), set(), set(), set()
    for directory in (project / "runs", trainer / "eval"):
        for path in directory.rglob("*"):
            if root in path.parents or not path.is_file():
                continue
            if path.name.endswith(".episodes.jsonl") or path.name.endswith("episodes.jsonl"):
                episode_logs.add(path)
            elif path.suffix == ".json" and (path.parent.name == "panels" or "panel" in path.name.lower()
                                             or path.parent.name in ("configs", "train-configs")
                                             or path.name in ("protocol.json", "config.json", "collection.json")):
                if path.stat().st_size > 10_000_000:
                    continue
                doc = read(path)
                if not isinstance(doc, dict):
                    continue
                if isinstance(doc.get("seeds"), list):
                    rosters.add(path)
                rosters.update(Path(x) for x in doc.get("exclude_seed_panels", []))
                if path.name == "collection.json" and doc.get("episodes"):
                    collections.add(path)
                if isinstance(doc.get("seed"), int) or doc.get("training_seeds"):
                    configs.add(path)
    rosters.update(archived_paths)
    known, evaluation, sources = set(), set(), []
    seed_ids = set()

    def include(seed, *, eval_seen):
        if not isinstance(seed, str):
            return False
        seed = canonical_seed(seed)
        seed_to_wire(seed)
        known.add(seed)
        if eval_seen:
            evaluation.add(seed)
        return True

    for path in sorted(rosters):
        concrete = path
        expected = archived_paths.get(path)
        if not path.is_file():
            if expected is None or path.parent.name != "panels" or path.parent.parent.name != "eval":
                raise FileNotFoundError(f"Cannot reproduce prior seed panel {path}")
            concrete = trainer / "eval/panels" / path.name
        artifact = reference(concrete)
        if expected is not None and expected != artifact["sha256"]:
            raise ValueError(f"Archived roster changed at {path}")
        seeds = read(concrete)["seeds"]
        for seed in seeds:
            include(seed, eval_seen=True)
        sources.append(artifact | {"kind": "panel", "archived_path": str(path), "rows": len(seeds)})
    for path in sorted(episode_logs):
        h, count, partial = hashlib.sha256(), 0, False
        eval_seen = "train" not in path.parts
        with path.open("rb") as stream:
            for line in stream:
                h.update(line)
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if line.endswith(b"\n"):
                        raise
                    partial = True
                    continue
                count += include(row.get("seed"), eval_seen=eval_seen)
        sources.append({"path": str(path), "sha256": h.hexdigest(), "kind": "episodes",
                        "evaluation": eval_seen, "rows": count, "partial_tail": partial})
    for path in sorted(collections):
        rows = read(path)["episodes"]
        for row in rows:
            include(row.get("seed"), eval_seen=True)
        sources.append(reference(path) | {"kind": "training_replay", "rows": len(rows)})
    for path in sorted(configs):
        doc = read(path)
        values = doc.get("training_seeds", [])
        if isinstance(values, list):
            seed_ids.update(item for item in values if isinstance(item, int))
        if isinstance(doc.get("seed"), int):
            seed_ids.add(doc["seed"])
    if seed_ids.intersection(seed for round_seeds in SEED_IDS.values() for seed in round_seeds):
        raise ValueError("Proposed round RNG assignment collides with an archived run")
    return known, evaluation, {"sources": sources, "training_id_sources": len(configs),
                               "known_training_ids": sorted(seed_ids)}


def register(project: Path, previous: Path, trainer: Path, root: Path, advisor: Path) -> dict:
    protocol = root / "protocol.json"
    if protocol.exists():
        raise ValueError("Cycle already frozen")
    (root / "panels").mkdir(parents=True, exist_ok=True)
    known, historical_evaluation, sources = inventories(project, previous, trainer, root)
    freeze(root / "historical-seeds.json", sources | {
        "prior_training_replay_development_sealed_distinct": len(known),
        "historical_training_excluded_evaluation_seeds": len(historical_evaluation),
    })
    freeze(root / "panels/historical-evaluation.json", {"seeds": sorted(historical_evaluation)})
    entropy = secrets.randbits(128)
    rng = np.random.default_rng(entropy)
    occupied = known.copy()
    records = {}
    for name, count in COUNTS.items():
        seeds = []
        while len(seeds) < count:
            seed = random_seed(rng)
            if seed in occupied:
                continue
            seeds.append(seed)
            occupied.add(seed)
        path = root / "panels" / f"{name}.json"
        freeze(path, {"name": name, "lineups": ["IRONCLAD"], "ascensions": [10], "seeds": seeds})
        records[name] = reference(path) | {"count": len(seeds), "state": "closed"}
    config = {
        "mode": "c_continuous_cycle_v1", "registered_utc": datetime.now(timezone.utc).isoformat(),
        "advisor_plan": reference(advisor) | {"commit": "d20ac777c806dfe8bb51a5cfe007c115fbbe78cf"},
        "registry_commit": command("git", "-C", str(trainer), "rev-parse", "HEAD"),
        "references": reference(root / "references.json"), "evaluators": reference(root / "source/evaluators.json"),
        "diagnostics": reference(root / "diagnostics/protocol.json"),
        "midpoint": reference(root / "midpoint/frozen-policies.json"),
        "historical": reference(root / "historical-seeds.json"),
        "always_excluded": reference(root / "panels/historical-evaluation.json"), "panels": records,
        "panel_generator": {"entropy_hex": f"{entropy:032x}", "numpy": np.__version__, "algorithm": "PCG64",
                            "method": "Ordered canonical game seed draws excluding all recovered historical and cycle seeds."},
        "round_training_seeds": SEED_IDS,
        "budget": {"gpu_seconds": 360000, "cpu_seconds": 2880000, "rtx_mid_requested_gpus": 32,
                   "new_decisions": 27000000, "fixed_replay_gpu_seconds": 3600, "rollout_probe_decisions": 0,
                   "d0_games": 128, "d1_games": 7168, "rounds": 3, "decisions_per_round": 9000000,
                   "games_per_round": 18688, "nomination_games": 6144, "confirmation_games": 32768,
                   "all_games": 102272, "final_tests": 1},
    }
    freeze(protocol, config)
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "previous", "trainer", "root", "advisor"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    document = register(args.project, args.previous, args.trainer, args.root, args.advisor)
    print(digest(args.root / "protocol.json"), {key: value["count"] for key, value in document["panels"].items()})
