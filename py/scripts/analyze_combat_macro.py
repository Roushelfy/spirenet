"""Select development checkpoints, seal the final panel, and report paired A10 scores."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def create_json(path: Path, payload: dict) -> None:
    with path.open("x") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")


def outcomes(folder: Path, panel: dict, checkpoint: str) -> tuple[np.ndarray, dict]:
    episodes = {}
    decisions, seconds = 0, 0.0
    for path in sorted(folder.glob("*/" + panel["name"] + "/result.json")):
        shard = read(path)
        if shard["partial"] or shard["policy"]["checkpoint"] != checkpoint:
            raise ValueError(f"incomplete shard or unexpected checkpoint in {path}")
        decisions += shard["decisions"]
        seconds += shard["seconds"]
        for game in shard["episodes"]:
            if game["seed"] in episodes or game["ascension"] != 10:
                raise ValueError(f"duplicate or incompatible game in {path}")
            episodes[game["seed"]] = game["result"]
    seeds = panel["seeds"]
    if set(episodes) != set(seeds):
        raise ValueError(f"{folder}: expected {len(seeds)} distinct games, found {len(episodes)}")
    wins = np.array([episodes[s] == "win" for s in seeds], dtype=np.int8)
    return wins, {"outcomes": dict(Counter(episodes.values())), "games": len(seeds),
                  "decisions": decisions, "worker_seconds": seconds, "win_rate": float(wins.mean())}


def wilson_upper(wins: int, total: int, z: float = 1.645) -> float:
    p = wins / total
    zz = z**2
    return (p + zz / (2 * total) + z * math.sqrt(p * (1 - p) / total + zz / (4 * total**2))) / (1 + zz / total)


def select(root: Path) -> None:
    protocol = read(root / "protocol.json")
    dev = read(root / "panels/development.json")
    selected = {"A0": {"checkpoint": protocol["a0"], "sha256": digest(Path(protocol["a0"]))}}
    candidates, dev_pairs = {}, {}
    for arm in ("A1", "B", "C"):
        for seed in protocol["training"]["seeds"]:
            key = f"{arm}-{seed}"
            states = {}
            for stage in ("midpoint", "final"):
                ckpt = root / "train" / key / "ckpt" / (stage + ".pt")
                recorded_hash = ckpt.with_suffix(".SHA256").read_text().split()[0]
                vals, info = outcomes(root / "development" / f"{key}-{stage}", dev, str(ckpt))
                states[stage] = (vals, {**info, "checkpoint": str(ckpt), "sha256": recorded_hash})
            stage = max(states, key=lambda name: (states[name][1]["win_rate"], name == "final"))
            dev_pairs[key], selected[key] = states[stage]
            selected[key]["stage"] = stage
            candidates[key] = {name: item[1] for name, item in states.items()}
    a0 = outcomes(root / "development/A0", dev, protocol["a0"])[1]
    upper = {str(seed): wilson_upper(int(np.count_nonzero(dev_pairs[f"C-{seed}"] != dev_pairs[f"A1-{seed}"])),
                                     len(dev["seeds"])) for seed in protocol["training"]["seeds"]}
    final = protocol["evaluation"]
    requested = math.ceil((1.96 + 0.84)**2 * max(upper.values()) / final["effect"]**2)
    n = min(final["max_seeds"], max(final["min_seeds"], requested))
    pool_path = root / "panels/sealed-pool.json"
    if digest(pool_path) != final["pool_sha256"]:
        raise ValueError("reserved seed pool changed")
    pool = read(pool_path)
    panel = {**pool, "name": "ironclad-a10-final", "seeds": pool["seeds"][:n]}
    create_json(root / "selection.json", {"selected": selected, "development_A0": a0, "development": candidates,
                 "paired_discordance_upper": upper, "power_target_seeds": requested, "final_seeds": n})
    create_json(root / "panels/final.json", panel)
    with (root / "final-index.tsv").open("x") as jobs:
        for key, item in selected.items():
            for start in range(0, n, final["shard_size"]):
                stop = min(n, start + final["shard_size"])
                jobs.write(f"{key}\t{item['checkpoint']}\t{root / 'panels/final.json'}\t{start}\t{stop}\n")


def paired_interval(d: np.ndarray, rng: np.random.Generator, resamples: int = 20000) -> list[float]:
    """Resample training seeds and, independently, the same game seeds for each selected training seed."""
    replicas, games = d.shape
    means = []
    for start in range(0, resamples, 128):
        n = min(128, resamples - start)
        training_indices = rng.integers(replicas, size=(n, replicas))
        game_indices = rng.integers(games, size=(n, games))
        per_game = d[training_indices].mean(axis=1)
        means.extend(np.take_along_axis(per_game, game_indices, axis=1).mean(axis=1))
    return np.quantile(means, [0.025, 0.975]).tolist()


def scheduler_hours(root: Path) -> dict:
    groups = {}
    for line in (root / "job-submissions.jsonl").read_text().splitlines():
        info = json.loads(line)
        groups.setdefault(info["phase"], []).append(info["job"])
    summaries = {}
    for phase, ids in groups.items():
        output = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j", ",".join(ids),
                                          "-o", "JobID,State,ElapsedRaw,AllocTRES%200"], text=True)
        jobs = []
        for row in output.splitlines():
            job, state, seconds, resources = row.split("|")
            gpus = sum(int(item.split("=")[-1]) for item in resources.split(",") if item.startswith("gres/gpu="))
            jobs.append({"job": job, "state": state, "gpu_hours": gpus * int(seconds) / 3600})
        summaries[phase] = {"gpu_hours": sum(j["gpu_hours"] for j in jobs), "jobs": jobs}
    return summaries


def report(root: Path) -> None:
    protocol = read(root / "protocol.json")
    selection = read(root / "selection.json")
    panel = read(root / "panels/final.json")
    train = protocol["training"]
    seeds = train["seeds"]
    test_seeds = set(read(root / "panels/sealed-pool.json")["seeds"])
    dev_seeds = set(read(root / "panels/development.json")["seeds"])
    if test_seeds & dev_seeds or len(panel["seeds"]) != selection["final_seeds"] or not set(panel["seeds"]) <= test_seeds:
        raise ValueError("invalid evaluation seed separation")
    rows, win, interactions = {}, {}, {}
    for key, candidate in selection["selected"].items():
        ckpt = candidate["checkpoint"]
        if digest(Path(ckpt)) != candidate["sha256"]:
            raise ValueError(f"checkpoint checksum differs for {key}")
        win[key], rows[key] = outcomes(root / "final" / key, panel, ckpt)
        if key == "A0":
            continue
        folder = root / "train" / key
        state = read(folder / "train_state.json")
        if state["decisions"] != train["checkpoint_decisions"][-1]:
            raise ValueError(f"{key}: actual interactions differ from the fixed training budget")
        training_outcome = Counter()
        with (folder / "episodes.jsonl").open() as episodes:
            for line in episodes:
                e = json.loads(line)
                if e["seed"] in test_seeds or e["seed"] in dev_seeds:
                    raise ValueError(f"{key} used an evaluation seed during training")
                training_outcome[e["result"]] += 1
        train_updates = [m for m in map(json.loads, (folder / "metrics.jsonl").read_text().splitlines())
                         if m["kind"] == "learner"]
        interactions[key] = {"decisions": state["decisions"], "samples": state["samples_seen"],
                             "updates": state["updates"], "outcomes": dict(training_outcome),
                             "illegal_chosen": sum(m["illegal_chosen"] for m in train_updates),
                             "nonfinite_skipped": sum(m["nonfinite_skipped"] for m in train_updates),
                             "early_stops": sum(m["early_stop"] for m in train_updates)}
    rng = np.random.default_rng(protocol["evaluation"]["bootstrap_rng"])
    comparisons = {}
    for arm in ("B", "C"):
        diff = np.stack([win[f"{arm}-{seed}"] - win[f"A1-{seed}"] for seed in seeds])
        rate = float(diff.mean())
        ci = paired_interval(diff, rng)
        comparisons[arm + "-A1"] = {"difference": rate, "ci95": ci,
            "per_training_seed": {str(seed): float(v) for seed, v in zip(seeds, diff.mean(axis=1))},
            "meets_success_criterion": bool(ci[0] > 0 and rate >= protocol["evaluation"]["effect"])}
    report_path = root / "results.json"
    create_json(report_path, {"primary": "C-A1", "comparisons": comparisons, "evaluation": rows,
                "training": interactions, "scheduler": scheduler_hours(root), "seeds": len(panel["seeds"])})
    print(report_path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("select", "report"))
    ap.add_argument("root", type=Path)
    a = ap.parse_args()
    (select if a.command == "select" else report)(a.root)


if __name__ == "__main__":
    main()
