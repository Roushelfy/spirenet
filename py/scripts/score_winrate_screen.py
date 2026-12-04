"""Rank a frozen development screen with every assigned training seed and milestone."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.analyze_combat_macro import paired_interval


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def read_score(directory: Path, panel: dict, panel_digest: str, checkpoint: dict) -> tuple[np.ndarray, dict]:
    result = read(directory/panel["name"]/"result.json")
    episodes = result["episodes"]
    ordered = {episode["seed"]: episode for episode in episodes}
    if result["partial"] or len(ordered) != len(episodes) or set(ordered) != set(panel["seeds"]):
        raise ValueError(f"{directory} does not contain exactly the registered games")
    policy = result["policy"]
    need = {
        "checkpoint":checkpoint["checkpoint"], "checkpoint_sha256":checkpoint["sha256"],
        "panel_sha256":panel_digest, "weights":"ema", "reset_flags":15131,
        "inference":"greedy_eager", "version":checkpoint["version"],
    }
    if any(policy.get(key) != value for key, value in need.items()):
        raise ValueError(f"{directory} was evaluated under a different policy or panel")
    if any((row["lineup"],row["ascension"]) != ("IRONCLAD",10) for row in episodes):
        raise ValueError(f"{directory} is not a policy-only Ironclad A10 evaluation")
    outcomes = np.array([ordered[seed]["result"] == "win" for seed in panel["seeds"]], dtype=np.int8)
    return outcomes, {
        "checkpoint":checkpoint["checkpoint"], "sha256":checkpoint["sha256"],
        "outcomes":dict(Counter(row["result"] for row in episodes)),
        "wins":int(outcomes.sum()), "games":len(outcomes), "win_rate":float(outcomes.mean()),
        "game_decisions":result["decisions"], "round_wall_seconds":result["seconds"],
        "result":str(directory/panel["name"]/"result.json"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", type=Path)
    args = parser.parse_args()
    root = args.phase
    protocol = read(root/"protocol.json")
    registration = protocol["screening_panel"]
    path = Path(registration["path"])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != registration["sha256"]:
        raise ValueError("screening panel SHA changed")
    panel = read(path)
    if len(panel["seeds"]) != registration["count"] or len(set(panel["seeds"])) != registration["count"]:
        raise ValueError("unexpected screening panel size")
    baseline = protocol["a0"]
    baseline = {**baseline, "checkpoint":baseline["path"]}
    base_wins, a0 = read_score(root/"screening/A0", panel, digest, baseline)
    rng = np.random.default_rng(protocol["paired_diagnostic_rng"])
    groups = defaultdict(list)
    win_vectors = {}
    selected = {}
    for recipe in protocol["recipes"]:
        tag = recipe["id"]
        for seed in protocol["training_seeds"]:
            name = f"{tag}-{seed}"
            candidates = []
            for milestone in protocol["milestones"]:
                label, decisions = milestone["id"], milestone["decisions"]
                checkpoint = read(root/"train"/name/"ckpt"/f"{label}.json")
                if checkpoint["decisions"] != decisions or checkpoint["mode_diagnostic_updates"] != checkpoint["updates"]:
                    raise ValueError(f"{name}:{label} has incomplete decision or learner telemetry")
                win, data = read_score(root/"screening"/name/label, panel, digest, checkpoint)
                candidates.append({**data,"decisions":decisions,"label":label,
                                   "inference_cost_class":recipe["inference_cost_class"]})
                win_vectors[tag,seed,label] = win
            candidates.sort(key=lambda row:(-row["wins"],row["inference_cost_class"],-row["decisions"],row["sha256"]))
            selected[tag,seed] = candidates[0]
            groups[tag].append({"training_seed":seed,"selected":candidates[0],"checkpoints":candidates})

    def compare(differences: np.ndarray) -> dict:
        return {"mean":float(differences.mean()), "diagnostic_ci95":paired_interval(differences,rng),
                "per_training_seed":dict(zip(protocol["training_seeds"], differences.mean(1).tolist(), strict=True))}

    ranking = []
    for recipe in protocol["recipes"]:
        tag = recipe["id"]
        rows = groups[tag]
        rates = [row["selected"]["win_rate"] for row in rows]
        learned = np.stack([win_vectors[tag,seed,selected[tag,seed]["label"]] for seed in protocol["training_seeds"]])
        control = recipe["matched_control"]
        comparison = None
        if control is not None:
            control_wins = np.stack([win_vectors[control,seed,selected[control,seed]["label"]]
                                     for seed in protocol["training_seeds"]])
            comparison = compare(learned-control_wins)
        ranking.append({"recipe":tag,"mean_win_rate":float(np.mean(rates)),"worst_seed_win_rate":min(rates),
                        "inference_cost_class":recipe["inference_cost_class"],"vs_a0":compare(learned-base_wins),
                        "matched_control":control,"vs_control":comparison,"training_runs":rows})
    ranking.sort(key=lambda row:(-row["mean_win_rate"],-row["worst_seed_win_rate"],
                                row["inference_cost_class"],row["recipe"]))
    (root/"selection.json").write_text(json.dumps(
        {"a0":a0,"selection_panel":registration,"ranking":ranking,"use":"unsealed development screening only",
         "selected_weights":"ema"},indent=2)+"\n")
    for row in ranking:
        print(f"{row['recipe']} {row['mean_win_rate']:.3%}, worst seed {row['worst_seed_win_rate']:.3%}")


if __name__ == "__main__":
    main()
