"""Recover the fixed-policy repeatability data and register opened-seed diagnostics."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from scripts.winrate_fixed_pair import command, freeze, reference
from scripts.winrate_shards import digest, load_panel, read, verify_completed

ROLES = ("C", "A1")
CONTRACTS = ("old", "U")
FIXED_SEEDS = 16
REPETITIONS = 2
RNG_SEED = 55000


def tensor_digest(state: Mapping) -> str:
    out = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        h = json.dumps([name, str(value.dtype), list(value.shape)], separators=(",", ":")).encode()
        out.update(len(h).to_bytes(8, "little"))
        out.update(h)
        out.update(value.reshape(-1).view(torch.uint8).numpy())
    return out.hexdigest()


def extract(root: Path, stage: str, identity: str) -> tuple[dict, dict, dict]:
    path = root / f"{stage}-jobs.json"
    jobs = read(path)
    plan = read(root / "protocol.json")
    if (jobs["stage"] != stage or jobs["protocol_sha256"] != digest(root / "protocol.json")
            or jobs["panel"] != (plan.get("panels") or {}).get(stage, plan.get(f"{stage}_panel"))):
        raise ValueError(f"{path} lost its original protocol")
    if stage == "ranking" and "screening_grid_sha256" in jobs:
        if jobs["screening_grid_sha256"] != digest(root / "screening-jobs.json"):
            raise ValueError(f"{path} has a changed shortlist")
    seeds = jobs["panel"]
    panel = load_panel(seeds)
    source = reference(root / "inputs.SHA256SUMS")
    rows, receipts, policy = {}, [], None
    for task in jobs["tasks"]:
        checkpoint = task["checkpoint"]
        if checkpoint["sha256"] != identity:
            continue
        if policy is not None and policy != checkpoint:
            raise ValueError("Same checkpoint selected with differing identities")
        result = verify_completed(task, panel, seeds["sha256"], source["sha256"])
        policy = checkpoint
        for item in result["episodes"]:
            if item["seed"] in rows:
                raise ValueError("Overlapping archived outcomes")
            rows[item["seed"]] = item
        path = Path(task["output"]) / "completed.json"
        receipts.append(reference(path) | {"attempts": result["attempts"]})
    if list(rows) != panel["seeds"] or len(rows) != 1024:
        raise ValueError("Expected complete original ordered ranking roster")
    return seeds, rows, {"jobs": reference(root / f"{stage}-jobs.json"), "source": source,
                         "checkpoint": policy, "shards": receipts, "evaluation": jobs["evaluation"]}


def restore(root: Path, old: Path, previous: Path, evaluators: dict, advisor_plan: Path, implementation: str) -> dict:
    u = previous / "continuation"
    u_refs = read(u / "references.json")["parents"]
    v = read(previous / "validation/protocol.json")
    models = {"C": u_refs["C"], "A1": u_refs["A1"]}
    old_locations = {"C": (old / "c3", "ranking"), "A1": (old / "c2", "reference_ranking")}
    evidence, all_rows, panel = {}, {}, None
    for role, model in models.items():
        prev_panel, prior, previous_receipt = extract(*old_locations[role], model["sha256"])
        new_panel, recent, recent_receipt = extract(u, "ranking", model["sha256"])
        if new_panel != prev_panel or panel not in (None, new_panel):
            raise ValueError("Historical panel order, count or identity differs")
        panel = new_panel
        ckpt = Path(model["path"])
        if digest(ckpt) != model["sha256"]:
            raise ValueError("Parent checkpoint hash differs")
        saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        if saved["counters"]["version"] != model["version"] or saved["extra"]["actor_reset_flags"] != 15131:
            raise ValueError("Archived model version or flags differ")
        acting = tensor_digest(saved["ema"])
        if role == "C":
            export = read(previous / "inference-integration/export-correspondence.json")
            export_path = Path(export["path"])
            if (export["source_sha256"] != model["sha256"] or digest(export_path) != export["sha256"]
                    or tensor_digest(torch.load(export_path, map_location="cpu", weights_only=True)["ema"]) != acting):
                raise ValueError("Archived C export does not match the checkpoint EMA")
        del saved
        evidence[role] = {"old": previous_receipt, "U": recent_receipt, "ema_tensor_sha256": acting}
        all_rows[role] = {
            seed: {"old": prior[seed], "U": recent[seed]} for seed in prior
        }
    assert panel is not None
    historical = load_panel(panel)
    rng = np.random.default_rng(RNG_SEED)
    selected, strata = set(), {}
    for role in ROLES:
        candidates = [seed for seed in historical["seeds"]
                      if (all_rows[role][seed]["old"]["result"] == "win") !=
                         (all_rows[role][seed]["U"]["result"] == "win") and seed not in selected]
        seeds = rng.choice(candidates, size=4, replace=False).tolist()
        selected.update(seeds)
        strata[role + "_changed"] = seeds
    stable = [seed for seed in historical["seeds"] if seed not in selected and all(
        all_rows[role][seed]["old"]["result"] == all_rows[role][seed]["U"]["result"] for role in ROLES)]
    selected.update(rng.choice(stable, size=8, replace=False).tolist())
    strata["both_stable"] = [seed for seed in historical["seeds"] if seed in selected
                             and seed not in strata["C_changed"] and seed not in strata["A1_changed"]]
    diagnostic = root / "diagnostics/d0-opened-panel.json"
    freeze(diagnostic, {"name": "d0-opened", "lineups": ["IRONCLAD"], "ascensions": [10],
                        "seeds": [seed for seed in historical["seeds"] if seed in selected]})
    freeze(root / "diagnostics/historical-pairs.json", {"panel": panel, "policies": evidence, "rows": all_rows})
    references = {
        "anchor": models["C"] | {"ema_tensor_sha256": evidence["C"]["ema_tensor_sha256"]},
        "a1": models["A1"] | {"ema_tensor_sha256": evidence["A1"]["ema_tensor_sha256"]},
        "incumbent": v["roles"]["A0"],
    }
    freeze(root / "references.json", references)
    midpoint = []
    for arm in ("C-CONT", "C-UNFREEZE10"):
        for seed in (54001, 54002, 54003):
            run = u / "train" / f"{arm}-{seed}"
            receipt = run / "ckpt/d500k-continuation.json"
            data = read(receipt)
            milestone = read(Path(data["milestone"]["path"]))
            if (digest(Path(data["checkpoint"]["path"])) != data["checkpoint"]["sha256"]
                    or digest(Path(data["milestone"]["path"])) != data["milestone"]["sha256"]
                    or digest(Path(data["train_state"]["path"])) != data["train_state"]["sha256"]
                    or milestone["decisions"] != 500000
                    or data["continuation"]["lineage_decisions"] != 1500000
                    or data["continuation"]["seed"] != seed or data["continuation"]["arm"] != arm):
                raise ValueError(f"Invalid exact 500k source for {arm} {seed}")
            midpoint.append({"recipe": arm, "training_seed": seed, "label": "d500k",
                             "checkpoint": data["checkpoint"]["path"], "sha256": data["checkpoint"]["sha256"],
                             "version": milestone["version"], "lineage_decisions": 1500000,
                             "training_receipt": reference(receipt),
                             "parent_config": reference(u / "configs" / f"{arm}-{seed}.json")})
    freeze(root / "midpoint/frozen-policies.json", {"panel": panel, "policies": midpoint})
    models = {role: {"path": model["path"], "sha256": model["sha256"], "version": model["version"],
                     "ema_tensor_sha256": evidence[role]["ema_tensor_sha256"]} for role, model in models.items()}
    summary = {}
    max_episode = 0.
    for role in ROLES:
        pairs = all_rows[role].values()
        summary[role] = Counter(
            f"{pair['old']['result']}→{pair['U']['result']}" for pair in pairs
        )
        max_episode = max(max_episode, max(row["seconds"] for pair in pairs for row in pair.values()))
    tasks = [{"role": role, "contract": name, "repetition": repeat}
             for role in ROLES for name in CONTRACTS for repeat in range(REPETITIONS)]
    result = {
        "mode": "c_cycle_d0_v1", "registered_utc": datetime.now(timezone.utc).isoformat(),
        "advisor_plan": reference(advisor_plan) | {"commit": "d20ac777c806dfe8bb51a5cfe007c115fbbe78cf"},
        "implementation_commit": implementation, "historical": reference(root / "diagnostics/historical-pairs.json"),
        "models": models, "evaluators": evaluators, "tasks": tasks, "strata": strata, "rng_seed": RNG_SEED,
        "panel": reference(diagnostic) | {"count": FIXED_SEEDS}, "paired_summary": summary,
        "compute": {"max_complete_games": 128, "cpus": 8, "gpu_per_task": 1, "wall_minutes": 7,
                    "round_budget_seconds": 375, "gpu_seconds": 3360, "cpu_seconds": 26880,
                    "archived_max_episode_seconds": max_episode, "contingency": 0.25, "max_attempts": 1},
        "contract": {"weights": "ema", "precision": "bf16", "inference": "greedy_eager", "reset_flags": 15131,
                     "diagnostic_hosts": FIXED_SEEDS, "scored_hosts": 64, "decision_cap": 30000},
    }
    freeze(root / "diagnostics/protocol.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "old", "previous", "evaluators", "advisor_plan"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    trainer = Path(__file__).resolve().parents[2]
    torch.set_num_threads(2)
    evidence = restore(args.root, args.old, args.previous, read(args.evaluators), args.advisor_plan,
                       command("git", "-C", str(trainer), "rev-parse", "HEAD"))
    print(json.dumps(evidence["paired_summary"]))


if __name__ == "__main__":
    main()
