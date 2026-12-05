"""Find the first traced observation-to-action divergence in the bounded D0 sample."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

from scripts.winrate_fixed_pair import freeze, reference
from scripts.winrate_shards import digest, load_panel, read


def first_difference(left: list[dict], right: list[dict]) -> dict | None:
    for pos, (first, second) in enumerate(zip(left, right), 1):
        if "terminal" in first or "terminal" in second:
            if first == second:
                return None
            return {"decision": pos, "kind": "termination", "a": first, "b": second}
        axis = next((axis for axis in ("observation", "encoded", "legal", "action")
                     if first[axis] != second[axis]), None)
        if axis is not None:
            return {"kind": axis, "decision": pos, "a": first, "b": second,
                    "batch_shape_changed": first["batch"] != second["batch"],
                    "logits_changed": first["logits"] != second["logits"]}
    if len(left) != len(right):
        return {"decision": min(len(left), len(right)) + 1, "kind": "length"}
    return None


def analyze(root: Path) -> dict:
    path = root / "diagnostics/protocol.json"
    plan = read(path)
    seeds = load_panel(plan["panel"])["seeds"]
    roles = {}
    attempts = []
    for index, task in enumerate(plan["tasks"]):
        folder = root / "diagnostics/tasks" / str(index)
        receipt_path = folder / "receipt.json"
        receipt = read(receipt_path)
        if receipt["task"] != task or digest(Path(receipt["result"])) != receipt["result_sha256"]:
            raise ValueError("A diagnostic result changed")
        result = read(Path(receipt["result"]))
        if (result["partial"] or set(receipt["trace_sha256"]) != set(seeds)
                or result["policy"]["protocol_sha256"] != digest(path)
                or result["policy"]["checkpoint_sha256"] != plan["models"][task["role"]]["sha256"]
                or {row["seed"] for row in result["episodes"]} != set(seeds) or len(result["episodes"]) != len(seeds)):
            raise ValueError(f"Incomplete or changed diagnostic pairing in {folder}")
        trajectories = {}
        for seed in seeds:
            trace = folder / f"{seed}.jsonl"
            if digest(trace) != receipt["trace_sha256"][seed]:
                raise ValueError(f"Action trace changed at {trace}")
            with trace.open() as stream:
                trajectories[seed] = [json.loads(line) for line in stream]
            if not trajectories[seed]:
                raise ValueError(f"Empty diagnostic trace at {trace}")
        roles.setdefault(task["role"], []).append((task, trajectories, {row["seed"]: row for row in result["episodes"]}))
        attempts.append(reference(receipt_path))
    historical = read(Path(plan["historical"]["path"]))
    pairs = []
    tallies = {}
    for role, group in roles.items():
        counts = Counter()
        for (left, left_trace, left_episodes), (right, right_trace, right_episodes) in combinations(group, 2):
            same = left["contract"] == right["contract"]
            for seed in seeds:
                first = first_difference(left_trace[seed], right_trace[seed])
                end1 = left_episodes[seed]["result"]
                end2 = right_episodes[seed]["result"]
                kind = "none" if first is None else first["kind"]
                comparison = "same_evaluator" if same else "cross_evaluator"
                counts[f"{comparison}_{kind}"] += 1
                if end1 != end2:
                    counts[f"{comparison}_outcome_changed"] += 1
                if kind == "action" and first["batch_shape_changed"] and first["logits_changed"]:
                    counts[f"{comparison}_same_input_action_flip_with_batch_change"] += 1
                    if end1 != end2:
                        counts[f"{comparison}_same_input_action_flip_and_outcome_change"] += 1
                pairs.append({"role": role, "seed": seed, "first_divergence": first, "first_result": end1,
                              "second_result": end2, "first_contract": left, "second_contract": right,
                              "archived_results": {name: row["result"]
                                                   for name, row in historical["rows"][role][seed].items()}})
        tallies[role] = counts
    evidence = {
        "protocol": reference(path), "task_receipts": attempts,
        "games": sum(len(task[2]) for group in roles.values() for task in group),
        "counts": tallies, "seed_pair_comparisons": pairs,
    }
    freeze(root / "diagnostics/trace-comparison.json", evidence)
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.root)["counts"]))
