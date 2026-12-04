"""Stage the shared screening and ranking panels for P3 and P4."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.analyze_combat_macro import paired_interval
from scripts.winrate_shards import atomic_json, digest, load_panel, read, verify_completed


def checkpoint_order(row: dict) -> tuple:
    return (-row["wins"], row["inference_cost_class"], -row["decisions"], row["sha256"])


def baseline_checkpoint(protocol: dict) -> dict:
    baseline = protocol["a0"]
    return {
        "checkpoint": baseline["path"], "sha256": baseline["sha256"], "version": baseline["version"],
        "decisions": 0, "recipe": "A0", "training_seed": None, "label": "released", "inference_cost_class": 1,
    }


def verified_milestone(root: Path, recipe: dict, seed: int, milestone: dict) -> dict:
    run = root/"train"/f"{recipe['id']}-{seed}"
    label = milestone["id"]
    checkpoint_path = run/"ckpt"/f"{label}.pt"
    record = read(checkpoint_path.with_suffix(".json"))
    initial_updates = milestone.get("initial_updates", 0)
    observed_updates = record["updates"] - initial_updates
    if (record["decisions"] != milestone["decisions"] or record["checkpoint"] != str(checkpoint_path)
            or initial_updates < 0 or record.get("initial_updates", 0) != initial_updates
            or observed_updates < 1 or record["mode_diagnostic_updates"] != observed_updates
            or ("initial_updates" in milestone and record["learner_update_rows"] != observed_updates)
            or record["sha256"] != digest(checkpoint_path)):
        raise ValueError(f"{checkpoint_path} has incomplete or inconsistent receipts")
    return {k:record[k] for k in ("checkpoint","sha256","version","decisions","updates","samples_seen")} | {
        "recipe": recipe["id"], "training_seed": seed, "label": label,
        "inference_cost_class": recipe["inference_cost_class"],
    }


def checkpoint_key(checkpoint: dict) -> tuple:
    return checkpoint["recipe"], checkpoint["training_seed"], checkpoint["label"]


def prepare_grid(root: Path, stage: str) -> dict:
    protocol = read(root/"protocol.json")
    panel_ref = protocol[f"{stage}_panel"]
    panel = load_panel(panel_ref)
    settings = protocol["evaluation"]
    if stage == "screening":
        candidates = [
            verified_milestone(root, recipe, seed, milestone)
            for recipe in protocol["recipes"] for seed in protocol["training_seeds"] for milestone in protocol["milestones"]
        ]
        screen_digest = None
    elif stage == "ranking":
        curves, _ = score_grid(root, "screening")
        groups = defaultdict(list)
        for row in curves:
            groups[row["recipe"],row["training_seed"]].append(row)
        candidates = [
            row["frozen_checkpoint"] for rows in groups.values()
            for row in sorted(rows, key=checkpoint_order)[:protocol["screening_top_k"]]
        ]
        if protocol["include_a0_ranking"]:
            candidates.append(baseline_checkpoint(protocol))
        screen_digest = digest(root/"screening-jobs.json")
    else:
        raise ValueError(f"invalid development stage: {stage}")
    tasks = []
    step = settings["shard_size"]
    for checkpoint in candidates:
        recipe, train_seed, label = checkpoint_key(checkpoint)
        run = f"{recipe}-{train_seed}" if train_seed is not None else recipe
        minutes = protocol.get("compute", {}).get("eval_wall_minutes", {}).get(recipe)
        for lo in range(0,len(panel["seeds"]),step):
            hi = min(lo+step, len(panel["seeds"]))
            key = f"{run}-{label}-{lo:05d}"
            task = {"id":key, "checkpoint":checkpoint, "start":lo, "stop":hi,
                    "output":str(root/stage/run/label/f"{lo:05d}")}
            if minutes is not None:
                task["round_budget_s"] = 60*minutes - 40
            tasks.append(task)
    job_path = root/f"{stage}-jobs.json"
    grid = {
        "stage":stage, "panel":panel_ref, "protocol_sha256":digest(root/"protocol.json"),
        "screening_grid_sha256":screen_digest, "evaluation":settings, "tasks":tasks,
    }
    if job_path.exists():
        if read(job_path) != grid:
            raise ValueError(f"{job_path} was already frozen with different inputs")
    else:
        atomic_json(job_path, grid)
    return grid


def score_grid(root: Path, stage: str) -> tuple[list[dict], dict]:
    grid_path = root/f"{stage}-jobs.json"
    grid = read(grid_path)
    protocol = read(root/"protocol.json")
    if (grid["stage"] != stage or grid["panel"] != protocol[f"{stage}_panel"]
            or grid["protocol_sha256"] != digest(root/"protocol.json")):
        raise ValueError(f"{grid_path} changed its phase or development panel")
    if stage == "ranking" and grid["screening_grid_sha256"] != digest(root/"screening-jobs.json"):
        raise ValueError("ranking shortlist refers to a different screening matrix")
    source_sha = digest(root/"inputs.SHA256SUMS")
    panel_ref = grid["panel"]
    panel = load_panel(panel_ref)
    records = defaultdict(dict)
    results = defaultdict(list)
    models = {}
    metrics = defaultdict(Counter)
    for item in grid["tasks"]:
        checkpoint = item["checkpoint"]
        key = checkpoint_key(checkpoint)
        if key in models and models[key] != checkpoint:
            raise ValueError(f"{key} evaluated different checkpoint identities across shards")
        models[key] = checkpoint
        result = verify_completed(item, panel, panel_ref["sha256"], source_sha)
        rows = {row["seed"]:row for row in result["episodes"]}
        if rows.keys() & records[key].keys():
            raise ValueError(f"overlapping shards for {key}")
        records[key].update(rows)
        results[key].append({"path":str(Path(item["output"])/"completed.json"),
                             "sha256":digest(Path(item["output"])/"completed.json")})
        for attempt in result["attempts"]:
            metrics[key]["observed_eval_decisions"] += attempt["observed_decisions"]
            metrics[key]["incomplete_decision_events"] += not attempt["decision_count_complete"]
    curves, vectors = [], {}
    expected = set(panel["seeds"])
    for key,rows in records.items():
        if rows.keys() != expected:
            raise ValueError(f"{key} does not cover the complete {stage} panel")
        checkpoint = models[key]
        wins = np.array([rows[seed]["result"] == "win" for seed in panel["seeds"]], dtype=np.int8)
        vectors[key] = wins
        curves.append({
            **checkpoint, "frozen_checkpoint":checkpoint, "wins":int(wins.sum()), "games":len(wins),
            "win_rate":float(wins.mean()), "outcomes":dict(Counter(row["result"] for row in rows.values())),
            "result_receipts":results[key], **metrics[key],
        })
    return curves, vectors


def choose_per_run(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        if row["training_seed"] is not None:
            groups[row["recipe"],row["training_seed"]].append(row)
    return {key:min(options,key=checkpoint_order) for key,options in groups.items()}


def verify_training_opportunities(root: Path, screens: list[dict], ranks: list[dict], protocol: dict) -> None:
    groups = defaultdict(list)
    for row in screens:
        groups[row["recipe"],row["training_seed"]].append(row)
    expected = {(recipe["id"],seed) for recipe in protocol["recipes"] for seed in protocol["training_seeds"]}
    if groups.keys() != expected:
        raise ValueError(f"{root} omitted a registered training run")
    milestones = {slot["id"] for slot in protocol["milestones"]}
    shortlisted = set()
    for key,rows in groups.items():
        if len(rows) != len(milestones) or {r["label"] for r in rows} != milestones:
            raise ValueError(f"{key} received different screening opportunities")
        shortlisted.update(checkpoint_key(row) for row in sorted(rows,key=checkpoint_order)[:protocol["screening_top_k"]])
    if protocol["include_a0_ranking"]:
        shortlisted.add(checkpoint_key(baseline_checkpoint(protocol)))
    if len(ranks) != len(shortlisted) or {checkpoint_key(row) for row in ranks} != shortlisted:
        raise ValueError(f"{root} ranking does not exactly match the frozen shortlist")


def score_phase(root: Path, previous: Path | None) -> dict:
    protocol = read(root/"protocol.json")
    screens, _ = score_grid(root,"screening")
    ranks, wins = score_grid(root,"ranking")
    verify_training_opportunities(root, screens, ranks, protocol)
    if previous is not None:
        reference_protocol = read(previous/"protocol.json")
        for key in ("screening_panel","ranking_panel","milestones","screening_top_k","a0"):
            if reference_protocol[key] != protocol[key]:
                raise ValueError(f"replication changes {key}")
        old_screens,_ = score_grid(previous,"screening")
        old_ranks,old_wins = score_grid(previous,"ranking")
        verify_training_opportunities(previous,old_screens,old_ranks,reference_protocol)
        if old_wins.keys() & wins.keys():
            raise ValueError("replication overlaps a training seed or the already-scored released baseline")
        screens += old_screens
        ranks += old_ranks
        wins |= old_wins
        seeds = reference_protocol["training_seeds"] + protocol["training_seeds"]
    else:
        seeds = protocol["training_seeds"]

    selected = choose_per_run(ranks)
    eligible = {row["id"]:row for row in protocol["recipes"]}
    baseline = next(row for row in ranks if row["recipe"] == "A0")
    fixed_by_recipe = {}
    ranking_by_recipe = defaultdict(list)
    for key,row in selected.items():
        ranking_by_recipe[key[0]].append(row)
    for name,rows in ranking_by_recipe.items():
        fixed_by_recipe[name] = min(rows,key=checkpoint_order)
    rng = np.random.default_rng(protocol["paired_diagnostic_rng"])

    def compare(name, reference, compare_seeds):
        if not compare_seeds:
            return None
        vectors = []
        for seed in compare_seeds:
            challenger = wins[checkpoint_key(selected[name,seed])]
            control = wins[checkpoint_key(baseline if reference == "A0" else selected[reference,seed])]
            vectors.append(challenger-control)
        values = np.stack(vectors)
        return {"mean":float(values.mean()),"diagnostic_ci95":paired_interval(values,rng),
                "per_training_seed":dict(zip(compare_seeds,values.mean(1).tolist(),strict=True))}

    ranking = []
    for name,recipe in eligible.items():
        rows = [selected[name,seed] for seed in seeds]
        rates = [row["win_rate"] for row in rows]
        control = recipe["matched_control"]
        common = [seed for seed in seeds if (control,seed) in selected]
        ranking.append({
            "recipe":name, "mean_win_rate":float(np.mean(rates)), "worst_seed_win_rate":min(rates),
            "inference_cost_class":recipe["inference_cost_class"], "matched_control":control,
            "matched_comparison":compare(name,control,common), "vs_a0":compare(name,"A0",seeds),
            "selected_checkpoints":rows,"fixed_checkpoint":fixed_by_recipe[name],
        })
    ranking.sort(key=lambda row:(-row["mean_win_rate"],-row["worst_seed_win_rate"],row["inference_cost_class"],row["recipe"]))
    challenger = ranking[0]["fixed_checkpoint"]
    names = protocol["eligible_reference_pools"][challenger["recipe"]]
    registered = [fixed_by_recipe[name] for name in names if name in fixed_by_recipe] + [baseline]
    distinct = [row for row in registered if row["sha256"] != challenger["sha256"]]
    trainable = [row for row in distinct if row["recipe"] != "A0"]
    result = {
        "phase":protocol["phase"], "training_seeds":seeds, "ranking":ranking,
        "screening_curves":screens, "ranking_curves":ranks,
        "prespecified_references":names, "challenger":challenger,
        "released_baseline":baseline, "strongest_distinct_reference":min(distinct,key=checkpoint_order),
        "trainable_reference":min(trainable,key=checkpoint_order) if trainable else None,
        "distinct_eligible_reference_checkpoints":[row["frozen_checkpoint"] for row in distinct],
        "supporting_three_seed_recipes":{k:v for k,v in ranking_by_recipe.items() if k not in eligible},
    }
    atomic_json(root/"selection.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("register-screening","register-ranking","rank-recipes"))
    parser.add_argument("phase",type=Path)
    parser.add_argument("--previous",type=Path)
    args = parser.parse_args()
    if args.task == "rank-recipes":
        result = score_phase(args.phase,args.previous)
        print(result["challenger"]["recipe"], result["challenger"]["wins"],
              result["strongest_distinct_reference"]["recipe"], result["strongest_distinct_reference"]["wins"])
    else:
        stage = args.task.removeprefix("register-")
        result = prepare_grid(args.phase,stage)
        print(f"{stage}: {len(result['tasks'])} registered jobs")


if __name__ == "__main__":
    main()
