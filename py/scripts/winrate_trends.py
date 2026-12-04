"""Paired development-only learning trends for an optional longer-budget decision."""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from scripts.analyze_combat_macro import paired_interval
from scripts.winrate_curves import result_episodes, validate_score
from scripts.winrate_development import score_grid
from scripts.winrate_shards import atomic_json, digest, load_panel, read


def screening_rows(phase: Path) -> tuple[dict, dict]:
    protocol = read(phase/"protocol.json")
    registration = protocol["screening_panel"]
    seeds = load_panel(registration)["seeds"]
    registered_milestones = {row["id"]:row["decisions"] for row in protocol["milestones"]}
    series = {}
    if protocol["phase"] == "P2":
        result = read(phase/"selection.json")
        for recipe in result["ranking"]:
            for run in recipe["training_runs"]:
                for row in run["checkpoints"]:
                    validate_score(row, registration, set(seeds))
                    outcomes = {episode["seed"]:episode["result"] == "win"
                                for episode in result_episodes(row, registration)}
                    key = recipe["recipe"], run["training_seed"], row["decisions"]
                    if key in series:
                        raise ValueError("duplicate P2 screening observation")
                    series[key] = np.array([outcomes[seed] for seed in seeds], dtype=np.int8)
    else:
        scores, vectors = score_grid(phase,"screening")
        for row in scores:
            recipe, seed, mark = row["recipe"], row["training_seed"], row["label"]
            if registered_milestones.get(mark) != row["decisions"]:
                raise ValueError("screened checkpoint has a different decision budget")
            key = recipe, seed, row["decisions"]
            if key in series:
                raise ValueError("duplicate controlled-screening observation")
            series[key] = vectors[recipe,seed,mark]
    expected = {(recipe["id"],seed,decisions) for recipe in protocol["recipes"]
                for seed in protocol["training_seeds"] for decisions in registered_milestones.values()}
    if series.keys() != expected or any(v.shape != (len(seeds),) for v in series.values()):
        raise ValueError(f"{phase} does not cover the registered screening grid")
    return protocol, series


def summarize(differences: np.ndarray, rng: np.random.Generator, seeds: list[int]) -> dict:
    lower, upper = paired_interval(differences, rng)
    means = differences.mean(axis=1)
    return {
        "mean_delta":float(means.mean()), "paired_diagnostic_ci95":[lower,upper],
        "per_seed_delta":{str(seed):float(mean) for seed,mean in zip(seeds,means,strict=True)},
        "seed_directions":{"improves":int((means>0).sum()), "tied":int((means==0).sum()),
                           "degrades":int((means<0).sum())},
    }


def training_checks(phase: Path, protocol: dict) -> dict:
    accounting = phase/"resource-audit/phase-accounting.json"
    audit = read(accounting)["runs"]
    expected = {f"{recipe['id']}-{seed}" for recipe in protocol["recipes"] for seed in protocol["training_seeds"]}
    target = max(row["decisions"] for row in protocol["milestones"])
    if set(audit) != expected:
        raise ValueError(f"{phase} accounting does not cover its registered runs")
    stats = {}
    for run in sorted(expected):
        if sum(segment["decisions"] for segment in audit[run]) != target:
            raise ValueError(f"{run} has an incomplete decision budget")
        path=phase/"train"/run/"metrics.jsonl"
        counts=Counter()
        with path.open() as stream:
            for line in stream:
                row=json.loads(line)
                if row["kind"]=="learner":
                    counts.update({
                        "learner_rows":1,
                        "learner_updates_with_mode_metrics":bool(row.get("optimization_modes")),
                        "illegal_actions":int(row.get("illegal_chosen",0)),
                        "nonfinite_updates":int(row.get("nonfinite_skipped",0)),
                    })
        stats[run]=dict(counts)
    return {"accounting_path":str(accounting), "accounting_sha256":digest(accounting), "runs":stats}


def trends(phase: Path, previous: Path | None, rng_seed: int) -> dict:
    protocol, series = screening_rows(phase)
    studies = [(phase,protocol)]
    if previous is not None:
        old_protocol, old_series = screening_rows(previous)
        for field in ("screening_panel","milestones"):
            if old_protocol[field] != protocol[field]:
                raise ValueError(f"replication changes {field}")
        if series.keys() & old_series.keys():
            raise ValueError("replication duplicates screening observations")
        series |= old_series
        studies.insert(0,(previous,old_protocol))

    decisions = sorted(row["decisions"] for row in protocol["milestones"])
    rng = np.random.default_rng(rng_seed)
    rows = {}
    for recipe in protocol["recipes"]:
        name,control = recipe["id"],recipe["matched_control"]
        seeds = sorted({seed for r,seed,_ in series if r==name})
        common = [seed for seed in seeds if all((control,seed,step) in series for step in decisions)]
        comparisons=[]
        for first,last in combinations(decisions,2):
            d=np.stack([series[name,seed,last]-series[name,seed,first] for seed in seeds])
            change=summarize(d,rng,seeds)
            if common:
                matched=np.stack([series[name,seed,last]-series[name,seed,first]
                                  - (series[control,seed,last]-series[control,seed,first]) for seed in common])
                change["relative_change_vs_control"]=summarize(matched,rng,common)
            comparisons.append({"from_decisions":first,"to_decisions":last,**change})
        rows[name] = {
            "training_seeds":seeds,"matched_control":control,"control_comparison_seeds":common,
            "per_seed_wins":{str(seed):{str(step):int(series[name,seed,step].sum()) for step in decisions}
                             for seed in seeds},
            "comparisons":comparisons,
        }
    return {
        "phase":protocol["phase"],"screening_panel":protocol["screening_panel"],"rng_seed":rng_seed,
        "purpose":"Assess whether the last measured training interval supports the registered longer-budget option.",
        "usage":"Development-only paired diagnostics. The shared screen precedes ranking and final confirmation.",
        "checks":{p["phase"]:training_checks(path,p) for path,p in studies},
        "protocol_sha256":{p["phase"]:digest(path/"protocol.json") for path,p in studies},
        "recipes":rows,
    }


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",type=Path)
    parser.add_argument("--previous",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    result=trends(args.phase,args.previous,rng_seed=2026120449)
    atomic_json(args.out,result)
    for name,item in result["recipes"].items():
        latest=item["comparisons"][-1]
        print(f"{name} {latest['from_decisions']}→{latest['to_decisions']}: "
              f"{100*latest['mean_delta']:+.2f} pp; seed directions {latest['seed_directions']}")


if __name__=="__main__":
    main()
