"""Audit diagnostic pairings and select a fixed, stratified set of failures to trace."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.analyze_combat_macro import paired_interval


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def ordered_games(path: Path, seeds: list[str]) -> dict:
    report = load(path)
    rows = report["episodes"]
    assert not report["partial"] and len(rows) == len(seeds), path
    games = {row["seed"]: row for row in rows}
    assert set(games) == set(seeds), path
    assert all(row["lineup"] == "IRONCLAD" and row["ascension"] == 10 for row in rows), path
    return games


def trace_selection(refs: dict, seed_ids: list[int]) -> list[dict]:
    caps = {"A1_win_C_loss": 24, "C_win_A1_loss": 8, "common_loss": 8}
    strata = {key: defaultdict(list) for key in caps}
    for seed in seed_ids:
        for game, a in refs[f"A1-{seed}"].items():
            c = refs[f"C-{seed}"][game]
            if a["result"] not in {"win","loss"} or c["result"] not in {"win","loss"}:
                continue
            pair = (a["result"],c["result"])
            labels = {("win","loss"):"A1_win_C_loss", ("loss","win"):"C_win_A1_loss", ("loss","loss"):"common_loss"}
            label = labels.get(pair)
            if label is not None:
                failed = a if a["result"] == "loss" else c
                bucket = (seed, failed["act"],str(failed["room"]))
                strata[label][bucket].append({"training_seed":seed,"game_seed":game,"stratum":label,
                                              "A1":a,"C":c})
    selected = []
    for label, groups in strata.items():
        for cases in groups.values():
            cases.sort(key=lambda row:hashlib.sha256(
                f"phase2-trace-v1:{row['training_seed']}:{row['game_seed']}".encode()).hexdigest())
        added = 0
        while added < caps[label] and groups:
            for bucket in sorted(groups):
                if added == caps[label]:
                    break
                cases = groups[bucket]
                selected.append(cases.pop(0))
                added += 1
                if not cases:
                    del groups[bucket]
    return selected


def load_cohort(root: Path) -> tuple[list[str], str, dict, dict]:
    p = load(root/"p1-protocol.json")
    registration = root/"p1-reference-registration.json"
    panel_path = Path(p["panel"])
    assert sha(registration) == p["reference_registration_sha256"] and sha(panel_path) == p["panel_sha256"]
    panel = load(panel_path)
    seeds = panel["seeds"]
    r = load(registration)

    refs = {}
    for member,item in r["matching_reference_shards"].items():
        path = Path(item["path"])
        assert sha(path) == item["sha256"], member
        refs[member] = ordered_games(path,seeds)
    mixed = {}
    for job in p["jobs"]:
        path = root/"diagnostics/composition"/job["name"]/panel["name"]/"result.json"
        policy = load(path)["policy"]
        assert policy["panel_sha256"] == p["panel_sha256"] and policy["weights"] == "ema"
        assert policy["inference"] == "greedy_eager" and policy["reset_flags"] == 15131
        for mode, arm_key in (("combat","combat_arm"),("macro","macro_arm")):
            component = policy["components"][mode]
            assert component["sha256"] == job[f"{mode}_sha256"]
            assert component["checkpoint"] == job[mode]
            assert component["architecture"] == ("single_model" if job[arm_key] == "A1" else "independent_experts")
        mixed[job["seed"],job["combat_arm"],job["macro_arm"]] = ordered_games(path,seeds)
    return seeds, p["panel_sha256"], refs, mixed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--extension", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    seeds, panel_sha, refs, mixed = load_cohort(args.study)
    panel_digests = [panel_sha]
    if args.extension is not None:
        extension, extension_sha, extra_refs, extra_mixed = load_cohort(args.extension)
        if set(seeds) & set(extension) or refs.keys() != extra_refs.keys() or mixed.keys() != extra_mixed.keys():
            raise ValueError("expected disjoint games with identical frozen pair identities")
        base_contract = load(args.study/"p1-protocol.json")
        extra_contract = load(args.extension/"p1-protocol.json")
        if base_contract["jobs"] != extra_contract["jobs"]:
            raise ValueError("extension changed a mixed checkpoint")
        base_refs = load(args.study/"p1-reference-registration.json")["matching_reference_shards"]
        extension_refs = load(args.extension/"p1-reference-registration.json")["matching_reference_shards"]
        if any(base_refs[k]["checkpoint_sha256"] != extension_refs[k]["checkpoint_sha256"] for k in base_refs):
            raise ValueError("extension changed an archived checkpoint")
        seeds += extension
        panel_digests.append(extension_sha)
        refs = {k: refs[k] | extra_refs[k] for k in refs}
        mixed = {k: mixed[k] | extra_mixed[k] for k in mixed}
    seed_ids = sorted({key[0] for key in mixed})
    labels = ("A1/A1","C/A1","A1/C","C/C")
    rates, wins = {}, {}
    for seed in seed_ids:
        games = (refs[f"A1-{seed}"],mixed[seed,"C","A1"],mixed[seed,"A1","C"],refs[f"C-{seed}"])
        wins[seed] = {name:np.array([run[s]["result"] == "win" for s in seeds],np.int8)
                      for name,run in zip(labels,games,strict=True)}
        rates[seed] = {name:float(a.mean()) for name,a in wins[seed].items()}
    rng = np.random.default_rng(20261204)
    comparisons = {}
    for a,b in (("C/A1","A1/A1"),("A1/C","A1/A1"),("C/C","A1/A1"),("C/A1","A1/C"),
                ("C/A1","C/C"),("A1/C","C/C")):
        diff = np.stack([wins[s][a]-wins[s][b] for s in seed_ids])
        comparisons[f"{a} vs {b}"] = {"mean":float(diff.mean()),"diagnostic_ci95":paired_interval(diff,rng),
                                      "per_seed":{s:float(row.mean()) for s,row in zip(seed_ids,diff,strict=True)}}
    output = args.out
    output.mkdir(parents=True,exist_ok=True)
    (output/"composition.json").write_text(json.dumps(
        {"rates":rates,"comparisons":comparisons,"panel_sha256":panel_sha,"panel_slice_digests":panel_digests,
         "games_per_checkpoint":len(seeds),"new_mixed_games":len(mixed)*len(seeds)},indent=2)+"\n")
    print(json.dumps(comparisons,indent=2))
    if args.extension is None:
        picked = trace_selection(refs,seed_ids)
        with (output/"failure-trace-assignments.jsonl").open("w") as stream:
            for item in picked:
                stream.write(json.dumps(item,separators=(",",":"))+"\n")
        print(f"Selected {len(picked)} paired cases for tracing on opened diagnostic seeds.")


if __name__ == "__main__":
    main()
