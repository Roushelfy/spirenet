"""Freeze and analyze a single fresh-panel Ironclad A10 confirmation."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np
from spire.actor import canonical_seed
from spire.evalpanel import make_panel

from scripts.winrate_confirmation import paired_confirmation, plan_power, wilson_bound
from scripts.winrate_development import checkpoint_key, score_grid
from scripts.winrate_shards import atomic_json, digest, load_panel, read, run_shard, source_files, verify_completed

POWER_RNG = 2026120417
BOOTSTRAP_RNG = 2026120431
RETRY_ROUND_BUDGET_S = 1800


def paired_development(p3: Path, p4: Path, selected: list[dict]) -> tuple[dict, np.ndarray, list[dict]]:
    p3_plan, p4_plan = read(p3/"protocol.json"), read(p4/"protocol.json")
    panel = p3_plan["ranking_panel"]
    if panel != p4_plan["ranking_panel"]:
        raise ValueError("P3 and P4 development outcomes do not share the registered ranking panel")
    p3_rows,p3_vectors = score_grid(p3,"ranking")
    p4_rows,p4_vectors = score_grid(p4,"ranking")
    if p3_vectors.keys() & p4_vectors.keys():
        raise ValueError("duplicate selected-checkpoint development opportunities")
    rows = {checkpoint_key(row):row for row in p3_rows+p4_rows}
    outcomes = p3_vectors | p4_vectors
    keys = [checkpoint_key(model) for model in selected]
    if any(rows[k]["frozen_checkpoint"] != model for k,model in zip(keys,selected,strict=True)):
        raise ValueError("frozen confirmation policy differs from its observed ranking policy")
    return panel, np.column_stack([outcomes[k] for k in keys]), [rows[k] for k in keys]


def check_exclusion(study: Path, seeds: list[str], phases: list[Path]) -> dict:
    reserve = {canonical_seed(seed) for seed in seeds}
    if len(reserve) != len(seeds) or reserve != set(seeds):
        raise ValueError("confirmation pool must contain distinct canonical seeds")
    p2 = read(study/"p2/protocol.json")
    registry = read(study/"panel-registration.json")["panels"]
    pool = Path(registry["confirmation-reserve"]["path"])
    archive = Path(read(study/"diagnostics/reproduction.json")["archive"])
    checks = []
    for path in sorted(Path(name) for name in p2["training"]["exclusion_paths"]):
        if path == pool:
            continue
        used = {canonical_seed(seed) for seed in read(path)["seeds"]}
        if reserve & used:
            raise ValueError(f"confirmation seed overlaps the public or diagnostic panel {path}")
        checks.append({"path":str(path),"sha256":digest(path),"intersections":0})
    train_checks = []
    for phase in [archive, *phases]:
        logs = sorted((phase/"train").glob("*/episodes.jsonl"))
        if phase != archive:
            assigned = read(phase/"protocol.json")["configs"]
            if {path.parent.name for path in logs} != set(assigned):
                raise ValueError(f"{phase} lacks a registered training episode log")
        for path in logs:
            checked = 0
            with path.open("rb") as stream:
                sha = hashlib.sha256()
                for raw in stream:
                    sha.update(raw)
                    seed = json.loads(raw).get("seed")
                    checked += bool(seed)
                    if seed and canonical_seed(seed) in reserve:
                        raise ValueError(f"confirmation seed appears in training/replay log {path}")
            train_checks.append({"path":str(path),"sha256":sha.hexdigest(),"episodes_with_seed":checked,
                                 "intersections":0})
    for phase in phases:
        for path in read(phase/"protocol.json")["configs"].values():
            cfg = Path(path["path"])
            if digest(cfg) != path["sha256"] or str(pool) not in read(cfg)["exclude_seed_panels"]:
                raise ValueError(f"{cfg} did not exclude the frozen confirmation pool")
    return {"pool_sha256":digest(pool),"panels":checks,"training_logs":train_checks}


def confirmation_seeds(reserve: dict, sample_n: int, excluded: dict) -> list[str]:
    """Retain the original prefix and append fresh seeds outside all audited sources."""
    seeds = reserve["seeds"]
    if sample_n <= len(seeds):
        return seeds[:sample_n]
    blocked = set(seeds)
    for panel in excluded["panels"]:
        path = Path(panel["path"])
        if digest(path) != panel["sha256"]:
            raise ValueError(f"{path} changed during confirmation seed generation")
        blocked.update(canonical_seed(seed) for seed in read(path)["seeds"])
    for training_log in excluded["training_logs"]:
        path = Path(training_log["path"])
        sha = hashlib.sha256()
        with path.open("rb") as stream:
            for raw in stream:
                sha.update(raw)
                seed = json.loads(raw).get("seed")
                if seed:
                    blocked.add(canonical_seed(seed))
        if sha.hexdigest() != training_log["sha256"]:
            raise ValueError(f"{path} changed during confirmation seed generation")
    additional = make_panel("confirmation-reserve-extension", sample_n-len(seeds),
                            reserve["lineups"], reserve["ascensions"], exclude=blocked)
    return seeds + list(additional.seeds)


def retry_compute(phases: list[Path], scheduled_shards: int) -> dict:
    observed, recovered = 0, 0
    for phase in phases:
        for stage in ("screening","ranking"):
            for task in read(phase/f"{stage}-jobs.json")["tasks"]:
                receipt = read(Path(task["output"])/"completed.json")
                if not receipt["attempts"] or len(receipt["episodes"]) != task["stop"]-task["start"]:
                    raise ValueError("the retry reserve requires complete development shard receipts")
                observed += 1
                recovered += len(receipt["attempts"]) > 1
    upper = wilson_bound(recovered, observed, 1.64485362695)
    reserve_tasks = math.ceil(scheduled_shards * upper)
    minutes = math.ceil((RETRY_ROUND_BUDGET_S + 40)/60)
    return {
        "retry_wall_minutes":minutes,
        "reserved_retry_gpu_hours":reserve_tasks*minutes/60,
        "retry_budget_evidence":{"development_shards":observed,"development_shards_retried":recovered,
                                 "one_sided_wilson95_retry_fraction_upper":upper,"reserved_retry_shards":reserve_tasks},
    }


def replication_handoff(study: Path, selection: dict) -> dict:
    p4 = study/"p4"
    seeds = [42001,42002,42003,42004,42005]
    if selection["training_seeds"] != seeds:
        raise ValueError("five distinct training seeds are required for frozen selection")
    trends_path = p4/"milestone-trends.json"
    trends = read(trends_path)
    evidence = {}
    protocols = {}
    for phase in ("p3","p4"):
        root = study/phase
        protocol_path = root/"protocol.json"
        protocol = read(protocol_path)
        protocols[phase] = protocol
        account_path = root/"resource-audit/phase-accounting.json"
        account = read(account_path)["runs"]
        expected_runs = {f"{recipe['id']}-{seed}" for recipe in protocol["recipes"]
                         for seed in protocol["training_seeds"]}
        check = trends["checks"][phase.upper()]
        if (trends["protocol_sha256"][phase.upper()] != digest(protocol_path)
                or check["accounting_sha256"] != digest(account_path)
                or set(check["runs"]) != expected_runs or set(account) != expected_runs):
            raise ValueError(f"{phase} exposure diagnostics do not match its registered runs")
        for run, stats in check["runs"].items():
            segments = account[run]
            updates = sum(segment["learner_updates"] for segment in segments)
            if (sum(segment["decisions"] for segment in segments) != 2_000_000 or updates < 1
                    or stats["learner_rows"] != updates or stats["learner_updates_with_mode_metrics"] != updates
                    or stats["illegal_actions"] or stats["nonfinite_updates"]):
                raise ValueError(f"{run} has incomplete or unstable exact-budget accounting")
        evidence[str(account_path)] = check["accounting_sha256"]

    recipes = {row["id"]:row for row in protocols["p4"]["recipes"]}
    ranking = selection["ranking"]
    if len(ranking) != len(recipes) or {row["recipe"] for row in ranking} != recipes.keys():
        raise ValueError("replication selection does not cover the registered finalists")
    for row in ranking:
        if sorted(entry["training_seed"] for entry in row["selected_checkpoints"]) != seeds:
            raise ValueError(f"{row['recipe']} does not have five distinct ranked checkpoints")
    name = selection["challenger"]["recipe"]
    if selection["challenger"] != ranking[0]["fixed_checkpoint"] or name != ranking[0]["recipe"]:
        raise ValueError("the frozen challenger is not the leading replicated recipe")
    control = recipes[name]["matched_control"]
    diagnostic = trends["recipes"][name]
    paired_seeds = diagnostic["control_comparison_seeds"]
    expected_controls = sorted(seed for protocol in protocols.values() for seed in protocol["training_seeds"]
                               if any(recipe["id"]==control for recipe in protocol["recipes"]))
    if (diagnostic["training_seeds"] != seeds or diagnostic["matched_control"] != control
            or paired_seeds != expected_controls):
        raise ValueError("late-budget diagnostics use different training seed or control assignments")
    if paired_seeds == seeds:
        raise ValueError("review the registered 5M continuation option before freezing confirmation")
    late, = [row for row in diagnostic["comparisons"]
              if (row["from_decisions"],row["to_decisions"]) == (1_000_000,2_000_000)]
    for path in (trends_path,p4/"REPORT.md",p4/"figures/learning-curves-evidence.json",
                 p4/"resource-audit/allocated-slurm-final.psv"):
        evidence[str(path)] = digest(path)
    return {
        "replicated_recipes":list(recipes),"training_seeds":seeds,"challenger":name,
        "matched_training_control":control,"matched_control_comparison_seeds":paired_seeds,
        "late_screening_change":late,
        "longer_budget_disposition":"Retain the 2M selection budget. The registered matched control has "
                                   "development evidence on fewer than five training seeds.",
        "evidence_sha256":evidence,
    }


def build_plan(study: Path) -> tuple[dict,dict,dict]:
    p3,p4=study/"p3",study/"p4"
    selection_path=p4/"selection.json"
    selection=read(selection_path)
    handoff=replication_handoff(study,selection)
    registry=read(study/"panel-registration.json")["panels"]
    reserve=load_panel(registry["confirmation-reserve"])
    excluded=check_exclusion(study,reserve["seeds"],[study/"p2",p3,p4])
    model_for={role:selection[field]["frozen_checkpoint"] for role,field in (
        ("challenger","challenger"),("R-star","strongest_distinct_reference"),("A0","released_baseline"))}
    if model_for["challenger"]["sha256"] in {model_for["A0"]["sha256"],model_for["R-star"]["sha256"]}:
        raise ValueError("the challenger must be distinct from the released and trained references")
    labels=["challenger","A0"] if model_for["R-star"]["sha256"]==model_for["A0"]["sha256"] else [
        "challenger","R-star","A0"]
    models=[model_for[role] for role in labels]
    rank_panel, observations, records=paired_development(p3,p4,models)
    power=plan_power(observations,rng_seed=POWER_RNG,pool_size=None)
    sample_n=power["fixed_n"]
    seeds=confirmation_seeds(reserve,sample_n,excluded)
    if sample_n > len(reserve["seeds"]):
        excluded=check_exclusion(study,seeds,[study/"p2",p3,p4])
    extension_size=max(0,sample_n-len(reserve["seeds"]))
    wall=read(p4/"protocol.json")["compute"]["eval_wall_minutes"]
    measured={}
    minutes={}
    for role,row in zip(labels,records,strict=True):
        durations=[]
        for receipt in row["result_receipts"]:
            path=Path(receipt["path"])
            if digest(path)!=receipt["sha256"]:
                raise ValueError("development receipt changed during the compute estimate")
            durations.extend(attempt["process"]["wall_seconds"] for attempt in read(path)["attempts"]
                             if attempt["process"] is not None and attempt["process"]["exit_code"]==0)
        if not durations:
            raise ValueError(f"{role} has no completed development shard wall times")
        measured[role]=durations
        minutes[role]=max(wall[row["recipe"]],math.ceil((1.10*max(durations)+50)/60))
    first=sample_n//256*sum(minutes.values())/60
    retry=retry_compute([p3,p4],sample_n//256*len(labels))
    plan={
        "phase":"P5","training_seeds":selection["training_seeds"],"game_version":"v0.114.0",
        "lineup":"IRONCLAD","ascension":10,"reset_flags":15131,
        "selected_checkpoint_selection_sha256":digest(selection_path),
        "replication_handoff":handoff,
        "ranking_panel":rank_panel,"ranking_evidence":{role:row["result_receipts"] for role,row in zip(labels,records,strict=True)},
        "panel_reserve":registry["confirmation-reserve"],"fixed_n":sample_n,"panel_slice":[0,sample_n],
        "reserve_extension":{"additional_seeds":extension_size,
                             "method":"OS CSPRNG with rejection against the reserve and audited sources"},
        "models":model_for,"evaluation_order":labels,
        "statistical_rule":{"bootstrap_replicates":100000,"bootstrap_seed":BOOTSTRAP_RNG,
                            "percentile_method":"inverted_cdf","lower_confidence_each":0.975,
                            "nominal_one_sided_family_error":0.05,"threshold":0.0,
                            "adopt_only_if_every_unique_paired_lower_bound_exceeds_threshold":True},
        "power":power,
        "evaluation":{"weights":"ema","inference":"greedy_eager","hosts":64,"reset_flags":15131,"max_attempts":2,
                      "max_episode_decisions":30000,"seed_rng":"no action sampling","shard_size":256,
                      "round_budget_s":max(minutes.values())*60-40,"retry_round_budget_s":RETRY_ROUND_BUDGET_S,
                      "retry_policy":"Keep all finalized outcomes including invalids and caps. Retry only missing games. "
                                     "The second attempt has a longer wall limit and the same game decision cap."},
        "compute":{"eval_wall_minutes":minutes,"initial_scheduled_gpu_hour_ceiling":first,
                   **retry,"allocated_hardware":"RTX PRO 6000 Blackwell Server Edition",
                   "ranking_shard_wall_seconds":measured,
                   "threshold_rationale":"The larger of the P2-based cap and the slowest observed selected-policy ranking shard plus 10 percent and 50 seconds."},
    }
    return plan, {**reserve,"name":"sealed-confirmation","seeds":seeds}, excluded


def register(study: Path) -> None:
    root = study/"p5"
    if root.exists():
        raise FileExistsError(root)
    plan, panel, excluded = build_plan(study)
    checkpoints = {Path(row["checkpoint"]): row["sha256"] for row in plan["models"].values()}
    if any(digest(path) != sha for path, sha in checkpoints.items()):
        raise ValueError("a selected checkpoint changed since ranking")
    for folder in ("logs","source","panels"):
        (root/folder).mkdir(parents=True,exist_ok=False)
    panel_path=root/"panels/confirmation.json"
    atomic_json(panel_path,panel)
    plan["panel"]={"path":str(panel_path),"sha256":digest(panel_path),"count":len(panel["seeds"])}
    plan["registered_utc"]=datetime.now(timezone.utc).isoformat()
    atomic_json(root/"protocol.json",plan)
    atomic_json(root/"panel-exclusions.json",excluded)
    repo=Path.cwd()
    p4=study/"p4"
    files=[Path(line.split("  ",1)[1]) for line in (p4/"inputs.SHA256SUMS").read_text().splitlines()]
    # Each worker verifies its own checkpoint. Check the complete selected set at launch and
    # final scoring so parallel workers do not all reread every large checkpoint.
    files=[path for path in files if path not in checkpoints]
    for name, sha in plan["replication_handoff"]["evidence_sha256"].items():
        path=Path(name)
        if digest(path)!=sha:
            raise ValueError(f"{path} changed since the replication handoff")
        files.append(path)
    files.extend([p4/"selection.json",panel_path,root/"protocol.json",root/"panel-exclusions.json"])
    checkpoint_manifest=root/"checkpoint-inputs.SHA256SUMS"
    checkpoint_manifest.write_text("".join(f"{sha}  {path}\n" for path,sha in sorted(checkpoints.items())))
    files.append(checkpoint_manifest)
    files.extend([study/"slurm/confirmation-shards.sbatch",study/"slurm/final-decision.sbatch",
                  study/"slurm/recovery-verification.sbatch",study/"source/repair-evaluation-stage.py",
                  study/"source/launch-confirmation.py",study/"source/report-confirmation.py"])
    for stage_file in ("eval_combat_macro.py","winrate_shards.py","winrate_confirmation.py","winrate_final.py","winrate_recovery.py"):
        source=repo/"scripts"/stage_file
        path=root/"source"/stage_file
        shutil.copyfile(source,path)
        files.extend([source,path])
    with (root/"inputs.SHA256SUMS").open("x") as stream:
        for path in sorted(set(files)):
            print(f"{digest(path)}  {path}",file=stream)
    tasks=[]
    for role in plan["evaluation_order"]:
        minutes=plan["compute"]["eval_wall_minutes"][role]
        for start in range(0,plan["fixed_n"],256):
            end=min(start+256,plan["fixed_n"])
            tasks.append({"id":f"{role}-{start:05d}","checkpoint":plan["models"][role],"role":role,
                          "start":start,"stop":end,"round_budget_s":60*minutes-40,
                          "output":str(root/"final"/role/f"{start:05d}")})
    jobs={"stage":"final","panel":plan["panel"],"protocol_sha256":digest(root/"protocol.json"),
          "evaluation":plan["evaluation"],"tasks":tasks}
    atomic_json(root/"final-jobs.json",jobs)
    (root/"final-jobs.SHA256SUMS").write_text(f"{digest(root/'final-jobs.json')}  {root/'final-jobs.json'}\n")
    print(f"Registered {plan['fixed_n']} paired seeds and {len(tasks)} independent tasks.")


def final_metrics(root: Path) -> dict:
    plan, jobs = read(root/"protocol.json"), read(root/"final-jobs.json")
    source_files(root/"inputs.SHA256SUMS")
    source_files(root/"checkpoint-inputs.SHA256SUMS")
    source_files(root/"final-jobs.SHA256SUMS")
    if (jobs["protocol_sha256"] != digest(root/"protocol.json") or jobs["panel"] != plan["panel"]
            or jobs["evaluation"] != plan["evaluation"]):
        raise ValueError("confirmation jobs differ from the preregistration")
    panel = load_panel(plan["panel"])
    if len(panel["seeds"]) != plan["fixed_n"]:
        raise ValueError("confirmation panel differs from the preregistered sample size")
    source_manifest_sha = digest(root/"inputs.SHA256SUMS")
    roles = plan["evaluation_order"]
    groups={role:{} for role in roles}
    all_attempts=Counter()
    attempts_by_role={role:Counter() for role in roles}
    for task in jobs["tasks"]:
        role=task["role"]
        if task["checkpoint"]!=plan["models"][role]:
            raise ValueError("shard changed its frozen policy")
        verified=verify_completed(task,panel,plan["panel"]["sha256"],source_manifest_sha)
        if len(verified["attempts"])>plan["evaluation"]["max_attempts"]:
            raise ValueError("confirmation shard exceeded its preregistered attempt limit")
        for row in verified["episodes"]:
            seed=row["seed"]
            if seed in groups[role]:
                raise ValueError("duplicate sealed-panel outcome")
            groups[role][seed]=row
        for attempt_index,attempt in enumerate(verified["attempts"]):
            expected_budget = (plan["evaluation"]["retry_round_budget_s"] if attempt_index
                               else task["round_budget_s"])
            if read(Path(attempt["launch"]))["round_budget_s"] != expected_budget:
                raise ValueError("confirmation attempt differs from its registered wall budget")
            attempts_by_role[role]["attempts"]+=1
            attempts_by_role[role]["evaluated_decisions_observed"]+=attempt["observed_decisions"]
            attempts_by_role[role]["attempts_with_partial_decision_count"]+=not attempt["decision_count_complete"]
    seeds=panel["seeds"]
    if any(rows.keys()!=set(seeds) for rows in groups.values()):
        raise ValueError("the final paired panel is incomplete")
    vectors=np.column_stack([[groups[role][seed]["result"]=="win" for seed in seeds] for role in roles])
    stats=paired_confirmation(vectors,seed=plan["statistical_rule"]["bootstrap_seed"])
    for role,out in zip(roles[1:],stats["comparisons"],strict=True):
        out["reference"]=role
    per_role={}
    for role,rows in groups.items():
        all_attempts.update(attempts_by_role[role])
        outcomes=Counter(row["result"] for row in rows.values())
        failures=Counter((row.get("act",0),row.get("room",""),"+".join(row.get("enemies",[])),row["result"])
                         for row in rows.values() if row["result"]!="win")
        wins=outcomes["win"]
        per_role[role]={"win_rate":wins/len(seeds),"outcomes":dict(outcomes),
                        "absolute_wilson95":[wilson_bound(wins,len(seeds),z) for z in (-1.95996398454,1.95996398454)],
                        "absolute_wilson95_one_sided_lower":wilson_bound(wins,len(seeds),-1.64485362695),
                        "attempts":dict(attempts_by_role[role]),
                        "decisions_in_finalized_games":sum(row["decisions"] for row in rows.values()),
                        "failure_strata":[{"act":k[0],"room":k[1],"encounter":k[2],"result":k[3],"games":n}
                                          for k,n in sorted(failures.items())],
                        "games_at_least_5000_decisions":sum(row["decisions"]>=5000 for row in rows.values())}
    result={"fixed_n":plan["fixed_n"],"statistical_rule":plan["statistical_rule"],"models":plan["models"],
            "game_version":plan["game_version"],"lineup":plan["lineup"],"ascension":plan["ascension"],
            "protocol_sha256":digest(root/"protocol.json"),"panel_sha256":plan["panel"]["sha256"],
            "shards_sha256":digest(root/"final-jobs.json"),"source_manifest_sha256":source_manifest_sha,
            "per_role":per_role,"paired_tests":stats,"attempts":dict(all_attempts),
            "decision":"adopt" if stats["passes_all"] else "retain_A0",
            "challenger_point_estimate_at_least_90pct":per_role["challenger"]["win_rate"]>=0.90,
            "retained_policy":plan["models"]["challenger" if stats["passes_all"] else "A0"]}
    atomic_json(root/"results.json",result)
    return result


def run_registered_shard(root: Path, index: int, grid_sha: str) -> None:
    grid_path = root/"final-jobs.json"
    if digest(grid_path) != grid_sha:
        raise ValueError("frozen confirmation grid changed")
    grid = read(grid_path)
    if not 0 <= index < len(grid["tasks"]):
        raise ValueError("out-of-range confirmation shard index")
    task = grid["tasks"][index]
    settings = grid["evaluation"]
    previous = any((Path(task["output"])/"attempts").glob("[0-9]*"))
    round_budget = settings["retry_round_budget_s"] if previous else task["round_budget_s"]
    run_shard(task,grid["panel"],root/"source/eval_combat_macro.py",root/"inputs.SHA256SUMS",
              settings["max_attempts"],round_budget,settings["hosts"])


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","score","shard"))
    parser.add_argument("study",type=Path)
    parser.add_argument("--index",type=int)
    parser.add_argument("--jobs-sha256")
    args=parser.parse_args()
    if args.mode=="register":
        register(args.study)
    elif args.mode=="shard":
        if args.index is None or args.jobs_sha256 is None:
            parser.error("shard requires --index and --jobs-sha256")
        run_registered_shard(args.study/"p5",args.index,args.jobs_sha256)
    else:
        result=final_metrics(args.study/"p5")
        print(result["decision"], result["fixed_n"], result["paired_tests"]["comparisons"])


if __name__=="__main__":
    main()
