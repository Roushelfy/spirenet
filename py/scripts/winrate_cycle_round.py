"""Materialize versioned training rounds and freeze their exact budget receipts."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import torch

from scripts.verify_winrate_milestone import verify as verify_milestone
from scripts.winrate_cycle_diagnostics import tensor_digest
from scripts.winrate_cycle_evaluation import EVALUATOR_WALL_MIN, FINAL_RESERVE_SECONDS, contrast, grid, collect
from scripts.winrate_cycle_slurm import accounting, admission_lock, admit_locked, ledger
from scripts.winrate_fixed_pair import command, freeze, reference
from scripts.winrate_fixed_pair_slurm import TERMINAL, requested_gpu_slots
from scripts.winrate_shards import atomic_json, digest, read
from spire.continuation import Branch, EXPERTS, MILESTONES, ROUND_PROTOCOL, object_sha256, stream_seeds

STOPS = dict(zip(("d100k", "d250k", "d500k", "d1m"), MILESTONES, strict=True))
WALL_TRAIN_MIN = 34
TRAIN_RETRIES = 2


def round_cost(arm_count: int, references_count: int) -> tuple[int, int]:
    eval_shards = arm_count * 3 * 7 + 5 * references_count
    return ((arm_count * 3 + TRAIN_RETRIES) * WALL_TRAIN_MIN * 60,
            (eval_shards + 8) * EVALUATOR_WALL_MIN * 60)


def stages(part: str, until: int = 0) -> dict:
    events = [{"local_start": 0, "part": part}]
    if until:
        events.append({"local_start": until, "part": "all"})
    return {mode: events for mode in EXPERTS}


def arm(name: str, role: str, lr: float, schedules: dict, family: str) -> dict:
    return {"id": name, "role": role, "base_lr": lr, "schedules": schedules, "family": family,
            "architecture": "combat_macro"}


def first_matrix(rate: float) -> list[dict]:
    if rate != 7.5e-6:
        raise ValueError("First-round control requires the registered parent LR")
    return [
        arm("C-UNFREEZE10", "control", rate, stages("suffix_only", 100000), "stabilization_control"),
        arm("C-SUFFIX100", "candidate", rate, stages("suffix_only"), "long_freeze"),
        arm("C-UNFREEZE10-LR50", "candidate", 3.75e-6, stages("suffix_only", 100000), "lower_lr"),
    ]


def parent_info(model: dict, root: Path) -> tuple[dict, Path]:
    anchor = read(root / "references.json")["anchor"]
    checkpoint = Path(model["checkpoint"])
    if digest(checkpoint) != model["sha256"]:
        raise ValueError(f"Checkpoint changed before round registration: {checkpoint}")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    extra = saved["extra"]
    provenance = extra.get("continuation")
    if model["sha256"] == anchor["sha256"]:
        cfg_ref = anchor["training_config"]
        receipt = reference(checkpoint.with_suffix(".json"))
        lineage = anchor["decisions"]
        if provenance is not None:
            raise ValueError("Anchor's original full checkpoint unexpectedly declares branch metadata")
    else:
        cfg_ref = model["parent_config"]
        receipt = model["training_receipt"]
        if digest(Path(receipt["path"])) != receipt["sha256"] or provenance is None:
            raise ValueError("Descendant lacks its original completed training-state receipt")
        verified = read(Path(receipt["path"]))
        if verified["checkpoint"]["path"] != str(checkpoint) or verified["checkpoint"]["sha256"] != model["sha256"]:
            raise ValueError("Descendant receipt describes a different checkpoint")
        if verified["continuation"] != provenance:
            raise ValueError("Parent embedded provenance differs from the archived receipt")
        lineage = provenance["lineage_decisions"]
    cfg = Path(cfg_ref["path"])
    if digest(cfg) != cfg_ref["sha256"]:
        raise ValueError("Parent's original training configuration changed")
    if lineage != model["lineage_decisions"] or saved["counters"]["version"] != model["version"]:
        raise ValueError("Registered parent lineage or policy version disagrees with its checkpoint")
    counters = {name: saved["counters"][name]
                for name in ("version", "updates", "samples_seen", "ema_steps", "expert_ema_steps")}
    config = read(cfg)
    if (not config["combat_macro_experts"] or config["ppo"]["lr"] != saved["config"]["lr"]
            or config["learner"]["fast"] or config["learner"]["cuda_graphs"] or config["learner"]["compile"]
            or saved["extra"]["actor_reset_flags"] != 15131 or saved["config"].get("policy_teacher")
            or saved["config"]["kickstart"]["teacher"]):
        raise ValueError("Parent training recipe differs from the native eager two-expert contract")
    return {
        "path": str(checkpoint), "sha256": model["sha256"], "ema_tensor_sha256": tensor_digest(saved["ema"]),
        "lineage_decisions": lineage, "base_lr": saved["config"]["lr"], "counters": counters,
        "receipt": receipt, "config": reference(cfg), "continuation_metadata_sha256": object_sha256(provenance),
        "provenance_metadata": provenance,
    }, cfg


def register(root: Path, number: str, trainer: Path, parent_model: dict, matrix: list[dict], choice: dict) -> dict:
    cycle = read(root / "protocol.json")
    if number not in cycle["round_training_seeds"]:
        raise ValueError("Cycle has no fourth training round")
    if read(root / "diagnostics/disposition.json")["status"] != "released":
        raise ValueError("The D0 evaluation gate has not released")
    replay_path = root / "replay/result/result.json"
    replay = read(replay_path)
    if not replay["passed"]:
        raise ValueError("Fixed real replay has not passed")
    if (not 2 <= len(matrix) <= 3 or len({item["id"] for item in matrix}) != len(matrix)
            or sum(item["role"] == "control" for item in matrix) != 1):
        raise ValueError("A round needs one control and one or two distinct treatment arms")
    isolation_path = root / "replay/isolation/result.json"
    isolates_expert = any("frozen" in {row["part"] for mode in item["schedules"].values() for row in mode}
                          for item in matrix)
    if isolates_expert:
        if not read(isolation_path)["passed"]:
            raise ValueError("Whole-expert isolation needs its own combat/macro/mixed replay pass")
    folder = root / "rounds" / number
    if (folder / "protocol.json").exists():
        raise ValueError(f"Round {number} is already frozen")
    parent, config_path = parent_info(parent_model, root)
    anchor = read(root / "references.json")["anchor"]
    seeds = cycle["round_training_seeds"][number]
    references_count = 1 + (parent["sha256"] != anchor["sha256"])
    if len(seeds) != 3:
        raise ValueError("A matched round requires three registered continuation streams")
    train_seconds, eval_seconds = round_cost(len(matrix), references_count)
    usage, _ = accounting(ledger(root))
    already = usage.get("gpu_seconds", 0) + usage.get("reserved_gpu_seconds", 0)
    cpu_already = usage.get("cpu_seconds", 0) + usage.get("reserved_cpu_seconds", 0)
    prospective = train_seconds + eval_seconds + FINAL_RESERVE_SECONDS
    if already + prospective > cycle["budget"]["gpu_seconds"] or cpu_already + prospective * 8 > cycle["budget"]["cpu_seconds"]:
        raise ValueError("The balanced round and remaining nomination/confirmation reserve do not fit")
    for relative in ("branches", "configs", "train", "screening", "ranking"):
        (folder / relative).mkdir(parents=True, exist_ok=True)
    source_commit = command("git", "-C", str(trainer), "rev-parse", "HEAD")
    if command("git", "-C", str(trainer), "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Training source is not the clean pinned checkout")
    panels = {stage: cycle["panels"][f"{number}-{stage}"] for stage in ("screening", "ranking")}
    exclusions = [cycle["always_excluded"], *cycle["panels"].values()]
    for item in exclusions:
        if digest(Path(item["path"])) != item["sha256"]:
            raise ValueError("Frozen cycle seed exclusions changed")
    baseline = read(config_path)
    tasks = []
    for recipe in matrix:
        for seed in seeds:
            name = f"{recipe['id']}-{seed}"
            branch_path = folder / "branches" / f"{name}.json"
            cfg_path = folder / "configs" / f"{name}.json"
            cfg = baseline | {"ppo": baseline["ppo"] | {"lr": recipe["base_lr"]},
                              "run_name": name, "run_root": str(folder / "train"), "seed": seed,
                              "continuation": str(branch_path), "run_start": 0, "max_env_decisions": MILESTONES[0],
                              "exclude_seed_panels": [item["path"] for item in exclusions],
                              "initialize_ema": "", "resume_from": ""}
            freeze(cfg_path, cfg)
            freeze(branch_path, {"mode": ROUND_PROTOCOL, "arm": recipe["id"], "role": recipe["role"],
                                 "architecture": recipe["architecture"], "schedules": recipe["schedules"],
                                 "base_lr": recipe["base_lr"], "seed": seed, "streams": stream_seeds(seed),
                                 "stops": list(MILESTONES), "screen_stops": list(MILESTONES[1:]),
                                 "parameter_manifest_sha256": anchor["manifest_sha256"],
                                 "parent": parent, "config_sha256": digest(cfg_path), "source_commit": source_commit})
            Branch.load(branch_path, seed, True)
            tasks.append({"id": name, "arm": recipe["id"], "seed": seed, "config": reference(cfg_path),
                          "branch": reference(branch_path), "initial_updates": parent["counters"]["updates"]})
    runtime = root / "source/environment.json"
    environment = read(runtime) | {"trainer_commit": source_commit}
    for key, relative in (("host_launch", baseline["hosts"]["real_config"]),
                          ("removal_rules", baseline["tokenizer"]["removal_ratings"])):
        pinned = reference(trainer / "py" / relative)
        if pinned["sha256"] != environment[key]["sha256"]:
            raise ValueError(f"Pinned trainer changes the registered {key}")
        environment[key] = pinned
    freeze(folder / "environment.json", environment)
    source = command("git", "-C", str(trainer), "ls-files", "py/spire", "py/configs", "py/scripts")
    files = {trainer / relative for relative in source.splitlines()}
    files.update(Path(item["path"]) for item in (
        *exclusions, *panels.values(), parent, parent["receipt"], parent["config"], reference(replay_path),
        environment["game"], environment["catalog"], environment["vocab"], *environment["host"],
    ))
    files.update(Path(task[key]["path"]) for task in tasks for key in ("config", "branch"))
    files.update((folder / "environment.json", root / "protocol.json", root / "diagnostics/disposition.json"))
    if isolates_expert:
        files.add(isolation_path)
    manifest = folder / "training.SHA256SUMS"
    manifest.write_text("".join(f"{digest(path)}  {path}\n" for path in sorted(files)))
    registered = {
        "mode": ROUND_PROTOCOL, "round": number, "registered_utc": datetime.now(timezone.utc).isoformat(),
        "cycle": reference(root / "protocol.json"), "choice": choice, "trainer": {"path": str(trainer), "commit": source_commit},
        "source": reference(manifest), "replay": reference(replay_path),
        "isolation_replay": reference(isolation_path) if isolates_expert else None, "parent": parent,
        "parent_model": parent_model, "arms": matrix, "seeds": seeds, "stops": STOPS, "scored": list(STOPS)[1:],
        "panels": panels, "tasks": tasks, "decision_budget": len(tasks) * MILESTONES[-1],
        "compute": {"training_wall_minutes": WALL_TRAIN_MIN, "training_gpu_seconds": train_seconds,
                    "training_retry_allocations": TRAIN_RETRIES,
                    "evaluation_gpu_seconds": eval_seconds, "phase_gpu_seconds": train_seconds + eval_seconds,
                    "phase_cpu_seconds": (train_seconds + eval_seconds) * 8,
                    "reserve_for_nomination_and_confirmation": FINAL_RESERVE_SECONDS, "prior_usage": usage,
                    "training_previous_slow_seconds": 1510, "headroom": 0.25,
                    "screening_retry_allocations": 4, "ranking_retry_allocations": 4},
    }
    freeze(folder / "protocol.json", registered)
    return registered


def advance_training(root: Path, project: Path, number: str) -> dict:
    folder = root / "rounds" / number
    registration = folder / "protocol.json"
    plan = read(registration)
    stage = f"r{number}-training"
    compute = plan["compute"]
    with admission_lock(project):
        rows = [row for row in ledger(root) if row["stage"] == stage]
        if any(row["registration"] != str(registration) for row in rows):
            raise ValueError("Training allocation references a different round registration")
        usage, status = accounting(rows)
        pending, retry, live, complete = [], [], [], []
        retries = sum(len(row["indices"]) for row in rows) - len({idx for row in rows for idx in row["indices"]})
        for index, task in enumerate(plan["tasks"]):
            attempts = [f"{row['job']}_{index}" for row in rows if index in row["indices"]]
            state = status[attempts[-1]] if attempts else None
            run = folder / "train" / task["id"]
            if state and state not in TERMINAL:
                live.append(index)
                continue
            if (run / "ckpt/d1m-continuation.json").exists():
                if not attempts:
                    raise ValueError(f"{task['id']} trained outside its registered allocation")
                if any(not (run / "ckpt" / f"{label}-continuation.json").is_file() for label in plan["stops"]):
                    raise ValueError(f"{task['id']} lacks a registered milestone receipt")
                complete.append(index)
            elif not attempts:
                if (run / "train_state.json").exists():
                    raise ValueError(f"{task['id']} trained outside its registered allocation")
                pending.append(index)
            elif len(attempts) < 2 and state in {"BOOT_FAIL", "NODE_FAIL", "PREEMPTED", "REVOKED", "TIMEOUT"}:
                retry.append(index)
            else:
                raise RuntimeError(f"{task['id']} paused after {attempts[-1]} ended {state}. Inspect its training state.")
        limit = compute["training_retry_allocations"]
        if len(retry) > limit - retries:
            raise RuntimeError("Training has more failed jobs than its registered infrastructure retry allocation")
        room = read(root / "protocol.json")["budget"]["rtx_mid_requested_gpus"] - requested_gpu_slots()
        selected = (pending + retry)[:max(0, room)]
        submission = None
        if selected:
            wall = compute["training_wall_minutes"]
            unused = len(pending) + limit - retries - len(selected)
            reserve = compute["evaluation_gpu_seconds"] + compute["reserve_for_nomination_and_confirmation"]
            launcher = Path(plan["trainer"]["path"]) / "py/scripts/winrate_cycle_train.sbatch"
            submission = admit_locked(root, project, stage, registration, selected, wall_minutes=wall,
                                      remaining_reserve_seconds=reserve + unused * wall * 60,
                                      launcher=launcher, signal_before_timeout=True)
        snapshot = {"stage": stage, "completed": len(complete), "total": len(plan["tasks"]),
                    "active": len(live), "pending": len(pending), "retry_waiting": len(retry),
                    "usage": usage, "submission": submission}
        atomic_json(folder / "training-allocation.json", snapshot)
        return snapshot


def freeze_stop(folder: Path, name: str, label: str, *, create: bool) -> dict:
    plan = read(folder / "protocol.json")
    task = next(task for task in plan["tasks"] if task["id"] == name)
    checkpoint_folder = folder / "train" / name / "ckpt"
    receipt = checkpoint_folder / f"{label}-continuation.json"
    if receipt.exists():
        recorded = read(receipt)
        for evidence in ("checkpoint", "milestone", "train_state"):
            item = recorded[evidence]
            if digest(Path(item["path"])) != item["sha256"]:
                raise ValueError(f"{name} {label} changed after it was frozen")
        return recorded
    if not create:
        raise FileNotFoundError(receipt)
    target = plan["stops"][label]
    train = checkpoint_folder.parent
    state = read(train / "train_state.json")
    saved = torch.load(checkpoint_folder / "latest.pt", map_location="cpu", weights_only=True)
    meta = saved["extra"]["continuation"]
    branch = Branch.load(task["branch"]["path"], task["seed"], True)
    stops = list(plan["stops"].values())
    prior = 0 if stops[0] == target else stops[stops.index(target) - 1]
    if (state["decisions"] != target or meta != branch.checkpoint(target, prior, state["starts"], True)
            or saved["config"]["lr"] != branch.spec["base_lr"]):
        raise ValueError(f"{name}: checkpoint, settled decision count and declared stage disagree at {label}")
    metrics = train / "metrics.jsonl"
    with metrics.open() as stream:
        learning = [row for line in stream if (row := json.loads(line))["kind"] == "learner"]
    previous_updates = task["initial_updates"]
    if prior:
        prev_label = list(plan["stops"])[stops.index(target) - 1]
        previous_updates = read(checkpoint_folder / f"{prev_label}-continuation.json")["counters"]["updates"]
    phase = [row for row in learning if row["updates"] > previous_updates]
    if not phase:
        raise ValueError(f"{name}: empty update interval at {label}")
    for row in phase:
        source = row["optimization_modes"]["parameter_stage"]
        for expert, registered in meta["experts_this_start"].items():
            for partition in ("prefix", "suffix"):
                expected_active = registered == "all" or (registered == "suffix_only" and partition == "suffix")
                info = source[f"{expert}_{partition}"]
                if bool(info["trainable_parameters"]) != expected_active or (not expected_active
                        and info["parameter_displacement_l2"] != 0):
                    raise ValueError(f"{name} {label}: unexpected {expert} {partition} parameter movement")
    record = verify_milestone(train, label, target, freeze=True, initial_updates=task["initial_updates"])
    state_copy = checkpoint_folder / f"{label}-train-state.json"
    freeze(state_copy, state)
    result = {
        "checkpoint": reference(Path(record["checkpoint"])), "milestone": reference(checkpoint_folder / f"{label}.json"),
        "train_state": reference(state_copy), "continuation": meta,
        "counters": {key: saved["counters"][key] for key in ("version", "updates", "samples_seen", "ema_steps",
                                                           "expert_ema_steps")},
    }
    freeze(receipt, result)
    return result


def round_grid(root: Path, number: str, stage: str) -> dict:
    folder = root / "rounds" / number
    plan = read(folder / "protocol.json")
    anchor = read(root / "references.json")["anchor"]
    evaluator = read(root / "diagnostics/disposition.json")["evaluator"]
    refs = [{"id": "working-parent", "recipe": "parent", "training_seed": None, "label": "fixed",
             "checkpoint": plan["parent"]["path"], "sha256": plan["parent"]["sha256"],
             "version": plan["parent"]["counters"]["version"], "lineage_decisions": plan["parent"]["lineage_decisions"]}]
    if anchor["sha256"] != refs[0]["sha256"]:
        refs.append({"id": "C-anchor", "recipe": "anchor", "training_seed": None, "label": "fixed",
                     "checkpoint": anchor["path"], "sha256": anchor["sha256"], "version": anchor["version"],
                     "lineage_decisions": anchor["decisions"]})
    models = []
    dependencies = {"training_registration": reference(folder / "protocol.json"),
                    "exact_training_audit": reference(folder / "training-audit.json")}
    if stage == "ranking":
        decisions = read(folder / "screening/selections.json")
        models = decisions["selected"]
        dependencies["all_selections_before_ranking"] = reference(folder / "screening/selections.json")
        if len(models) != len(plan["tasks"]):
            raise ValueError("Ranking must give every registered run one slot")
    else:
        for task in plan["tasks"]:
            for label in plan["scored"]:
                milestone = freeze_stop(folder, task["id"], label, create=False)
                base = folder / "train" / task["id"] / "ckpt"
                models.append({
                    "id": f"{task['id']}-{label}", "recipe": task["arm"], "training_seed": task["seed"], "label": label,
                    "checkpoint": milestone["checkpoint"]["path"], "sha256": milestone["checkpoint"]["sha256"],
                    "version": milestone["counters"]["version"], "age": plan["stops"][label],
                    "lineage_decisions": milestone["continuation"]["lineage_decisions"],
                    "training_receipt": reference(base / f"{label}-continuation.json"), "parent_config": task["config"],
                })
    return grid(root, f"r{number}-{stage}", folder / stage / "grid.json", plan["panels"][stage], models + refs,
                evaluator, games_max=(7424 if stage == "screening" else 11264),
                retry_shards=plan["compute"][f"{stage}_retry_allocations"], dependencies=dependencies)


def select(root: Path, number: str) -> dict:
    folder = root / "rounds" / number
    plan = read(folder / "protocol.json")
    scores, _ = collect(folder / "screening/grid.json")
    selected = []
    for task in plan["tasks"]:
        candidates = [scores["results"][task["id"] + "-" + label] for label in plan["scored"]]
        winner = min(candidates, key=lambda row: (-row["wins"], row["model"]["age"], row["model"]["sha256"]))
        selected.append(winner["model"])
    result = {"screening": reference(folder / "screening/scored.json"), "selected": selected}
    freeze(folder / "screening/selections.json", result)
    return result


def summarize(root: Path, number: str) -> dict:
    import numpy as np
    folder = root / "rounds" / number
    plan = read(folder / "protocol.json")
    scored, wins = collect(folder / "ranking/grid.json")
    scores = scored["results"]
    control = next(arm["id"] for arm in plan["arms"] if arm["role"] == "control")
    seeds = plan["seeds"]
    recipes = {}
    for arm in plan["arms"]:
        rows = [next(row for row in scores.values()
                     if row["model"]["recipe"] == arm["id"] and row["model"]["training_seed"] == seed)
                for seed in seeds]
        recipes[arm["id"]] = np.stack([wins[row["model"]["id"]] for row in rows])
    paired = {}
    ancestor_key = "C-anchor" if "C-anchor" in wins else "working-parent"
    for index, arm in enumerate(plan["arms"]):
        name = arm["id"]
        data = recipes[name]
        rng = 55500 + int(number) * 20 + 3 * index
        own = contrast(data - wins["working-parent"], seeds, rng_seed=rng)
        ancestor = contrast(data - wins[ancestor_key], seeds, rng_seed=rng + 1)
        relative = contrast(data - recipes[control], seeds, rng_seed=rng + 2)
        paired[name] = {
            "own_parent": own, "anchor": ancestor, "control": relative, "mean": float(data.mean()),
            "worst": float(data.mean(axis=1).min()),
            "useful": own["mean_difference"] >= 0.005 and own["positive_seeds"] >= 2
                      and (arm["role"] == "control" or relative["mean_difference"] > 0),
        }
    candidates = [row for row in scores.values() if row["model"]["training_seed"] is not None]
    best = min(candidates, key=lambda row: (-row["wins"], row["model"]["training_seed"], row["model"]["recipe"]))
    incumbent = scores["working-parent"]
    anchor = scores[ancestor_key]
    replace = best["wins"] > max(incumbent["wins"], anchor["wins"])
    working_model = best["model"] if replace else plan["parent_model"]
    if not replace and anchor["wins"] > incumbent["wins"]:
        working_model = anchor["model"]
    result = {
        "ranking": reference(folder / "ranking/scored.json"), "screen": reference(folder / "screening/scored.json"),
        "selections": reference(folder / "screening/selections.json"), "comparisons": paired,
        "round_nominee": best["model"], "working_parent": working_model, "replaces_parent": replace,
        "training_decisions": plan["decision_budget"], "ranking_games": sum(row["games"] for row in scores.values()),
    }
    freeze(folder / "decision.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest="action", required=True)
    stop = action.add_parser("freeze-stop")
    stop.add_argument("folder", type=Path)
    stop.add_argument("name")
    stop.add_argument("milestone", choices=STOPS)
    stop.add_argument("--create", action="store_true")
    for name in ("register-first", "train", "screen", "select", "rank", "summarize"):
        stage = action.add_parser(name)
        stage.add_argument("root", type=Path)
        if name == "register-first":
            stage.add_argument("trainer", type=Path)
        else:
            stage.add_argument("round")
            if name == "train":
                stage.add_argument("project", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.action == "freeze-stop":
        print(digest(Path(freeze_stop(args.folder, args.name, args.milestone, create=args.create)["checkpoint"]["path"])))
    elif args.action == "register-first":
        decision = args.root / "midpoint/decision.json"
        print(register(args.root, "01", args.trainer, read(decision)["working_parent"], first_matrix(7.5e-6),
                       {"midpoint": reference(decision), "family": "preallocated_registered_stabilization"})["compute"])
    elif args.action == "train":
        print(json.dumps(advance_training(args.root, args.project, args.round)))
    elif args.action in ("screen", "rank"):
        print(len(round_grid(args.root, args.round, {"screen": "screening", "rank": "ranking"}[args.action])["tasks"]))
    else:
        result = (select if args.action == "select" else summarize)(args.root, args.round)
        print(list(result))
