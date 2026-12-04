"""Register and verify the fixed nine-run continuation matrix."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from math import ceil
from pathlib import Path

import torch

from scripts.verify_winrate_milestone import verify as verify_milestone
from scripts.winrate_fixed_pair import CPU_PER_GPU, GPU_LIMIT, command, freeze, reference, verify_registration
from scripts.winrate_shards import digest, load_panel, read
from spire.continuation import ARMS, BOUNDARY, MILESTONES, Branch, object_sha256, stream_seeds, tensor_manifest
from spire.tokenize import Tokenizer
from spire.train import build_net, load_config, load_vocab

SEEDS = (54001, 54002, 54003)
LABELS = ("d100k", "d250k", "d500k", "d1m")
SUITES = {"C": ARMS[:2], "A1": ARMS[2:]}
REFERENCE_ROLES = {"C": "C-fixed", "A1": "A1-fixed"}


def observed_train_seconds(metrics: Path) -> tuple[float, int]:
    stops = []
    for line in metrics.read_text().splitlines():
        row = json.loads(line)
        if row.get("what") == "stop":
            if row.get("reason") != "max_env_decisions":
                raise ValueError(f"Training timing includes an unmatched stop in {metrics}")
            stops.append(row["elapsed"])
    milestones = metrics.parents[2] / "milestones.tsv"
    budgets = [int(line.split("\t")[1]) for line in milestones.read_text().splitlines()]
    parent_index = budgets.index(MILESTONES[-1])
    return stops[parent_index], parent_index + 1


def seed_check(project: Path, output: Path) -> dict:
    checked = []
    for path in sorted((project / "runs").rglob("*.json")):
        if output in path.parents or not (
            path.name == "protocol.json" or path.parent.name in ("configs", "train-configs")
        ):
            continue
        raw = read(path)
        if not isinstance(raw, dict):
            continue
        ids = set(raw.get("training_seeds", []))
        if isinstance(raw.get("seed"), int):
            ids.add(raw["seed"])
        if isinstance(raw.get("ppo"), dict) and isinstance(raw["ppo"].get("seed"), int):
            ids.add(raw["ppo"]["seed"])
        if ids:
            if ids.intersection(SEEDS):
                raise ValueError(f"Proposed continuation seed was already used in {path}")
            checked.append(reference(path) | {"seed_ids": sorted(ids)})
    return {"assignments": list(SEEDS), "prior_sources": checked}


def parent_info(policy: dict, config: Path, runtime: Path, metrics: Path) -> tuple[dict, dict]:
    path = Path(policy["path"])
    if digest(path) != policy["sha256"]:
        raise ValueError(f"Frozen parent changed at {path}")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    cfg = load_config(config)
    resolved = read(config)
    recorded = read(runtime)
    if (cfg.learner.fast or cfg.learner.compile or cfg.learner.cuda_graphs or cfg.ppo.lr != 7.5e-6
            or cfg.learner.acting_weights != "ema"
            or any(recorded["learner"][key] != resolved["learner"][key]
                   for key in ("fast", "compile", "cuda_graphs", "mode_diagnostics"))
            or recorded["ppo"]["lr"] != resolved["ppo"]["lr"]):
        raise ValueError("The recovered continuation config has a different learner backend or LR")
    if not {"model", "ema", "optimizer", "ret_moments", "counters", "rng"} <= saved.keys():
        raise ValueError("Continuation requires full native parent state")
    counters = saved["counters"]
    keys = "version", "updates", "samples_seen", "ema_steps"
    if counters["version"] != policy["version"] or ("expert_ema_steps" in counters) != cfg.combat_macro_experts:
        raise ValueError("Frozen parent counters or native architecture are wrong")
    initial = {name: counters[name] for name in keys}
    if cfg.combat_macro_experts:
        initial["expert_ema_steps"] = counters["expert_ema_steps"]
    vocab, catalog = load_vocab(cfg)
    manifest = tensor_manifest(build_net(cfg, Tokenizer(vocab, cfg.tokenizer), catalog))
    if not all({item["name"] for item in manifest["parameters"]} <= state.keys()
               for state in (saved["model"], saved["ema"])):
        raise ValueError("Parent weights differ from the registered parameter names")
    launch_seconds, milestones = observed_train_seconds(metrics)
    stop_overhead = 90 * (len(MILESTONES) - milestones)
    return policy | {
        "training_config": reference(config), "actual_training_config": reference(runtime),
        "counters": initial, "inherited_schedule": {
            key: counters[key] for key in ("rules", "shaping") if key in counters
        },
        "ret_moments": saved["ret_moments"], "optimizer_group_count": len(saved["optimizer"]["param_groups"]),
        "ema": "ema from the same full checkpoint is used for evaluation",
        "metrics": reference(metrics), "observed_seconds_to_parent": launch_seconds,
        "added_stop_headroom_seconds": stop_overhead,
        "effective_lr": cfg.ppo.lr, "learner_backend": "eager",
        "wall_minutes": ceil(((launch_seconds + stop_overhead) * 1.25 + 45) / 60),
        "manifest_sha256": object_sha256(manifest), "architecture": manifest["architecture"],
    }, manifest


def register(root: Path, project: Path, old: Path, validation: Path, trainer: Path, advisor: Path) -> dict:
    if (root / "protocol.json").exists():
        raise ValueError("Continuation matrix is already registered")
    torch.set_num_threads(2)
    for rel in ("configs", "branches", "logs", "cache/cuda", "tmp", "diagnostics", "exclusion-panels"):
        (root / rel).mkdir(parents=True, exist_ok=True)
    v_plan, _, _ = verify_registration(validation)
    source = command("git", "-C", str(trainer), "rev-parse", "HEAD")
    if command("git", "-C", str(trainer), "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Continuation trainer has local tracked changes")
    previous = project / "runs/phase2-winrate/ironclad-a10-20261204"
    roles = read(old / "references.json")["frozen"]
    c = v_plan["roles"]["C-fixed"]
    ref_c = c | {"path": c["checkpoint"]}
    ref_a1 = roles["A1-fixed"]
    c_id, a_id = "C-LR25-both-52004", "A1-LR25-42001"
    c_root, a_root = old / "c3", previous / "p3"
    c_parent, c_tensors = parent_info(ref_c, c_root / f"configs/{c_id}.resolved.json",
                                      c_root / f"train/{c_id}/config.json",
                                      c_root / f"train/{c_id}/metrics.jsonl")
    a_parent, a_tensors = parent_info(ref_a1, a_root / f"configs/{a_id}.resolved.json",
                                      a_root / f"train/{a_id}/config.json",
                                      a_root / f"train/{a_id}/metrics.jsonl")
    parents = {"C": c_parent, "A1": a_parent}
    archived = read(c_root / "protocol.json")
    panels = {name: archived[f"{name}_panel"] for name in ("screening", "ranking")}
    source_exclusions = read(validation / "seed-exclusion.json")
    exclusions = {item["path"]: item["sha256"] for item in source_exclusions["sources"] if item["kind"] == "panel"}
    exclusions[v_plan["validation_panel"]["path"]] = v_plan["validation_panel"]["sha256"]
    if any(exclusions[panel["path"]] != panel["sha256"]
           for panel in (*panels.values(), v_plan["validation_panel"])):
        raise ValueError("Continuation seed exclusions do not preserve the registered evaluation panels")
    rosters = {}
    for path, expected in sorted(exclusions.items()):
        source_path = Path(path)
        if digest(source_path) != expected:
            raise ValueError(f"Prior exclusion panel changed at {source_path}")
        # Own byte-identical snapshots so another study can remove its source worktree.
        snapshot = root / "exclusion-panels" / f"{expected}.json"
        if not snapshot.exists():
            pending = snapshot.with_suffix(".tmp")
            pending.write_bytes(source_path.read_bytes())
            pending.replace(snapshot)
        if digest(snapshot) != expected:
            raise ValueError(f"Invalid exclusion panel snapshot at {snapshot}")
        rosters[path] = reference(snapshot) | {"archived_source": str(source_path)}
    if set(load_panel(panels["screening"])["seeds"]).intersection(load_panel(panels["ranking"])["seeds"]):
        raise ValueError("The original development panels overlap")
    assignment = seed_check(project, root)
    freeze(root / "seed-assignments.json", assignment)
    freeze(root / "seed-exclusions.json", {"panels": list(rosters.values()), "validation": v_plan["validation_panel"]})
    freeze(root / "C-parameters.json", c_tensors)
    freeze(root / "A1-parameters.json", a_tensors)
    for suite, parent in parents.items():
        manifest_path = root / f"{suite}-parameters.json"
        parent["parameter_manifest"] = reference(manifest_path)
    freeze(root / "references.json", {"parents": parents, "A0": v_plan["roles"]["A0"],
                                      "prior_gate": v_plan["prior_gate"]})

    runs = []
    for seed in SEEDS:
        for suite, arms in SUITES.items():
            parent = parents[suite]
            for arm in arms:
                name = f"{arm}-{seed}"
                branch_path, config_path = root / f"branches/{name}.json", root / f"configs/{name}.json"
                config = read(Path(parent["training_config"]["path"]))
                config.update(seed=seed, run_name=name, run_root=str(root / "train"),
                              continuation=str(branch_path), max_env_decisions=MILESTONES[0],
                              exclude_seed_panels=sorted({record["path"] for record in rosters.values()}),
                              initialize_ema="", resume_from="",
                              run_start=0)
                freeze(config_path, config)
                spec = {"arm": arm, "seed": seed, "streams": stream_seeds(seed), "milestones": list(MILESTONES),
                        "parameter_manifest_sha256": parent["manifest_sha256"],
                        "parent": {key: parent[key] for key in ("path", "sha256", "counters")},
                        "source_commit": source, "config_sha256": digest(config_path)}
                freeze(branch_path, spec)
                Branch.load(branch_path, seed, suite == "C")
                runs.append({"name": name, "arm": arm, "suite": suite, "seed": seed,
                             "config": reference(config_path), "branch": reference(branch_path),
                             "wall_minutes": parent["wall_minutes"], "initial_updates": parent["counters"]["updates"]})

    replay = {
        suite: reference(previous / f"diagnostics/resume/{suite}-20261231/collection.json")
        for suite in SUITES
    }
    environment = read(validation / "environment.json") | {"trainer_commit": source}
    freeze(root / "environment.json", environment)
    evaluation_minutes = v_plan["compute"]["wall_minutes_per_shard"]
    new_games = 18_688
    baseline_gpu_seconds = sum(parent["observed_seconds_to_parent"] * 3 * len(SUITES[suite])
                               for suite, parent in parents.items())
    wall_train = sum(run["wall_minutes"] for run in runs)
    wall_eval = new_games // 256 * evaluation_minutes
    plan = {
        "mode": "fixed_nine_run_continuation_v1", "registered_utc": datetime.now(timezone.utc).isoformat(),
        "trainer": {"path": str(trainer), "commit": source},
        "environment": reference(root / "environment.json"),
        "advisor_plan": reference(advisor) | {"commit": command("git", "-C", str(advisor.parent), "rev-parse", "HEAD")},
        "validation_protocol": reference(validation / "protocol.json"),
        "references": reference(root / "references.json"), "seed_assignment": reference(root / "seed-assignments.json"),
        "seed_exclusions": reference(root / "seed-exclusions.json"),
        "runs": runs, "milestones": dict(zip(LABELS, MILESTONES, strict=True)), "training_decisions": 9_000_000,
        "boundary": BOUNDARY, "panels": panels, "reference_roles": REFERENCE_ROLES, "replay": replay,
        "evaluation": v_plan["evaluation"],
        "compute": {
            "partition": "rtx-mid", "account_concurrent_gpu_ceiling": GPU_LIMIT, "cpus_per_gpu": CPU_PER_GPU,
            "memory_per_task": "36G", "ordinary_training_gpu_seconds_baseline": baseline_gpu_seconds,
            "headroom_factor": 1.25, "allocated_training_wall_minutes_total": wall_train,
            "development_completed_game_ceiling": new_games, "eval_wall_minutes_per_shard": evaluation_minutes,
            "allocated_evaluation_wall_minutes_total": wall_eval,
            "gpu_seconds_ceiling": 60 * (wall_train + wall_eval),
            "cpu_seconds_ceiling": 60 * CPU_PER_GPU * (wall_train + wall_eval),
            "elapsed_minutes_at_full_admission_excluding_queue": max(run["wall_minutes"] for run in runs)
                + ceil((new_games // 256) / GPU_LIMIT) * evaluation_minutes,
            "replay_diagnostic_gpu_seconds_ceiling": 1800, "replay_diagnostic_cpu_seconds_ceiling": 14_400,
            "new_rollout_probe_decisions": 0,
        },
        "reference_cache_rule": "Reuse only with exact parent, panel and evaluator/Host/source identity; "
                                "the compute cap includes both parent reruns.",
        "analysis": {"seed": 54821, "replicates": 100000, "endpoint": "d1m",
                     "primary": "C-UNFREEZE10 minus C-CONT", "own_parent_improvement": 0.005,
                     "positive_seeds_required": 2, "quantile": "inverted_cdf"},
    }
    freeze(root / "protocol.json", plan)
    package = command("git", "-C", str(trainer), "ls-files", "py/spire", "py/scripts", "py/configs")
    files = {root / name for name in ("protocol.json", "references.json", "seed-assignments.json",
             "seed-exclusions.json", "C-parameters.json", "A1-parameters.json", "environment.json")}
    files.update(trainer / name for name in package.splitlines())
    files.update(Path(item["path"]) for item in rosters.values())
    files.update(Path(item["path"]) for item in (environment["game"], environment["catalog"],
                                                environment["vocab"], *environment["host"]))
    files.update(Path(item["path"]) for item in (*parents.values(), *replay.values()))
    files.update(Path(run[k]["path"]) for run in runs for k in ("branch", "config"))
    files.update((advisor, validation / "protocol.json", validation / "fresh-panel.json"))
    (root / "inputs.SHA256SUMS").write_text("".join(f"{digest(path)}  {path}\n" for path in sorted(files)))
    return plan


def freeze_stop(root: Path, name: str, label: str, *, create: bool) -> dict:
    plan = read(root / "protocol.json")
    run = next(item for item in plan["runs"] if item["name"] == name)
    target = plan["milestones"][label]
    run_dir = root / "train" / name
    receipt = run_dir / "ckpt" / f"{label}-continuation.json"
    if receipt.exists():
        observed = read(receipt)
        for key in ("checkpoint", "milestone"):
            artifact = observed[key]
            if digest(Path(artifact["path"])) != artifact["sha256"]:
                raise ValueError(f"{name} changed its registered {label}")
        return observed
    if not create:
        raise FileNotFoundError(receipt)
    state = read(run_dir / "train_state.json")
    saved = torch.load(run_dir / "ckpt/latest.pt", weights_only=True, map_location="cpu")
    actual = saved["extra"]["continuation"]
    branch = Branch.load(run["branch"]["path"], run["seed"], run["suite"] == "C")
    index = MILESTONES.index(target)
    starting = 0 if index == 0 else MILESTONES[index - 1]
    expected = branch.checkpoint(target, starting, state["starts"], True)
    if actual != expected or state["decisions"] != target:
        raise ValueError(f"{name} {label} does not preserve its learner stage and exact local count")
    clock = saved["counters"]
    if ("expert_ema_steps" in clock) != (run["suite"] == "C") or "ema_steps" not in clock:
        raise ValueError(f"{name} {label} has the wrong native EMA clock fields")
    milestone = verify_milestone(run_dir, label, target, freeze=True, initial_updates=run["initial_updates"])
    freeze(run_dir / "ckpt" / f"{label}-train-state.json", state)
    item = {"checkpoint": reference(Path(milestone["checkpoint"])),
            "milestone": reference(run_dir / "ckpt" / f"{label}.json"),
            "train_state": reference(run_dir / "ckpt" / f"{label}-train-state.json"),
            "continuation": actual, "counters": {key: clock[key] for key in (
                "version", "updates", "samples_seen", "ema_steps", "expert_ema_steps",
            ) if key in clock}}
    freeze(receipt, item)
    return item


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    setup = sub.add_parser("register")
    for argument in ("root", "project", "old", "validation", "trainer", "advisor"):
        setup.add_argument(argument, type=lambda path: Path(path).resolve())
    stop = sub.add_parser("freeze-stop")
    stop.add_argument("root", type=Path)
    stop.add_argument("run")
    stop.add_argument("label", choices=LABELS)
    stop.add_argument("--create", action="store_true")
    args = parser.parse_args()
    if args.action == "register":
        plan = register(args.root, args.project, args.old, args.validation, args.trainer, args.advisor)
        print(json.dumps(plan["compute"]))
    else:
        torch.set_num_threads(2)
        print(json.dumps(freeze_stop(args.root, args.run, args.label, create=args.create)))


if __name__ == "__main__":
    main()
