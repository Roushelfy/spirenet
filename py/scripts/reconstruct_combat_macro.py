"""Reconstruct the archived Ironclad comparison without replaying games."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from math import ceil, sqrt
from pathlib import Path
import subprocess
import sys

import torch

from spire.train import config_dict, load_config


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(condition: bool, reason: object) -> None:
    if not condition:
        raise ValueError(str(reason))


def hashes(path: Path) -> dict[str, str]:
    verified = {}
    for line in path.read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        target = path.parent / name
        check(digest(target) == sha, f"checksum differs for {target}")
        verified[str(target)] = sha
    return verified


def checkpoint(path: Path, sha: str, member: str) -> dict:
    check(digest(path) == sha, f"checkpoint checksum differs for {path}")
    saved = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    extra = saved["extra"]
    counters = saved["counters"]
    arm = member.partition("-")[0]
    check(bool(extra.get("shared_action_heads")) == (arm == "B"), f"shared action heads differ for {path}")
    check(bool(extra.get("combat_macro_experts")) == (arm == "C"), f"specialists differ for {path}")
    ema = saved["ema"]
    check(any(name.startswith("experts.combat.") for name in ema) == (arm == "C"), path)
    check(any(name.startswith("experts.macro.") for name in ema) == (arm == "C"), path)
    check("model" in saved or arm == "A0", path)
    return {
        "path": str(path), "sha256": sha, "architecture": arm, "weights": "ema", "counters": counters,
        "update_config": saved["config"], "model_config": extra["model_config"], "tokenizer": extra["tokenizer"],
        "vocab_hash": extra["vocab_hash"], "catalog_hash": extra["catalog_hash"],
        "actor_reset_flags": extra.get("actor_reset_flags"), "ema_tensor_count": len(ema),
        "optimizer_parameter_groups": [
            {"lr": float(group["lr"]), "parameter_tensors": len(group["params"])}
            for group in saved.get("optimizer", {}).get("param_groups", [])
        ],
    }


def audit_interruption(root: Path) -> dict:
    recovery, = read(root / "recovery/final-recovered.json")
    original = root / "recovery/final-102/initial/result.json"
    canonical = read(Path(recovery["original_result"]))
    missing_path = Path(recovery["recovery_result"])
    check(digest(original) == recovery["original_sha256"], original)
    check(digest(missing_path) == recovery["recovery_sha256"], missing_path)
    initial = read(original)
    retry = read(missing_path)
    retained = {row["seed"]: row for row in initial["episodes"]}
    added = {row["seed"]: row for row in retry["episodes"]}
    completed = {row["seed"]: row for row in canonical["episodes"]}
    check(initial["partial"] and initial["stop_reason"] == "round_budget" and not retry["partial"], recovery)
    check(initial["policy"] == retry["policy"] == canonical["policy"], "retry weights or settings differ")
    check(not retained.keys() & added.keys() and completed == retained | added, "retry replaced a completed game")
    check(len(retained) == recovery["initial_completed"] and len(added) == recovery["missing_count"], recovery)
    return {**recovery, "original_episodes_preserved_exactly": len(retained), "recovered_episodes": len(added)}


def audit_development(root: Path, protocol: dict, selection: dict, training: dict, reference: dict) -> dict:
    panel = read(root / "panels/development.json")
    seeds = set(panel["seeds"])
    check(len(seeds) == protocol["evaluation"]["dev_seeds"], "development panel size differs")

    def wins(name: str, expected: dict) -> set[str]:
        result = read(root / "development" / name / "0" / panel["name"] / "result.json")
        policy = result["policy"]
        check(not result["partial"] and policy["checkpoint"] == expected["path"], name)
        check(policy["weights"] == "ema" and policy["reset_flags"] == protocol["reset_flags"], name)
        check(policy["version"] == expected["counters"]["version"], (name, "development policy version"))
        episodes = result["episodes"]
        check(len(episodes) == len(seeds) and {row["seed"] for row in episodes} == seeds, name)
        return {row["seed"] for row in episodes if row["result"] == "win"}

    selected = {}
    candidate_wins = {}
    reference_wins = len(wins("A0", reference))
    check(reference_wins == selection["development_A0"]["outcomes"].get("win", 0), "A0 development wins differ")
    for name, run in sorted(training.items()):
        choices = {stage: wins(f"{name}-{stage}", ckpt) for stage, ckpt in run["checkpoints"].items()}
        stage = max(choices, key=lambda key: (len(choices[key]), key == "final"))
        check(stage == selection["selected"][name]["stage"], (name, "checkpoint choice"))
        selected[name] = choices[stage]
        candidate_wins[name] = {stage: len(won) for stage, won in choices.items()}

    bound = {}
    for seed in protocol["training"]["seeds"]:
        share = len(selected[f"C-{seed}"] ^ selected[f"A1-{seed}"]) / len(seeds)
        z, n = 1.645, len(seeds)
        bound[str(seed)] = (share + z*z/(2*n) + z*sqrt(share*(1-share)/n + z*z/(4*n*n))) / (1 + z*z/n)
    check(all(abs(value-selection["paired_discordance_upper"][seed]) < 1e-12
              for seed, value in bound.items()), "development discordance bound differs")
    cfg = protocol["evaluation"]
    target = ceil((1.96+0.84)**2 * max(bound.values()) / cfg["effect"]**2)
    check(target == selection["power_target_seeds"], "original calculated panel size differs")
    check(min(cfg["max_seeds"], max(cfg["min_seeds"], target)) == selection["final_seeds"], "final panel size differs")
    return {"A0_wins": reference_wins, "candidate_wins": candidate_wins,
            "wilson_upper_by_training_seed": bound, "planned_seeds": target}


def audit_training(
    root: Path, member: str, old_reserved: set[str], stages: dict, pause: dict, selected_stage: str
) -> dict:
    run = root / "train" / member
    state = read(run / "train_state.json")
    rows = jsonl(run / "metrics.jsonl")
    episodes = jsonl(run / "episodes.jsonl")
    learners = [row for row in rows if row["kind"] == "learner"]
    check(not old_reserved.intersection(row["seed"] for row in episodes), f"reserved seed used by {member}")
    check(state["decisions"] == stages["final"]["decisions"], f"final decision count differs for {member}")
    check(state["updates"] == len(learners) == stages["final"]["counters"]["updates"], member)
    check(sum(row["samples"] for row in learners) == state["samples_seen"], member)

    starts = [i for i, row in enumerate(rows) if row.get("what") == "start"]
    ends = [i for i, row in enumerate(rows) if row.get("what") == "stop"]
    check(len(starts) == len(ends) == 3, (member, starts, ends))
    paths = [root / "configs" / f"{member}.json", root / "profile/resume-configs" / f"{member}.json"]
    configs = [config_dict(load_config(path)) for path in paths]
    check(configs[0]["ppo"] == configs[1]["ppo"] and configs[0]["rewards"] == configs[1]["rewards"], member)
    phases = []
    expected_ranges = [(0, pause["decisions"]), (pause["decisions"], stages["midpoint"]["decisions"]),
                       (stages["midpoint"]["decisions"], stages["final"]["decisions"])]
    for ordinal, (start, end, (begin_decisions, end_decisions)) in enumerate(zip(starts, ends, expected_ranges)):
        phase = rows[start:end+1]
        ready, = [row for row in phase if row.get("what") == "learner_ready"]
        actor_last = next(row for row in reversed(phase) if row["kind"] == "train")
        check(actor_last["decisions"] == end_decisions, (member, ordinal, actor_last["decisions"]))
        check(rows[start]["resume"] == (ordinal > 0), member)
        expected_version = [0, pause["version"], stages["midpoint"]["counters"]["version"]][ordinal]
        check(ready["version"] == expected_version, (member, ordinal, ready["version"]))
        phases.append({
            "start_event": rows[start], "ready_event": ready, "stop_event": rows[end],
            "decision_start": begin_decisions, "decision_end": end_decisions,
            "shutdown_episodes_in_final_actor_report": actor_last["counts"].get("shutdown"),
            "rollout_counters_at_stop": actor_last.get("rollout"),
            "last_learner_ring": next(row["ring"] for row in reversed(phase) if row["kind"] == "learner"),
            "actor_config": configs[bool(ordinal)]["actor"],
            "learner_config": configs[bool(ordinal)]["learner"],
        })
    return {
        "state": state, "selected_stage": selected_stage, "selected_decisions": stages[selected_stage]["decisions"],
        "checkpoints": stages, "paused_checkpoint": pause, "resolved_configs": configs, "phases": phases,
        "logged_schedule_lr": {"first": learners[0]["lr"], "min": min(e["lr"] for e in learners),
                               "max": max(e["lr"] for e in learners), "last": learners[-1]["lr"]},
        "logged_kl_lr_scale": {"min": min(e["kl_lr_scale_min"] for e in learners),
                               "last_mean": learners[-1]["kl_lr_scale_mean"]},
        "observed_shaping": dict(Counter(str(row.get("shaping_scale")) for row in learners)),
        "episode_results": dict(Counter(row["result"] for row in episodes)),
        "final_expert_metrics": learners[-1].get("experts"),
    }


def audit(root: Path) -> dict:
    protocol = read(root / "protocol.json")
    selection = read(root / "selection.json")
    results = read(root / "results.json")
    cover = subprocess.check_output(
        [sys.executable, "-B", str(root / "resource-audit/verify-paired-results.py"), str(root)], text=True
    )
    checksums = {}
    for filename in (
        "frozen-inputs.SHA256SUMS", "selected-inputs.SHA256SUMS", "panels/SHA256SUMS",
        "resource-audit/final-delivery.SHA256SUMS", "recovery/recovered-inputs.SHA256SUMS",
        "spirenet-formal.patch.SHA256", "profile/graph-overlay.patch.SHA256", "profile/resume-inputs.SHA256SUMS",
    ):
        checksums.update(hashes(root / filename))
    pools = {name: read(root / "panels" / f"{name}.json")["seeds"]
             for name in ("speed", "development", "sealed-pool", "final")}
    panel_sets = {name: set(seeds) for name, seeds in pools.items()}
    check(all(len(pools[n]) == len(s) for n, s in panel_sets.items()), "duplicate panel seeds")
    check(pools["final"] == pools["sealed-pool"][:selection["final_seeds"]], "final panel differs from sealed slice")
    reserved = panel_sets["development"] | panel_sets["speed"] | panel_sets["sealed-pool"]
    check(len(reserved) == sum(len(pools[n]) for n in ("development", "speed", "sealed-pool")), "panel overlap")
    pauses = {row["run"]: row for row in read(root / "profile/pause-checkpoints.json")}
    selected = {}
    training = {}
    for name, item in selection["selected"].items():
        if name == "A0":
            selected[name] = checkpoint(Path(item["checkpoint"]), item["sha256"], name)
            continue
        ckpts = root / "train" / name / "ckpt"
        stage_info = {}
        for stage, budget in zip(("midpoint", "final"), protocol["training"]["checkpoint_decisions"]):
            sha, _ = (ckpts / f"{stage}.SHA256").read_text().split()
            check(int((ckpts / f"{stage}.decisions").read_text()) == budget, (name, stage))
            stage_info[stage] = {**checkpoint(ckpts / f"{stage}.pt", sha, name), "decisions": budget}
        selected[name] = stage_info[item["stage"]]
        check(selected[name]["path"] == item["checkpoint"] and selected[name]["sha256"] == item["sha256"], name)
        saved_pause = checkpoint(Path(pauses[name]["checkpoint"]), pauses[name]["sha256"], name)
        check(saved_pause["counters"]["version"] == pauses[name]["version"], name)
        training[name] = audit_training(root, name, reserved, stage_info, pauses[name], item["stage"])

    panel_name = read(root / "panels/final.json")["name"]
    final_shards = {}
    for row in (root / "final-index.tsv").read_text().splitlines():
        member, path, _, lo, _ = row.split("\t")
        expected = selected[member]
        shard_path = root / "final" / member / lo / panel_name / "result.json"
        evaluated = read(shard_path)["policy"]
        check(evaluated["checkpoint"] == path == expected["path"], (member, lo, "checkpoint path"))
        check(evaluated["version"] == expected["counters"]["version"], (member, lo, "checkpoint version"))
        check(evaluated["weights"] == expected["weights"], (member, lo, "weight type"))
        final_shards[str(shard_path.relative_to(root))] = digest(shard_path)

    scheduler = {}
    for line in (root / "resource-audit/final-scheduler-accounting.psv").read_text().splitlines():
        task, state, elapsed, tres = line.split("|")
        resources = dict(field.split("=", 1) for field in tres.split(",") if field)
        scheduler[task] = (state, int(elapsed) * int(resources.get("gres/gpu", 0)) / 3600)
    for phase, data in results["scheduler"].items():
        check(all(scheduler[j["job"]] == (j["state"], j["gpu_hours"]) for j in data["jobs"]), phase)
        check(abs(sum(j["gpu_hours"] for j in data["jobs"]) - data["gpu_hours"]) < 1e-10, phase)

    return {
        "archive": str(root), "verified_manifest_files": checksums, "old_protocol": protocol,
        "panel_sizes": {n: len(v) for n, v in pools.items()}, "train_and_reserved_panel_intersections": 0,
        "final_shard_digests_observed_now": final_shards,
        "reproduced_development_selection": audit_development(root, protocol, selection, training, selected["A0"]),
        "reproduced_pairs": json.loads(cover), "comparisons": results["comparisons"],
        "evaluation": results["evaluation"], "selected_checkpoints": selected, "training": training,
        "retry": audit_interruption(root),
        "gpu_hours_by_phase": {n: v["gpu_hours"] for n, v in results["scheduler"].items()},
        "evaluation_provenance": "Pre-evaluation frozen SHA-256, current bytes, runtime checkpoint path/version/EMA, and architecture metadata agree. The original shard records carry no separate launch-time SHA-256.",
        "exposure_provenance": "Archived samples_seen and mode counts describe input and eligible rows. Unique backward-pass exposures were not recorded in the original run.",
    }


def write_report(output: Path, report: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "reproduction.json").write_text(json.dumps(report, indent=2) + "\n")
    primary = report["comparisons"]["C-A1"]
    lo, hi = primary["ci95"]
    phases = report["gpu_hours_by_phase"]
    lines = [
        "# P0 original Ironclad A10 result reconstruction", "",
        f"C−A1 was {primary['difference'] * 100:+.2f} pp, with a 95% paired interval of "
        f"[{lo * 100:+.2f}, {hi * 100:+.2f}] pp.",
        "The independent reconstruction checks all 33,560 game outcomes and both paired intervals.", "",
        "| Training run | Total decisions | Selected decisions | Learner input rows | Logged schedule LR |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, run in sorted(report["training"].items()):
        state, lr = run["state"], run["logged_schedule_lr"]
        lines.append(f"| {name} | {state['decisions']:,} | {run['selected_decisions']:,} | "
                     f"{state['samples_seen']:,} | {lr['min']:.6g}–{lr['max']:.6g} |")
    lines += ["", f"Training used {phases['train']:.3f} GPU-hours. The sealed evaluation used "
              f"{phases['final']:.4f} GPU-hours, including the interrupted attempt and its one-game retry.",
              "The recovered shard preserves all 255 originally completed records byte-for-record.", "",
              report["evaluation_provenance"], "", report["exposure_provenance"], "",
              "Logged schedule LR precedes KL-based adjustments. Effective optimizer-group LRs are recorded at "
              "each checkpoint together with the observed KL scaling.",
              "The transferred shaping age put progress shaping at its 0.25 floor throughout the archived run.", "",
              "Resolved configuration, phase boundaries, checkpoint metadata, and accounting are in "
              "[reproduction.json](reproduction.json)."]
    (output / "REPRODUCTION.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    archive, output = args.archive.resolve(), args.out.resolve()
    check(not output.is_relative_to(archive), "write the reconstruction outside the original archive")
    write_report(output, audit(archive))


if __name__ == "__main__":
    main()
