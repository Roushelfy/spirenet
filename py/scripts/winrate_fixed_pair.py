"""Preregister and score the fresh fixed C/A0 validation using the standard shard runner."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
import secrets
import subprocess
import sys

import numpy as np
from scipy.stats import binom

from spire.actor import canonical_seed, random_seed, seed_to_wire
from scripts.winrate_confirmation import (
    ALPHA, BOOTSTRAP_STUDIES, POWER_STUDIES, bootstrap_nonpositive, paired_confirmation, plan_power,
)
from scripts.winrate_shards import atomic_json, digest, load_panel, read, source_files, verify_completed

MODE = "fixed_policy_pair_v1"
ROLES = ("C-fixed", "A0")
POWER_SEED = 54811
ANALYSIS_SEED = 54812
SHARD_SIZE = 256
N_CEILING = 16384
GPU_LIMIT = 32
CPU_PER_GPU = 8
MAX_ATTEMPTS = 2
STAGE = "validation"


def command(*args: str) -> str:
    return subprocess.check_output(args, text=True).strip()


def reference(path: Path) -> dict:
    return {"path": str(path), "sha256": digest(path)}


def freeze(path: Path, value: dict) -> None:
    if path.exists():
        if read(path) != value:
            raise ValueError(f"{path} is already frozen")
    else:
        atomic_json(path, value)


def development(old: Path) -> tuple[dict, dict]:
    selection = old / "c3/selection.json"
    gate = old / "confirmation/gate-decision.json"
    c = read(selection)["research_incumbent"]
    prior = read(gate)
    a0 = prior["deployment_incumbent"]
    if (prior["g2"] or prior["status"] != "g2_not_met" or prior["fresh_games_opened"] != 0
            or prior["selection_sha256"] != digest(selection) or prior["research_incumbent"] != c):
        raise ValueError("The previous G2 decision does not identify the frozen research incumbent")
    frozen_a0 = read(old / "references.json")["frozen"]["A0"]
    if (a0["checkpoint"], a0["sha256"], a0["version"]) != (
        frozen_a0["path"], frozen_a0["sha256"], frozen_a0["version"]
    ):
        raise ValueError("The previous deployment decision conflicts with the released policy identity")

    def extract(root: Path, stage: str, checkpoint: dict) -> tuple[dict, list[dict], dict]:
        jobs_path = root / f"{stage}-jobs.json"
        protocol_path = root / "protocol.json"
        source_path = root / "inputs.SHA256SUMS"
        jobs = read(jobs_path)
        if (jobs["stage"] != stage or jobs["protocol_sha256"] != digest(protocol_path)
                or jobs["panel"] != read(protocol_path)[f"{stage}_panel"]):
            raise ValueError(f"{jobs_path} lost its original registration")
        if stage == "ranking" and jobs["screening_grid_sha256"] != digest(root / "screening-jobs.json"):
            raise ValueError("The selected incumbent lost its archived ranking shortlist")
        panel = load_panel(jobs["panel"])
        rows, shards = [], []
        for task in jobs["tasks"]:
            if task["checkpoint"] != checkpoint:
                continue
            if task["start"] != len(rows):
                raise ValueError("Archived tasks changed their seed order")
            result = verify_completed(task, panel, jobs["panel"]["sha256"], digest(source_path))
            receipt = reference(Path(task["output"]) / "completed.json")
            job_ids = [read(Path(attempt["launch"]))["job"] for attempt in result["attempts"]]
            shards.append({
                "task": task["id"], "start": task["start"], "stop": task["stop"], "receipt": receipt,
                "slurm_jobs": job_ids, "attempts": result["attempts"],
            })
            rows.extend(result["episodes"])
        if len(rows) != 1024 or [row["seed"] for row in rows] != panel["seeds"]:
            raise ValueError("The frozen checkpoint needs a complete ordered 1,024-game evaluation")
        return jobs["panel"], rows, {
            "checkpoint": checkpoint, "protocol": reference(protocol_path), "jobs": reference(jobs_path),
            "source": reference(source_path), "shards": shards,
        }

    c_panel, c_rows, c_archive = extract(old / "c3", "ranking", c)
    a0_panel, a0_rows, a0_archive = extract(old / "c2", "reference_ranking", a0)
    if c_panel != a0_panel:
        raise ValueError("The development checkpoints were evaluated on different seed panels")
    for model in (c, a0):
        if digest(Path(model["checkpoint"])) != model["sha256"]:
            raise ValueError("The frozen checkpoint changed")
    archive = {
        "panel": c_panel, "roles": dict(zip(ROLES, (c_archive, a0_archive), strict=True)),
        "selection": reference(selection), "prior_gate": reference(gate),
        "prior_closeout": reference(old / "study-closeout-evidence.json"),
    }
    rows = [{"seed": c_row["seed"], ROLES[0]: c_row, ROLES[1]: a_row}
            for c_row, a_row in zip(c_rows, a0_rows, strict=True)]
    return archive | {"rows": rows}, dict(zip(ROLES, (c, a0), strict=True))


def outcomes(rows: list[dict]) -> np.ndarray:
    return np.array([[row[role]["result"] == "win" for role in ROLES] for row in rows], dtype=np.int8)


def evaluate_finite_rule(power: dict) -> dict:
    n = power["fixed_n"]
    if n is None:
        raise ValueError("The requested power does not fit within the 16,384-seed cap")
    probability = [power["alternative_pattern_probabilities"][key] for key in ("00", "01", "10", "11")]
    rng = np.random.default_rng(np.random.SeedSequence([POWER_SEED, n]))
    draws = rng.multinomial(n, probability, size=POWER_STUDIES)
    p = bootstrap_nonpositive(n, draws[:, 2], draws[:, 1])
    error = 2e-12
    cutoff = ceil(ALPHA * BOOTSTRAP_STUDIES) - 1
    proxy = p < ALPHA
    finite = binom.cdf(cutoff, BOOTSTRAP_STUDIES, p)
    lower = binom.cdf(cutoff, BOOTSTRAP_STUDIES, np.minimum(1, p + error))
    upper = binom.cdf(cutoff, BOOTSTRAP_STUDIES, np.maximum(0, p - error))
    if int(proxy.sum()) != power["examined"][-1]["passed_studies"]:
        raise ValueError("The registered planning simulation did not reproduce")
    return {
        "conditional_tail_tolerance": error, "finite_nonpositive_count_maximum": cutoff,
        "simulated_studies": len(draws), "proxy_pass_rate": float(proxy.mean()),
        "finite_expected_power": float(finite.mean()),
        "finite_expected_power_conditional_bounds": [float(lower.mean()), float(upper.mean())],
        "expected_rule_disagreement": float(np.where(
            proxy, binom.sf(cutoff, BOOTSTRAP_STUDIES, p), finite
        ).mean()),
        "proxy_classifications_within_tolerance": int((np.abs(p - ALPHA) <= error).sum()),
    }


def exclusions(project: Path, trainer: Path, output: Path) -> tuple[set, dict]:
    """Include archived episode logs, sealed rosters, and configured panel references."""
    from hashlib import sha256
    import json

    run_root = project / "runs"
    excluded, records, panels, logs = set(), [], set(), set()

    def add(seed: str) -> None:
        value = canonical_seed(seed)
        seed_to_wire(value)
        excluded.add(value)

    for directory in (run_root, trainer / "eval"):
        for path in directory.rglob("*"):
            if output in path.parents or not path.is_file():
                continue
            if path.name.endswith(".episodes.jsonl") or path.name == "episodes.jsonl":
                logs.add(path)
            elif path.suffix == ".json":
                name = path.name.lower()
                if (path.parent.name == "panels" or any(fragment in name for fragment in ("panel", "replay", "seed"))
                        or path.parent.name == "configs"):
                    if path.stat().st_size <= 10_000_000:
                        obj = read(path)
                        if not isinstance(obj, dict):
                            continue
                        if isinstance(obj.get("seeds"), list):
                            panels.add(path)
                        for configured in obj.get("exclude_seed_panels", []):
                            panels.add(Path(configured))
                        if isinstance(obj.get("seed"), str) and len(canonical_seed(obj["seed"])) == 12:
                            add(obj["seed"])
                            records.append(reference(path) | {"kind": "registered_game_seed", "seed_count": 1})
    for path in sorted(panels):
        seeds = read(path)["seeds"]
        for seed in seeds:
            add(seed)
        records.append(reference(path) | {"kind": "panel", "seed_count": len(seeds)})
    for path in sorted(logs):
        hasher, count, partial_tail = sha256(), 0, False
        with path.open("rb") as stream:
            for line in stream:
                hasher.update(line)
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    if line.endswith(b"\n"):
                        raise
                    partial_tail = True
                    continue
                if isinstance(record.get("seed"), str):
                    add(record["seed"])
                    count += 1
        records.append({"path": str(path), "sha256": hasher.hexdigest(), "kind": "episode_log",
                        "seed_count": count, "partial_tail": partial_tail})
    return excluded, {"input_roots": [str(run_root), str(trainer / "eval")],
                      "excluded_distinct": len(excluded), "sources": records}


def compute_limits(archive: dict, n: int) -> dict:
    archive_jobs = sorted({job for role in archive["roles"].values() for shard in role["shards"]
                           for job in shard["slurm_jobs"]})
    observed = {}
    for line in command("sacct", "-n", "-X", "-P", "-j", ",".join(archive_jobs),
                        "-o", "JobIDRaw,State,ElapsedRaw,AllocCPUS,AllocTRES").splitlines():
        job, state, elapsed, cpus, tres = line.split("|")[:5]
        if job in archive_jobs:
            if state != "COMPLETED" or int(cpus) != CPU_PER_GPU or "gres/gpu=1" not in tres.split(","):
                raise ValueError(f"{job} is not a comparable one-GPU scoring shard")
            observed[job] = int(elapsed)
    if set(observed) != set(archive_jobs):
        raise ValueError("Slurm did not return all archived paired job durations")
    # Include evaluator shutdown and wrapper headroom beyond 125% of the slowest shard.
    wall_minutes = ceil((1.25 * max(observed.values()) + 45) / 60)
    attempts = 2 * n // SHARD_SIZE * MAX_ATTEMPTS
    seconds = attempts * wall_minutes * 60
    return {
        "partition": "rtx-mid", "account_concurrent_gpu_ceiling": GPU_LIMIT, "cpus_per_gpu": CPU_PER_GPU,
        "memory_per_task": "36G", "baseline_slurm_elapsed_seconds": observed,
        "max_comparable_elapsed_seconds": max(observed.values()), "headroom_factor": 1.25,
        "completed_game_ceiling": 2 * n, "launch_probe_game_ceiling": 64, "launch_probe_games": 0,
        "wall_minutes_per_shard": wall_minutes, "max_slurm_attempts_per_shard": MAX_ATTEMPTS,
        "gpu_seconds_ceiling": seconds, "cpu_seconds_ceiling": seconds * CPU_PER_GPU,
        "wall_minutes_at_32_gpu_slots": ceil(attempts / GPU_LIMIT) * wall_minutes,
    }


def environment(trainer: Path, old: Path) -> tuple[dict, list[Path]]:
    import torch

    prior = read(old / "source/environment.json")
    launch = trainer / "py/configs/hosts/linux.toml"
    removal = trainer / "py/configs/removal-ratings.json"
    files = [prior["game"], prior["vocab"], prior["catalog"], *prior["host"]]
    for path, expected in [(launch, prior["host_launch"]), (removal, prior["removal_rules"]),
                           *((Path(value["path"]), value) for value in files)]:
        if digest(path) != expected["sha256"]:
            raise ValueError(f"The environment differs from the archived scoring contract at {path}")
    package = command("git", "-C", str(trainer), "ls-files", "py/spire", "py/scripts", "py/configs")
    commit = command("git", "-C", str(trainer), "rev-parse", "HEAD")
    if command("git", "-C", str(trainer), "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("The evaluation source checkout has local tracked changes")
    runtime = {
        "trainer_commit": commit, "python": sys.version, "torch": str(torch.__version__),
        "torch_cuda_build": torch.version.cuda, "game": prior["game"], "vocab": prior["vocab"],
        "catalog": prior["catalog"], "host": prior["host"], "host_launch": reference(launch),
        "removal_rules": reference(removal), "gpu_name": prior["hardware"].split(",")[0],
        "gpu_memory_mib": 97887, "gpu_driver": prior["gpu_driver"].split()[0],
    }
    return runtime, [trainer / name for name in package.splitlines()] + [Path(value["path"]) for value in files]


def register(root: Path, project: Path, old: Path, trainer: Path, advisor: Path) -> None:
    if (root / "protocol.json").exists():
        raise ValueError("This fixed validation already has a protocol")
    root.mkdir(parents=True, exist_ok=True)
    archive, roles = development(old)
    wins = outcomes(archive["rows"])
    power = plan_power(wins, rng_seed=POWER_SEED, pool_size=N_CEILING, minimum=4096)
    power["finite_rule_check"] = evaluate_finite_rule(power)
    n = power["fixed_n"]
    runtime, files = environment(trainer, old)
    excluded, exclusion = exclusions(project, trainer, root)
    if any(row["seed"] not in excluded for row in archive["rows"]):
        raise ValueError("The prior development panel is missing from seed exclusions")
    entropy = secrets.randbits(128)
    rng = np.random.default_rng(entropy)
    occupied = excluded.copy()
    seeds = []
    while len(seeds) < n:
        seed = random_seed(rng)
        if seed not in occupied:
            seeds.append(seed)
            occupied.add(seed)
    exclusion["generation"] = {"entropy_hex": f"{entropy:032x}", "generator": type(rng.bit_generator).__name__,
                               "rule": "Draw canonical seeds; reject duplicates and archived seeds.",
                               "numpy": np.__version__}
    values = {
        "development-pair.json": archive, "power-audit.json": power, "seed-exclusion.json": exclusion,
        "environment.json": runtime, "fresh-panel.json": {
            "name": STAGE, "lineups": ["IRONCLAD"], "ascensions": [10], "seeds": seeds,
        },
    }
    for name, value in values.items():
        freeze(root / name, value)
    panel = reference(root / "fresh-panel.json") | {"count": n}
    compute = compute_limits(archive, n)
    evaluation = {
        "weights": "ema", "inference": "greedy_eager", "hosts": 64, "reset_flags": 15131,
        "max_episode_decisions": 30000, "shard_size": SHARD_SIZE, "max_attempts": MAX_ATTEMPTS,
        "round_budget_s": compute["wall_minutes_per_shard"] * 60 - 45,
        "retry_policy": "Only replay missing infrastructure outcomes under the original policy and seed.",
    }
    plan = {
        "registration_mode": MODE, "phase": STAGE, "role_order": list(ROLES), "roles": roles,
        "advisor_plan": reference(advisor) | {
            "commit": command("git", "-C", str(advisor.parent), "rev-parse", "HEAD"),
        },
        "trainer": {"path": str(trainer), "commit": runtime["trainer_commit"]},
        "prior_selection": archive["selection"], "prior_gate": archive["prior_gate"],
        "files": {name: reference(root / name) for name in values}, "validation_panel": panel,
        "fixed_n": n, "n_ceiling": N_CEILING, "compute": compute, "evaluation": evaluation,
        "analysis": {"seed": ANALYSIS_SEED, "replicates": BOOTSTRAP_STUDIES,
                     "quantile": "inverted_cdf", "quantiles": [ALPHA, 1 - ALPHA],
                     "success": "The lower paired-bootstrap bound is strictly positive."},
        "registered_utc": datetime.now(timezone.utc).isoformat(),
    }
    protocol = root / "protocol.json"
    freeze(protocol, plan)
    tasks = [
        {"id": f"{role}-{lo:05d}", "role": role, "checkpoint": roles[role], "start": lo, "stop": lo + SHARD_SIZE,
         "output": str(root / "results" / role / f"{lo:05d}")}
        for lo in range(0, n, SHARD_SIZE) for role in ROLES
    ]
    jobs = root / f"{STAGE}-jobs.json"
    freeze(jobs, {"stage": STAGE, "panel": panel, "protocol_sha256": digest(protocol),
                  "evaluation": evaluation, "tasks": tasks})
    inputs = {*files, protocol, jobs, advisor, *(root / name for name in values),
              *(Path(record["checkpoint"]) for record in roles.values()),
              *(Path(archive[key]["path"]) for key in ("prior_gate", "selection", "prior_closeout"))}
    prepared = root / "inputs.SHA256SUMS"
    prepared.write_text("".join(f"{digest(path)}  {path}\n" for path in sorted(inputs)))
    (root / "registration.SHA256SUMS").write_text("".join(
        f"{digest(path)}  {path}\n" for path in (protocol, jobs, prepared)
    ))
    print(root / "registration.SHA256SUMS")


def verify_registration(root: Path) -> tuple[dict, dict, dict]:
    source_files(root / "registration.SHA256SUMS")
    plan = read(root / "protocol.json")
    grid = read(root / f"{STAGE}-jobs.json")
    panel = load_panel(plan["validation_panel"])
    n = plan["fixed_n"]
    if (plan["registration_mode"] != MODE or plan["role_order"] != list(ROLES)
            or grid["protocol_sha256"] != digest(root / "protocol.json")
            or grid["panel"] != plan["validation_panel"] or grid["evaluation"] != plan["evaluation"]
            or not 4096 <= n <= N_CEILING or n % SHARD_SIZE or len(panel["seeds"]) != n
            or len(grid["tasks"]) != 2 * n // SHARD_SIZE):
        raise ValueError("The fixed-pair grid no longer matches its registration")
    for index, task in enumerate(grid["tasks"]):
        role, start = ROLES[index % 2], index // 2 * SHARD_SIZE
        if (task["role"] != role or task["checkpoint"] != plan["roles"][role]
                or task["start"] != start or task["stop"] != start + SHARD_SIZE):
            raise ValueError("A shard changed a registered role or seed slice")
    return plan, grid, panel


def analyze(root: Path) -> dict:
    plan, grid, panel = verify_registration(root)
    matrix = {seed: {"seed": seed} for seed in panel["seeds"]}
    receipts = []
    source_sha = digest(root / "inputs.SHA256SUMS")
    for task in grid["tasks"]:
        result = verify_completed(task, panel, grid["panel"]["sha256"], source_sha)
        for row in result["episodes"]:
            matrix[row["seed"]][task["role"]] = row
        receipts.append(reference(Path(task["output"]) / "completed.json"))
    rows = list(matrix.values())
    paired = paired_confirmation(outcomes(rows), seed=plan["analysis"]["seed"], resamples=BOOTSTRAP_STUDIES)
    lower, upper = paired["comparisons"][0]["two_sided_95_ci"]
    result = {
        "protocol": reference(root / "protocol.json"), "pair": list(ROLES), "analysis": paired,
        "outcomes": {role: dict(Counter(row[role]["result"] for row in rows)) for role in ROLES},
        "decision": "positive_pending_inference_integration" if lower > 0 else (
            "regression" if upper < 0 else "inconclusive"
        ),
        "receipts": receipts,
    }
    freeze(root / "paired-outcomes.json", {"panel": grid["panel"], "rows": rows})
    freeze(root / "result.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    setup = sub.add_parser("register")
    for argument in ("root", "project", "old", "trainer", "advisor"):
        setup.add_argument(argument, type=lambda path: Path(path).resolve())
    score = sub.add_parser("analyze")
    score.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.action == "register":
        register(args.root, args.project, args.old, args.trainer, args.advisor)
    else:
        print(analyze(args.root)["decision"])


if __name__ == "__main__":
    main()
