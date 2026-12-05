"""Choose a matched optional round using completed paired evidence and reserved compute."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
from pathlib import Path
import json
from time import sleep

import torch

from scripts.winrate_cycle_evaluation import FINAL_RESERVE_SECONDS
from scripts.winrate_cycle_round import arm, register, round_cost, stages
from scripts.winrate_cycle_slurm import accounting, admission_lock, admit_locked, ledger
from scripts.winrate_fixed_pair import command, freeze, reference
from scripts.winrate_fixed_pair_slurm import TERMINAL, requested_gpu_slots
from scripts.winrate_shards import digest, read

ISOLATION_MINUTES = 15


def choose(root: Path, last: str) -> dict:
    rounds = [f"{number:02d}" for number in range(1, int(last) + 1)]
    if len(rounds) == 3:
        return {"action": "close", "reason": "All three preregistered rounds have complete results", "rounds": rounds}
    folder = root / "rounds" / last
    plan = read(folder / "protocol.json")
    decision = read(folder / "decision.json")
    history, failures = {}, Counter()
    for number in rounds:
        round_folder = root / "rounds" / number
        reg = read(round_folder / "protocol.json")
        decision_path = round_folder / "decision.json"
        stats = read(decision_path)["comparisons"]
        history[number] = reference(decision_path)
        family_useful = {}
        for recipe in reg["arms"]:
            if recipe["role"] != "control":
                family = recipe["family"]
                family_useful[family] = family_useful.get(family, False) or stats[recipe["id"]]["useful"]
        failures.update(family for family, useful in family_useful.items() if not useful)
    effects = decision["comparisons"]
    useful = [recipe for recipe in plan["arms"] if effects[recipe["id"]]["useful"]]
    useful.sort(key=lambda row: (-effects[row["id"]]["own_parent"]["mean_difference"], row["id"]))
    treatments = [row for row in useful if row["role"] == "candidate"]
    control = next(recipe for recipe in plan["arms"] if recipe["role"] == "control")
    parent = decision["working_parent"]
    choice = {"completed": history, "rounds": rounds, "prior_working_parent": parent,
              "families_retired": sorted(family for family, count in failures.items() if count >= 2)}
    if last == "02" and useful:
        focus = useful[0]
        candidate = focus if focus["role"] == "candidate" else min(
            (recipe for recipe in plan["arms"] if recipe["role"] == "candidate" and failures[recipe["family"]] < 2),
            key=lambda row: (-effects[row["id"]]["own_parent"]["mean_difference"], row["id"]), default=None)
        # Replicate the same comparison on new continuation draws from the same full parent.
        if candidate is not None:
            return choice | {"action": "register", "family": focus["family"], "intent": "independent_seed_replication",
                             "replication_focus": focus["id"], "parent": plan["parent_model"],
                             "matrix": [control, candidate], "evidence": effects[focus["id"]]}
    if treatments and treatments[0]["family"] == "long_freeze":
        selected = treatments[0]
        matrix = [selected | {"role": "control"},
                  arm("C-UNFREEZE50", "candidate", selected["base_lr"], stages("suffix_only", 500000), "intermediate_freeze")]
        return choice | {"action": "register", "family": "intermediate_freeze", "intent": "test_freeze_duration",
                         "parent": parent, "matrix": matrix, "evidence": effects[selected["id"]]}
    if treatments and treatments[0]["family"] == "lower_lr":
        selected = treatments[0]
        rate = selected["base_lr"] / 2
        if rate < 1.875e-6:
            raise ValueError("Second-round lower-LR follow-up falls outside the registered range")
        matrix = [selected | {"role": "control"},
                  arm("C-UNFREEZE10-LR25", "candidate", rate, selected["schedules"], "lower_lr")]
        return choice | {"action": "register", "family": "lower_lr", "intent": "replicate_and_reduce_absolute_lr",
                         "parent": parent, "matrix": matrix, "evidence": effects[selected["id"]]}

    prior_choices = [read(root / "rounds" / number / "protocol.json")["choice"] for number in rounds]
    if any(row.get("family") == "expert_isolation" for row in prior_choices):
        return choice | {"action": "close", "reason": "The matched expert-isolation comparison yielded no useful treatment"}
    audit_path = folder / "training-audit.json"
    audit = read(audit_path)["runs"]
    diagnostic = {name: run["stops"]["d1m"]["per_expert"] for name, run in audit.items()}
    baseline = control | {"role": "control"}
    matrix = [baseline]
    for active, frozen in (("combat", "macro"), ("macro", "combat")):
        matrix.append(arm(f"C-{active.upper()}-ONLY", "candidate", baseline["base_lr"],
                          baseline["schedules"] | {frozen: [{"local_start": 0, "part": "frozen"}]}, "expert_isolation"))
    return choice | {"action": "register", "family": "expert_isolation", "intent": "attribute_update_interference",
                     "parent": parent, "matrix": matrix, "training_audit": reference(audit_path), "effects": effects,
                     "terminal_interval_by_expert": diagnostic}


def isolation_replay(root: Path, project: Path, previous: Path, trainer: Path, reserve: int) -> dict:
    folder = root / "replay/isolation"
    folder.mkdir(parents=True, exist_ok=True)
    result = folder / "result.json"
    registration = folder / "protocol.json"
    if not registration.exists():
        anchor = read(root / "references.json")["anchor"]
        fixture = read(previous / "continuation/protocol.json")["replay"]["C"]
        train_source = command("git", "-C", str(trainer), "rev-parse", "HEAD")
        environment = read(root / "source/environment.json") | {"trainer_commit": train_source}
        freeze(folder / "environment.json", environment)
        source = command("git", "-C", str(trainer), "ls-files", "py/spire", "py/configs", "py/scripts")
        paths = {trainer / name for name in source.splitlines()} | {folder / "environment.json"}
        paths.update(Path(item["path"]) for item in (environment["game"], environment["catalog"], environment["vocab"],
                                                    *environment["host"], fixture, anchor["training_config"]))
        source_manifest = folder / "source.SHA256SUMS"
        source_manifest.write_text("".join(f"{digest(path)}  {path}\n" for path in sorted(paths)))
        freeze(registration, {"trainer": {"path": str(trainer), "commit": train_source}, "environment": reference(folder / "environment.json"),
                              "checkpoint": {"path": anchor["path"], "sha256": anchor["sha256"]},
                              "config": anchor["training_config"], "fixture": fixture,
                              "source": reference(source_manifest), "new_rollout_games": 0,
                              "wall_minutes": ISOLATION_MINUTES})
    while True:
        with admission_lock(project):
            rows = [row for row in ledger(root) if row["stage"].startswith("replay")]
            _, status = accounting(rows)
            attempts = [row for row in rows if row["stage"] == "replay-isolation"]
            if attempts:
                state = status[f'{attempts[-1]["job"]}_0']
                if state in TERMINAL:
                    if state == "COMPLETED" and result.exists() and read(result)["passed"]:
                        return read(result)
                    raise RuntimeError(f"Registered whole-expert replay ended {state}. Inspect its evidence.")
            elif requested_gpu_slots() < read(root / "protocol.json")["budget"]["rtx_mid_requested_gpus"]:
                requested = sum(row["wall_minutes"] * 60 * len(row["indices"]) for row in rows)
                if requested + ISOLATION_MINUTES * 60 > read(root / "protocol.json")["budget"]["fixed_replay_gpu_seconds"]:
                    raise RuntimeError("The fixed replay allocation would exceed its cycle cap")
                job = admit_locked(root, project, "replay-isolation", registration, [0], wall_minutes=ISOLATION_MINUTES,
                                   remaining_reserve_seconds=reserve,
                                   launcher=trainer / "py/scripts/winrate_cycle_isolation.sbatch")
                print("Whole-expert replay", job["job"], flush=True)
        sleep(30)


def decide(root: Path, project: Path, previous: Path, trainer: Path, last: str) -> dict:
    if (root / "rounds/closeout.json").exists():
        return read(root / "rounds/closeout.json")
    later = f"{int(last) + 1:02d}"
    next_folder = root / "rounds" / later
    if (next_folder / "protocol.json").exists():
        return read(next_folder / "protocol.json")["choice"]
    receipt = root / "rounds" / last / "next-round.json"
    choice = read(receipt) if receipt.exists() else choose(root, last)
    if choice["action"] == "register":
        cycle = read(root / "protocol.json")
        anchor = read(root / "references.json")["anchor"]
        extra_reference = choice["parent"]["sha256"] != anchor["sha256"]
        round_reserve = sum(round_cost(len(choice["matrix"]), 1 + extra_reference))
        reserve = round_reserve + FINAL_RESERVE_SECONDS
        if choice["family"] == "expert_isolation" and not (root / "replay/isolation/result.json").exists():
            reserve += ISOLATION_MINUTES * 60
        usage, _ = accounting(ledger(root))
        choice = choice | {"allocation_check": {"gpu_seconds_in_use_or_spent": usage.get("gpu_seconds", 0)
                                                + usage.get("reserved_gpu_seconds", 0),
                                                "cpu_seconds_in_use_or_spent": usage.get("cpu_seconds", 0)
                                                + usage.get("reserved_cpu_seconds", 0),
                                                "proposed_reservation_gpu_seconds": reserve}}
        bounds = choice["allocation_check"]
        cap = cycle["budget"]
        if (bounds["gpu_seconds_in_use_or_spent"] + reserve > cap["gpu_seconds"]
                or bounds["cpu_seconds_in_use_or_spent"] + reserve * 8 > cap["cpu_seconds"]):
            choice |= {"action": "close", "reason": "The complete matched round and final reserve exceed the cycle allocation"}
        freeze(receipt, choice)
        if choice["action"] == "register":
            if choice["family"] == "expert_isolation":
                isolation_replay(root, project, previous, trainer, round_reserve + FINAL_RESERVE_SECONDS)
            gc.collect()
            register(root, later, trainer, choice["parent"], choice["matrix"], choice)
    else:
        freeze(receipt, choice)
    if choice["action"] == "close":
        freeze(root / "rounds/closeout.json", choice)
    return choice


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("project", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("trainer", type=Path)
    p.add_argument("last", choices=("01", "02", "03"))
    args = p.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(decide(args.root, args.project, args.previous, args.trainer, args.last)))
