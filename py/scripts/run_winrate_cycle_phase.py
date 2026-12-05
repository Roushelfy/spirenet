"""Advance registered C-cycle phases within the shared Slurm quota."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import sleep

import torch

from scripts.audit_winrate_cycle_round import audit, curves
from scripts.winrate_cycle_evaluation import FINAL_RESERVE_SECONDS
from scripts.winrate_cycle_final import final_grid, final_result
from scripts.winrate_cycle_round import advance_training, round_grid, select, summarize
from scripts.winrate_cycle_slurm import advance_evaluation
from scripts.winrate_shards import read


def wait_for(update) -> None:
    previous = None
    while True:
        state = update()
        summary = (state["stage"], state["completed"], state["total"], state["active"], state["pending"],
                   state["retry_waiting"])
        if summary != previous or state["submission"]:
            job = f' submitted {state["submission"]["job"]}' if state["submission"] else ""
            print(f"{summary[0]} {summary[1]}/{summary[2]} finished, {summary[3]} active, "
                  f"{summary[4]} pending, {summary[5]} awaiting retry{job}", flush=True)
            previous = summary
        if state["completed"] == state["total"]:
            return
        sleep(30)


def round_phase(root: Path, project: Path, number: str) -> None:
    folder = root / "rounds" / number
    if (folder / "decision.json").exists():
        print(read(folder / "decision.json")["working_parent"]["id"], flush=True)
        return
    wait_for(lambda: advance_training(root, project, number))
    audit_path = folder / "training-audit.json"
    if not audit_path.exists():
        print("Training audit", audit(root, number)["usage"], flush=True)
    screen_path = folder / "screening/grid.json"
    ranking_path = folder / "ranking/grid.json"
    if not screen_path.exists():
        round_grid(root, number, "screening")
    screen = read(screen_path)
    plan = read(folder / "protocol.json")
    ranking_reserve = plan["compute"]["evaluation_gpu_seconds"] - screen["compute"]["gpu_seconds"]
    wait_for(lambda: advance_evaluation(root, project, screen_path,
                                       reserve_after=ranking_reserve + FINAL_RESERVE_SECONDS))
    select(root, number)
    curves(root, number)
    if not ranking_path.exists():
        round_grid(root, number, "ranking")
    wait_for(lambda: advance_evaluation(root, project, ranking_path, reserve_after=FINAL_RESERVE_SECONDS))
    result = summarize(root, number)
    print("Working parent", result["working_parent"]["id"], "Round nominee", result["round_nominee"]["id"], flush=True)


def evaluate_finals(root: Path, project: Path) -> None:
    path = root / "nomination/grid.json"
    nomination_reserve = read(path)["compute"]["gpu_seconds"]
    wait_for(lambda: advance_evaluation(root, project, path, reserve_after=FINAL_RESERVE_SECONDS - nomination_reserve))
    result = final_grid(root)
    print(result["state"], flush=True)
    if result["state"] == "registered":
        path = root / "confirmation/grid.json"
        wait_for(lambda: advance_evaluation(root, project, path, reserve_after=0))
        print(final_result(root)["decision"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("project", type=Path)
    p.add_argument("phase", choices=("01", "02", "03", "finals"))
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.phase == "finals":
        evaluate_finals(args.root, args.project)
    else:
        round_phase(args.root, args.project, args.phase)
