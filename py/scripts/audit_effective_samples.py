"""Reconcile archived actor and learner sample ledgers by training phase."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def sum_fields(rows: list[dict]) -> Counter:
    total: Counter = Counter()
    for row in rows:
        total.update(row)
    return total


def summarize_phase(rows: list[dict], start_decisions: int) -> dict:
    actor = [entry for entry in rows if entry["kind"] == "train"]
    learner = [entry for entry in rows if entry["kind"] == "learner"]
    rollout = sum_fields([entry["rollout"] for entry in actor])
    decisions = actor[-1]["decisions"] - start_decisions
    added, released, dropped = (rollout[key] for key in ("steps_added", "steps_released", "steps_dropped"))
    pending_at_stop = added - released - dropped
    if decisions != added or pending_at_stop != 0:
        raise ValueError(f"rollout ledger does not close: {(decisions, added, released, dropped)}")

    final = learner[-1]
    ring = final["ring"]
    remaining = ring["put_samples"] - ring["taken_samples"] - ring["evicted_samples"] - ring["stale_dropped_samples"]
    taken = sum(entry["samples"] for entry in learner)
    if remaining != final["ring_samples"] or taken != ring["taken_samples"]:
        raise ValueError(f"last learner ring snapshot does not close: {ring}")
    released_after_snapshot = released - ring["put_samples"]
    if released_after_snapshot < 0 or (rows[-1]["reason"] == "max_env_decisions"
                                       and (remaining != 0 or released_after_snapshot != 0)):
        raise ValueError("exact-budget drain leaves an unexplained rollout/ring discrepancy")

    modes = {mode: sum_fields([entry["mode_samples"][mode] for entry in learner]) for mode in ("combat", "macro")}
    if sum(row["collected"] for row in modes.values()) != taken:
        raise ValueError("per-mode input rows do not match the ring")
    return {
        "stop_reason": rows[-1]["reason"], "decisions": decisions,
        "rollout_added": added, "rollout_released": released, "rollout_unpublished_dropped": dropped,
        "rollout_pending_at_stop": pending_at_stop,
        "last_learner_ring": ring, "remaining_at_snapshot": remaining,
        "released_after_last_snapshot": released_after_snapshot,
        "released_not_consumed": released - taken,
        "learner_updates": len(learner), "early_stop_updates": sum(bool(row["early_stop"]) for row in learner),
        "learner_input_by_mode": modes,
        "final_expert_metrics": final.get("experts"),
        "last_actor": {k:actor[-1].get(k) for k in ("decisions_by_origin", "transport", "transfer_dropped")},
    }


def audit(archive: Path) -> dict:
    runs = {}
    for run in sorted(path for path in (archive / "train").iterdir() if path.is_dir()):
        rows = read_rows(run / "metrics.jsonl")
        phases = []
        offset, decisions = 0, 0
        for end, entry in enumerate(rows):
            if entry.get("what") != "stop":
                continue
            phase = summarize_phase(rows[offset:end+1], decisions)
            phases.append(phase)
            offset = end + 1
            decisions += phase["decisions"]
        state = json.loads((run/"train_state.json").read_text())
        taken = sum(row["last_learner_ring"]["taken_samples"] for row in phases)
        if decisions != state["decisions"] or taken != state["samples_seen"]:
            raise ValueError(f"cumulative learner or actor ledger differs for {run}")
        runs[run.name] = phases
    return {
        "archive": str(archive), "runs": runs,
        "scope": "Rollout periods were summed within each of the three process lifetimes. Ring stats use the final learner snapshot of each lifetime.",
        "pause_accounting": "The controlled stop ended before the exact-budget drain. Rows queued at the last learner snapshot and rows released later are both retained as unconsumed. The archive does not split any subsequent ring eviction from discard at shutdown.",
        "limits": "Archived mode counts report input or confidence-eligible rows. Exact unique policy/value/aux backward rows and exposures require new learner instrumentation.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    archive, output = args.archive.resolve(), args.out.resolve()
    if output.is_relative_to(archive):
        raise ValueError("write the audit outside the original archive")
    result = audit(archive)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result,indent=2) + "\n")
    all_phases = [phase for phases in result["runs"].values() for phase in phases]
    print(f"Reconciled {len(all_phases)} process lifetimes across {len(result['runs'])} training runs.")


if __name__ == "__main__":
    main()
