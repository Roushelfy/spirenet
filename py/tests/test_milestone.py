"""Milestone checkpoints are due when the update count has crossed a multiple, not only when it equals one."""
from __future__ import annotations

import json

import pytest
import torch

from scripts.verify_winrate_milestone import verify
from scripts.winrate_development import verified_milestone
from spire.train import milestone_index


def test_milestone_index_counts_crossed_boundaries() -> None:
    assert [milestone_index(u, 500) for u in (0, 1, 499, 500, 501, 999, 1000, 1788)] == [0, 0, 0, 1, 1, 1, 2, 3]
    assert milestone_index(12345, 0) == 0  # off


def test_timed_saves_keep_one_milestone_per_crossing() -> None:
    # the learner saves every 10 minutes, about 73 updates apart: a save lands on an exact multiple almost never
    last, kept = milestone_index(818, 500), []
    for updates in range(818, 2400, 73):
        if milestone_index(updates, 500) > last:
            last = milestone_index(updates, 500)
            kept.append(updates)
    assert kept == [1037, 1548, 2059]
    assert not any(u % 500 == 0 for u in range(818, 2400, 73))  # the old rule would have kept none of them


def test_continuation_milestone_counts_only_updates_in_this_run(tmp_path) -> None:
    run = tmp_path / "train" / "C-T05-53001"
    checkpoint = run / "ckpt" / "latest.pt"
    checkpoint.parent.mkdir(parents=True)
    counters = {"version": 177, "updates": 177, "samples_seen": 100}
    torch.save({"counters": counters, "model": {}, "ema": {}}, checkpoint)
    (run / "train_state.json").write_text(json.dumps({"decisions": 32768, **counters}))
    events = [
        {"kind": "learner", "updates": 176, "optimization_modes": {"partitions": {}}},
        {"kind": "learner", "updates": 177, "optimization_modes": {"partitions": {}}},
        {"kind": "checkpoint", "reason": "final", "version": 177},
        {"kind": "event", "what": "stop", "reason": "max_env_decisions"},
    ]
    (run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events))

    with pytest.raises(ValueError, match="incomplete updates"):
        verify(run, "probe", 32768, freeze=True, initial_updates=174)
    receipt = verify(run, "probe", 32768, freeze=True, initial_updates=175)
    assert receipt["learner_update_rows"] == receipt["mode_diagnostic_updates"] == 2
    assert verify(run, "probe", 32768, freeze=False, initial_updates=175) == receipt

    recipe = {"id": "C-T05", "inference_cost_class": 1}
    milestone = {"id": "probe", "decisions": 32768, "initial_updates": 175}
    frozen = verified_milestone(tmp_path, recipe, 53001, milestone)
    assert frozen["updates"] == 177
    with pytest.raises(ValueError, match="inconsistent receipts"):
        verified_milestone(tmp_path, recipe, 53001, {**milestone, "initial_updates": 174})
