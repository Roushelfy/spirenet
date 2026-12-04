"""Check parent restores and the staged continuation on existing real-Host PPO batches."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
from pathlib import Path

import torch

from scripts.verify_specialist_resume import build_learner, load_batches, require_equal
from scripts.winrate_shards import atomic_json, digest
from spire.continuation import BOUNDARY, Branch, fork_rng
from spire.learner import lr_at
from spire.specialists import RoutedSpireNet
from spire.tokenize import Tokenizer
from spire.train import load_config, load_vocab

RESTORED = ("model", "ema", "optimizer", "counters", "ret_moments")


def buffer_state(learner, names) -> dict:
    return {
        part: {name: tensor.detach().cpu().clone() for name, tensor in net.named_buffers() if name in names}
        for part, net in (("online", learner.model), ("ema", learner.ema))
    }


def optimizer_parameter_ids(learner, state: dict) -> dict[str, int]:
    name_by_id = {id(param): name for name, param in learner.model.named_parameters()}
    return {
        name_by_id[id(parameter)]: index
        for live, saved in zip(learner.opt.param_groups, state["param_groups"], strict=True)
        for parameter, index in zip(live["params"], saved["params"], strict=True)
    }


def verify(fork_dir: Path, output: Path, fixtures: Path, suite: str) -> dict:
    arm = "A1-CONT" if suite == "A1" else "C-CONT"
    config = load_config(fork_dir / "configs" / f"{arm}-54001.json")
    branch = Branch.load(config.continuation, config.seed, config.combat_macro_experts)
    staged = (None if suite == "A1" else
              Branch.load(fork_dir / "branches/C-UNFREEZE10-54001.json", config.seed, True))
    parent_path = Path(branch.spec["parent"]["path"])
    if digest(parent_path) != branch.spec["parent"]["sha256"]:
        raise ValueError("Parent artifact changed before replay")
    parent = torch.load(parent_path, map_location="cpu", weights_only=True)
    assert "ema_steps" in parent["counters"]
    assert ("expert_ema_steps" in parent["counters"]) == (suite == "C")
    vocab, catalog = load_vocab(config)
    tokenizer = Tokenizer(vocab, config.tokenizer)
    batch, next_batch, *_ = load_batches(fixtures)
    report = {"suite": suite, "parent_sha256": branch.spec["parent"]["sha256"],
              "fixture_collection_sha256": digest(fixtures / "collection.json"),
              "fixture_rows": [sum(map(len, batch)), sum(map(len, next_batch))],
              "fixture_original_acting_versions": [min(seg.version_min for seg in group)
                                                  for group in (batch, next_batch)]}

    def make(path=parent_path):
        return build_learner(config, tokenizer, catalog, path)

    ordinary = make()
    assert isinstance(ordinary.model, RoutedSpireNet) == (suite == "C")
    restored = ordinary.state()
    saved_groups = parent["optimizer"]["param_groups"]
    restored_groups = restored["optimizer"]["param_groups"]
    rates = []
    for saved, actual in zip(saved_groups, restored_groups, strict=True):
        rate = lr_at(ordinary.cfg, ordinary.updates) * saved.get("lr_mult", 1.0)
        assert actual["lr"] == rate
        rates.append({"previous_minibatch_lr": saved["lr"], "next_update_lr": rate})
    expected_optimizer = parent["optimizer"] | {
        "param_groups": [saved | {"lr": rate["next_update_lr"]}
                         for saved, rate in zip(saved_groups, rates, strict=True)]
    }
    report["restored_learning_rates"] = [
        {key: float(value) for key, value in group.items()} for group in rates
    ]
    report["parent_exact_tensors"] = require_equal(expected_optimizer, restored["optimizer"], "optimizer") + sum(
        require_equal(parent[key], restored[key], key) for key in RESTORED if key != "optimizer"
    )
    del restored, expected_optimizer
    fork_rng(ordinary, branch.spec["streams"])
    ordinary.update(batch)
    native_path = output / "native-update.pt"
    ordinary.save(native_path)
    del ordinary
    gc.collect()

    control = make()
    branch.start(control, {}, fresh_parent=True, decisions=0, run_start=1)
    control_metrics = control.update(batch)
    native = torch.load(native_path, map_location="cpu", weights_only=True)
    actual = control.state()
    report["all_trainable_replay_exact_tensors"] = sum(
        require_equal(native[key], actual[key], key) for key in (*RESTORED, "rng")
    )
    assert control_metrics["optimization_modes"]["minibatches"]
    if suite == "A1":
        assert set(control_metrics["optimization_modes"]["partitions"]) == {"shared"}
        assert "experts" not in control_metrics
    del actual, native, control
    gc.collect()

    active_branch = staged or branch
    learner = make()
    active_branch.start(learner, {}, fresh_parent=True, decisions=0, run_start=1)
    optimizer_ids = optimizer_parameter_ids(learner, parent["optimizer"])
    parameter_stage = learner.parameter_stage
    frozen = parameter_stage.frozen_parameters if staged else frozenset()
    frozen_buffers = parameter_stage.frozen_ema_buffers if staged else frozenset()
    buffers_before = buffer_state(learner, frozen_buffers)
    if staged:
        assert frozen and frozen_buffers
        for expert in ("combat", "macro"):
            saved_adam = parent["optimizer"]["state"]
            assert any(name.startswith(f"experts.{expert}.") and optimizer_ids[name] in saved_adam
                       and torch.count_nonzero(saved_adam[optimizer_ids[name]]["exp_avg"]).item()
                       for name in frozen)
            assert any(name.startswith(f"experts.{expert}.")
                       and not torch.equal(parent["model"][name], parent["ema"][name]) for name in frozen)
    metrics = learner.update(batch)
    midpoint = learner.state()
    if staged:
        assert learner.parameter_stage is not None
        stage_metrics = metrics["optimization_modes"]["parameter_stage"]
        for expert in ("combat", "macro"):
            assert stage_metrics[f"{expert}_prefix"]["trainable_parameters"] == 0
            assert stage_metrics[f"{expert}_prefix"]["parameter_displacement_l2"] == 0
            assert stage_metrics[f"{expert}_suffix"]["parameter_displacement_l2"] > 0
            assert midpoint["counters"]["expert_ema_steps"][expert] > parent["counters"]["expert_ema_steps"][expert]
        for name in frozen:
            for key in ("model", "ema"):
                require_equal(parent[key][name], midpoint[key][name], f"frozen.{key}.{name}")
            index = optimizer_ids[name]
            require_equal(parent["optimizer"]["state"].get(index),
                          midpoint["optimizer"]["state"].get(index), f"frozen.adam.{name}")
        report["frozen_buffer_tensor_count"] = require_equal(
            buffers_before, buffer_state(learner, frozen_buffers), "frozen buffers",
        )
        report["frozen_parameters"] = dict(Counter(name.split(".")[1] for name in frozen))
        report["frozen_update"] = stage_metrics
    del midpoint, parent
    boundary = output / "boundary.pt"
    extra = {"continuation": active_branch.checkpoint(BOUNDARY, 0, 1, True)}
    learner.save(boundary, extra=extra)
    before_transition = learner.state()
    active_branch.start(learner, extra, fresh_parent=False, decisions=BOUNDARY, run_start=2)
    post_transition = learner.state()
    report["transition_exact_tensors"] = sum(
        require_equal(before_transition[key], post_transition[key], key) for key in (*RESTORED, "rng")
    )
    del before_transition, post_transition
    resumed_in_place_metrics = learner.update(next_batch)
    if staged:
        for expert in ("combat", "macro"):
            stage = resumed_in_place_metrics["optimization_modes"]["parameter_stage"][f"{expert}_prefix"]
            assert stage["trainable_parameters"] > 0 and stage["parameter_displacement_l2"] > 0
    uninterrupted = output / "uninterrupted.pt"
    learner.save(uninterrupted)
    del learner
    gc.collect()

    resumed = make(boundary)
    checkpoint = torch.load(boundary, map_location="cpu", weights_only=True)
    active_branch.start(resumed, checkpoint["extra"], fresh_parent=False, decisions=BOUNDARY, run_start=2)
    require_equal(checkpoint["rng"], resumed.state()["rng"], "restored branch RNG before update")
    del checkpoint
    resumed.update(next_batch)
    expected = torch.load(uninterrupted, map_location="cpu", weights_only=True)
    observed = resumed.state()
    report["resume_exact_tensors"] = sum(
        require_equal(expected[key], observed[key], key) for key in (*RESTORED, "rng")
    )
    report["passed"] = True
    assert digest(parent_path) == branch.spec["parent"]["sha256"]
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("A1", "C"))
    parser.add_argument("root", type=Path)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    result = verify(args.root, args.output, args.fixtures, args.suite)
    atomic_json(args.output / "result.json", result)


if __name__ == "__main__":
    main()
