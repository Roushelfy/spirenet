"""Exercise C stabilization forks and optimizer invariants on prior real Host batches."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import gc
from pathlib import Path

import torch

from scripts.verify_continuation_replay import buffer_state, optimizer_parameter_ids
from scripts.verify_specialist_resume import build_learner, load_batches, require_equal
from scripts.winrate_fixed_pair import freeze, reference
from scripts.winrate_shards import digest, read
from spire.continuation import Branch, EXPERTS, MILESTONES, ROUND_PROTOCOL, object_sha256, stream_seeds
from spire.learner import lr_at
from spire.tokenize import Tokenizer
from spire.train import load_config, load_vocab

STATE_KEYS = ("model", "ema", "optimizer", "counters", "ret_moments", "rng")


def schedule(prefix: str, unfreeze: int = 0) -> dict:
    events = [{"local_start": 0, "part": prefix}]
    if unfreeze:
        events.append({"local_start": unfreeze, "part": "all"})
    return {expert: events for expert in EXPERTS}


def spec(config, parent: dict, manifest: str, *, name: str, rate: float, stages: dict) -> dict:
    return {
        "mode": ROUND_PROTOCOL, "arm": name, "role": "candidate", "architecture": "combat_macro",
        "seed": config.seed, "streams": stream_seeds(config.seed), "stops": list(MILESTONES),
        "screen_stops": list(MILESTONES[1:]), "base_lr": rate, "schedules": stages,
        "parameter_manifest_sha256": manifest, "parent": parent,
        "source_commit": "fixed_real_replay", "config_sha256": object_sha256(config.ppo.to_dict()),
    }


def frozen_equal(before, after, ids, names) -> dict:
    counts = Counter()
    for name in names:
        for key in ("model", "ema"):
            counts[key] += require_equal(before[key][name], after[key][name], f"{key}.{name}")
        index = ids[name]
        counts["adam"] += require_equal(before["optimizer"]["state"].get(index),
                                        after["optimizer"]["state"].get(index), f"adam.{name}")
    return dict(counts)


def require_resume_rates(learner, cfg, saved):
    groups = learner.state()["optimizer"]["param_groups"]
    for group, old in zip(groups, saved["optimizer"]["param_groups"], strict=True):
        assert group["params"] == old["params"]
        assert group["lr"] == learner._group_lr(lr_at(cfg, learner.updates), group)


def run(root: Path, previous: Path, output: Path) -> dict:
    refs = read(root / "references.json")
    c = refs["anchor"]
    parent_path = Path(c["path"])
    assert digest(parent_path) == c["sha256"]
    config = replace(load_config(c["training_config"]["path"]), seed=54001)
    vocab, catalog = load_vocab(config)
    tokenizer = Tokenizer(vocab, config.tokenizer)
    u = previous / "continuation"
    legacy = Branch.load(u / "branches/C-UNFREEZE10-54001.json", config.seed, True)
    fixture_entry = read(u / "protocol.json")["replay"]["C"]
    fixture = Path(fixture_entry["path"])
    assert digest(fixture) == fixture_entry["sha256"]
    batches = load_batches(fixture.parent)
    output.mkdir(parents=True, exist_ok=True)
    before = torch.load(parent_path, map_location="cpu", weights_only=True)
    settings = {"path": str(parent_path), "sha256": c["sha256"], "base_lr": config.ppo.lr,
                "lineage_decisions": 1000000, "counters": c["counters"],
                "receipt": reference(parent_path.with_suffix(".json")),
                "continuation_metadata_sha256": object_sha256(before["extra"].get("continuation"))}
    manifest = c["manifest_sha256"]

    def registered(name: str, document: dict):
        path = output / f"{name}.json"
        freeze(path, document)
        return Branch.load(path, config.seed, True)

    def make(cfg, path, branch=None, *, fresh=True):
        options = {} if branch is None else {"registered_base_lr": branch.registered_base_lr(fresh)}
        return build_learner(cfg, tokenizer, catalog, path, **options)

    def save_and_restore(learner, branch, checkpoint, origin, local, run_start):
        extra = before["extra"] | {"continuation": branch.checkpoint(local, origin, run_start, True)}
        learner.save(checkpoint, extra=extra)
        return extra

    opt_control = registered("ordinary-control", spec(config, settings, manifest, name="C-UNFREEZE10",
                                                       rate=config.ppo.lr, stages=schedule("suffix_only", 100000)))
    ordinary = make(config, parent_path)
    legacy.start(ordinary, before["extra"], fresh_parent=True, decisions=0, run_start=1)
    ordinary.update(batches[0])
    old_checkpoint = output / "old-update.pt"
    ordinary.save(old_checkpoint)
    del ordinary
    gc.collect()

    control = make(config, parent_path, opt_control)
    opt_control.start(control, before["extra"], fresh_parent=True, decisions=0, run_start=1)
    control.update(batches[0])
    state = torch.load(old_checkpoint, map_location="cpu", weights_only=True)
    parity = sum(require_equal(state[key], control.state()[key], key) for key in STATE_KEYS)
    del state, control
    gc.collect()

    suffix = registered("suffix-only", spec(config, settings, manifest, name="C-SUFFIX100",
                                           rate=config.ppo.lr, stages=schedule("suffix_only")))
    learner = make(config, parent_path, suffix)
    suffix.start(learner, before["extra"], fresh_parent=True, decisions=0, run_start=1)
    frozen = learner.parameter_stage.frozen_parameters
    buffers = learner.parameter_stage.frozen_ema_buffers
    original_buffers = buffer_state(learner, buffers)
    ids = optimizer_parameter_ids(learner, before["optimizer"])
    clocks = learner.expert_ema_steps.copy()
    by_stop = {}
    origin = 0
    for i, stop in enumerate(MILESTONES, 1):
        metrics = learner.update(batches[(i - 1) % len(batches)])
        observation = learner.state()
        checks = frozen_equal(before, observation, ids, frozen)
        checks["buffers"] = require_equal(original_buffers, buffer_state(learner, buffers), "buffers")
        assert all(learner.expert_ema_steps[expert] > clocks[expert] for expert in EXPERTS)
        for expert in EXPERTS:
            assert metrics["optimization_modes"]["parameter_stage"][f"{expert}_suffix"]["parameter_displacement_l2"] > 0
        clocks = learner.expert_ema_steps.copy()
        checkpoint = output / f"suffix-{stop}.pt"
        extra = save_and_restore(learner, suffix, checkpoint, origin, stop, i)
        assert extra["continuation"]["stage_this_start"] == "suffix_only"
        if stop == MILESTONES[-1]:
            assert extra["continuation"]["stage_for_next_update"] is None
            assert not extra["continuation"]["boundary_transition"]
        else:
            del observation, learner
            gc.collect()
            learner = make(config, checkpoint, suffix, fresh=False)
            suffix.start(learner, extra, fresh_parent=False, decisions=stop, run_start=i + 1)
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            checks["restored_rng_tensors"] = require_equal(saved["rng"], learner.state()["rng"], "same-fork RNG")
            require_resume_rates(learner, learner.cfg, saved)
            del saved
        by_stop[str(stop)] = checks
        origin = stop
    del observation, learner
    gc.collect()

    descendant = u / "train/C-UNFREEZE10-54001/ckpt/d500k.pt"
    descendant_receipt = descendant.with_name("d500k-continuation.json")
    metadata = read(descendant_receipt)
    assert digest(descendant) == metadata["checkpoint"]["sha256"]
    prior = torch.load(descendant, map_location="cpu", weights_only=True)
    high = 7.5e-6
    low = 3.75e-6
    low_cfg = replace(config, ppo=replace(config.ppo, lr=low))
    source = {"path": str(descendant), "sha256": metadata["checkpoint"]["sha256"], "base_lr": high,
              "lineage_decisions": metadata["continuation"]["lineage_decisions"],
              "counters": metadata["counters"], "receipt": reference(descendant_receipt),
              "continuation_metadata_sha256": object_sha256(prior["extra"]["continuation"])}
    lr_branch = registered("descendant-lr50", spec(low_cfg, source, manifest, name="C-UNFREEZE10-LR50",
                                                    rate=low, stages=schedule("suffix_only", 100000)))
    assert lr_branch.load_checkpoint(descendant, 0)
    learner = make(low_cfg, descendant, lr_branch)
    observed = learner.state()
    restored = sum(require_equal(prior[key], observed[key], key)
                   for key in ("model", "ema", "counters", "ret_moments", "rng"))
    restored += require_equal(prior["optimizer"]["state"], observed["optimizer"]["state"], "exact Adam moments")
    require_resume_rates(learner, learner.cfg, prior)
    lr_branch.start(learner, prior["extra"], fresh_parent=True, decisions=0, run_start=1)
    assert observed["rng"]["numpy"] != learner.state()["rng"]["numpy"]
    learner.update(batches[0])
    target = output / "descendant-lr50-save.pt"
    extra = prior["extra"] | {"continuation": lr_branch.checkpoint(100000, 0, 1, True)}
    assert extra["continuation"]["lineage_decisions"] == 1600000
    learner.save(target, extra=extra)
    del prior, observed, learner
    gc.collect()
    learner = make(low_cfg, target, lr_branch, fresh=False)
    saved = torch.load(target, map_location="cpu", weights_only=True)
    lr_branch.start(learner, extra, fresh_parent=False, decisions=100000, run_start=2)
    assert learner.cfg.lr == low
    require_resume_rates(learner, learner.cfg, saved)
    require_equal(saved["rng"], learner.state()["rng"], "descendant same-fork RNG")
    learner.update(batches[1])
    return {"passed": True, "fixture": reference(fixture), "parent": reference(parent_path),
            "old_new_control_parity_tensors": parity, "permanent_suffix_invariance": by_stop,
            "descendant_parent": reference(descendant), "true_descendant_lineage": 1500000,
            "lr_restore_tensors": restored, "absolute_lr": low, "restored_lr": learner.cfg.lr,
            "mode_only_isolation_verified": False, "new_rollout_games": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    result = run(args.root, args.previous, args.output)
    freeze(args.output / "result.json", result)
    print(result["old_new_control_parity_tensors"])
