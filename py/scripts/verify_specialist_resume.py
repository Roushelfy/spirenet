"""Compare uninterrupted and restored PPO on the same real fixed rollout batches."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spire.actor import Actor, ActorConfig, JobList
from spire.evalpanel import load_panel
from spire.ipc import decode_segment, pack_segment
from spire.learner import FileWeightPublisher, Learner, lr_at
from spire.rewards import RoomIds
from spire.rollout import RolloutStore
from spire.tokenize import Tokenizer
from spire.train import acting_policy, build_net, load_config, load_vocab, make_hosts


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_learner(config, tokenizer, catalog, checkpoint, **load_options):
    ls = config.learner
    ppo = replace(config.ppo, micro_tokens=ls.micro_tokens) if ls.micro_tokens else config.ppo
    learner = Learner(build_net(config, tokenizer, catalog), tokenizer, ppo, device="cuda:0",
                      size_fn=lambda sample: tokenizer.config.bucket(sample.n_tokens),
                      fast=ls.fast, graphs=ls.cuda_graphs, compile_model=ls.compile,
                      acting_weights=ls.acting_weights, confident_keep=ls.confident_keep,
                      confident_tau=ls.confident_tau, confident_seed=config.seed,
                      confident_exempt_kinds=ls.confident_exempt_kinds,
                      confident_policy_only=ls.confident_policy_only,
                      confident_unbiased_mode=ls.confident_unbiased_mode,
                      mode_diagnostics=ls.mode_diagnostics)
    learner.load(checkpoint, **load_options)
    return learner


def record(config, tokenizer, catalog, learner, panel, output):
    assert not any((config.eval.enabled, config.ppo.kickstart.on, config.practice.enabled,
                    config.constructed.enabled, config.hard_case.on, config.random_ban.on,
                    config.ppo.plans.on, config.ppo.taste.on, config.ppo.critic is not None, config.ppo.advice))
    publisher = FileWeightPublisher(config.run_dir / "weights")
    publisher.publish(learner.acting_state_dict(), learner.version)
    policy = acting_policy(config, tokenizer, catalog, torch.device("cuda:0"), slot=0, incarnation=0)
    hosts = []
    episodes = []
    errors = []
    segments = []
    options = config.actor
    try:
        assert policy.wait_for_weights(60) and policy.version == learner.version
        hosts = make_hosts(config.hosts, min(8, len(panel.seeds)), seed=0,
                           log_dir=output / "host-logs", name="fixed-replay",
                           expected_hashes=(tokenizer.vocab.hash, 0 if catalog is None else catalog.hash))
        rollout = RolloutStore(segments.append, RoomIds.from_vocab(tokenizer.vocab), config=config.rollout,
                               rewards=replace(config.rewards, gamma=config.ppo.gae.gamma),
                               beh_temp=True, record_prog=config.ppo.shaping_fade_updates > 0
                               and config.ppo.shaping_end_scale != 1)
        actor = Actor(hosts, policy, tokenizer, JobList(panel.jobs(tokenizer.vocab)), ActorConfig(
            mode="train", max_batch=options.max_batch, max_wait_ms=options.max_wait_ms, min_group=options.min_group,
            max_inflight=options.max_inflight, reset_flags=options.reset_flags,
            max_episode_decisions=options.max_episode_decisions, pile_cap=options.pile_cap,
            pile_cap_exclude_exhaust=options.pile_cap_exclude_exhaust, yield_gil=True,
        ), store=rollout, on_episode=lambda item: episodes.append(item.as_dict()), on_error=errors.append,
                      advice=config.ppo.advice, catalog=catalog)
        counters = actor.run(max_seconds=560)
    finally:
        policy.close()
        for host in hosts:
            host.close()
    if errors or counters.episodes_ended != len(panel.seeds) or {ep["seed"] for ep in episodes} != set(panel.seeds):
        raise RuntimeError(f"fixed replay collection did not finish cleanly: {counters}, {len(errors)} errors")

    batches, current, n_rows = [], [], 0
    for segment in segments:
        current.append(segment)
        n_rows += len(segment)
        if n_rows >= config.learner.iteration_samples:
            batches.append(current)
            current, n_rows = [], 0
            if len(batches) == 3:
                break
    if len(batches) != 3:
        raise RuntimeError("real Host rollout produced fewer than three full update batches")
    metadata = []
    for i, batch in enumerate(batches):
        paths = []
        directory = output / "segments" / str(i)
        directory.mkdir(parents=True)
        for j, segment in enumerate(batch):
            path = directory / f"{j:04d}.bin"
            path.write_bytes(pack_segment(segment))
            paths.append(path)
        metadata.append({"segments": [{"path":str(path.relative_to(output)),"sha256":digest(path)} for path in paths],
                         "rows":sum(map(len,batch)),"acting_versions":[min(s.version_min for s in batch),
                                                                     max(int(s.policy_version.max()) for s in batch)]})
    (output / "collection.json").write_text(json.dumps(
        {"decisions":counters.decisions,"episodes":episodes,"batches":metadata},indent=2)+"\n")
    return load_batches(output)


def load_batches(directory: Path) -> list:
    saved = json.loads((directory / "collection.json").read_text())["batches"]
    result = []
    for batch in saved:
        segments = []
        for item in batch["segments"]:
            path = directory / item["path"]
            if digest(path) != item["sha256"]:
                raise ValueError(f"rollout fixture digest differs for {path}")
            segments.append(decode_segment(path.read_bytes()))
        assert sum(map(len, segments)) == batch["rows"]
        result.append(segments)
    return result


def require_equal(expected: Any, actual: Any, path: str) -> int:
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor), (path, type(actual))
        actual = actual.detach().to(expected.device)
        if not torch.equal(expected, actual):
            raise AssertionError(f"{path} differs (maximum absolute difference "
                                 f"{float((expected.float() - actual.float()).abs().max())})")
        return 1
    if isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(expected,actual,err_msg=path)
        return 1
    if isinstance(expected, dict):
        assert expected.keys()==actual.keys(),path
        return sum(require_equal(v,actual[k],f"{path}.{k}") for k,v in expected.items())
    if isinstance(expected, (tuple,list)):
        assert len(expected)==len(actual),path
        return sum(require_equal(v,w,f"{path}[{i}]") for i,(v,w) in enumerate(zip(expected,actual,strict=True)))
    if isinstance(expected, float) and math.isnan(expected):
        assert isinstance(actual, float) and math.isnan(actual), path
        return 0
    assert expected==actual,(path,expected,actual)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--member",required=True)
    parser.add_argument("--panel",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--reuse-segments", type=Path)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--mode-diagnostics", action="store_true")
    args = parser.parse_args()
    output = args.out.resolve()
    if output.is_relative_to(args.archive.resolve()):
        raise ValueError("write the fixed replay outside the original archive")
    output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(args.deterministic)
    torch.cuda.set_device(0)
    cfg = load_config(args.archive/"profile/resume-configs"/f"{args.member}.json")
    cfg = replace(cfg, run_root=str(output.parent), run_name=output.name,
                  learner=replace(cfg.learner, mode_diagnostics=args.mode_diagnostics))
    vocab, catalog = load_vocab(cfg)
    tok = Tokenizer(vocab,cfg.tokenizer)
    initial_dir = args.archive/"train"/args.member/"ckpt"
    initial = initial_dir/"midpoint.pt"
    assert digest(initial) == (initial_dir/"midpoint.SHA256").read_text().split()[0]
    panel = load_panel(args.panel)
    assert panel.lineups == ("IRONCLAD",) and panel.ascensions == (10,)
    if args.reuse_segments is None:
        collector = build_learner(cfg,tok,catalog,initial)
        batches = record(cfg,tok,catalog,collector,panel,output)
        del collector
    else:
        batches = load_batches(args.reuse_segments)
    learner = build_learner(cfg,tok,catalog,initial)
    checkpoint = output/"fixed-replay-midpoint.pt"
    observed = []
    for i, batch in enumerate(batches):
        observed.append(learner.update(batch))
        if i == 0:
            learner.save(checkpoint)
    expected = output/"fixed-replay-uninterrupted.pt"
    learner.save(expected)
    del learner

    resumed = build_learner(cfg,tok,catalog,checkpoint)
    saved = torch.load(checkpoint,weights_only=True,map_location="cpu")
    resumed_state = resumed.state()
    rates_reconstructed = []
    schedule_lr = lr_at(resumed.cfg, resumed.updates)
    for group, restored in zip(saved["optimizer"]["param_groups"], resumed_state["optimizer"]["param_groups"], strict=True):
        next_rate = float(schedule_lr * group.get("lr_mult", 1.0))
        assert restored["lr"] == next_rate
        rates_reconstructed.append({"previous_minibatch_lr":float(group["lr"]),"next_update_lr":next_rate})
        group["lr"] = next_rate
    restored_tensors = require_equal(saved, resumed_state, "before_first_resumed_update")
    print(f"Resume restored {restored_tensors} saved tensors and RNG state exactly before the next update.", flush=True)
    second = [resumed.update(batch) for batch in batches[1:]]
    restored = output/"fixed-replay-resumed.pt"
    resumed.save(restored)
    tensors = require_equal(torch.load(expected,weights_only=True,map_location="cpu"),
                            torch.load(restored,weights_only=True,map_location="cpu"), "restored_learner")
    costs = {"time_prep","time_train","samples_per_s","lag_s"}
    for i,(a,b) in enumerate(zip(observed[1:],second,strict=True),1):
        require_equal({k:v for k,v in a.items() if k not in costs},
                      {k:v for k,v in b.items() if k not in costs}, f"update_metrics[{i}]")
    if args.mode_diagnostics:
        rows = [entry["optimization_modes"] for entry in observed]
        (output/"optimization-modes.json").write_text(json.dumps(rows, indent=2)+"\n")
    summary = {"member":args.member,"initial_checkpoint":str(initial),"initial_sha256":digest(initial),
               "panel_sha256":digest(args.panel),"batch_sizes":[sum(map(len,batch)) for batch in batches],
               "fixture_directory":str(args.reuse_segments or output),
               "deterministic_cuda":args.deterministic,"before_update_tensors_restored":restored_tensors,
               "learning_rates_reconstructed_from_schedule":rates_reconstructed,
               "exact_checkpoint_tensors":tensors,"final_counters":resumed.state()["counters"],
               "early_stops":dict(Counter(bool(row["early_stop"]) for row in observed))}
    (output/"resume.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
