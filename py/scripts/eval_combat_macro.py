"""Run one independently retryable shard of the Ironclad comparison panel."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
from pathlib import Path

import torch

from spire.actor import TorchPolicy
from spire.evalpanel import evaluate, load_panel, load_policy_net
from spire.host import real_host_spec
from spire.train import HostSection, make_hosts


def verify_digest(path: Path, expected: str | None) -> str:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if expected is not None and actual != expected:
        raise ValueError(f"{path} differs from its registered SHA-256")
    return actual


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--checkpoint-sha256")
    ap.add_argument("--panel-sha256")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int)
    ap.add_argument("--envs", type=int, default=48)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--time-limit", type=float, default=3600)
    args = ap.parse_args()

    checkpoint_digest = verify_digest(args.checkpoint, args.checkpoint_sha256)
    panel_digest = verify_digest(args.panel, args.panel_sha256)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats()
    panel = load_panel(args.panel)
    expected = panel.seeds[args.start : args.stop]
    if not expected or len(expected) != len(set(expected)) or panel.lineups != ("IRONCLAD",) or panel.ascensions != (10,):
        raise ValueError("expected distinct Ironclad A10 seeds in the requested shard")
    panel = replace(panel, seeds=expected)
    host_config = "configs/hosts/linux.toml"
    spec = real_host_spec(host_config)
    net, tok, version, extra = load_policy_net(args.checkpoint, device=args.device,
                                               vocab_path=spec.vocab, catalog_path=spec.catalog)
    if tok.config.rules_mode != "free" or not tok.config.commit_select or not tok.config.removal_rule:
        raise ValueError("checkpoint rules and selection settings differ from the experiment protocol")
    flags = extra.get("actor_reset_flags", 15131)
    if flags != 15131:
        raise ValueError(f"checkpoint expects RESET flags {flags}, expected 15131")
    tok.config = replace(tok.config, removal_ratings="configs/removal-ratings.json")
    policy = TorchPolicy(net, tok, mode="greedy", use_graphs=False, version=version)
    hosts = make_hosts(HostSection(real=True, real_config=host_config, step_timeout=60),
                       min(args.envs, len(expected)), seed=0, log_dir=args.out / "host-logs", name="eval",
                       expected_hashes=(extra["vocab_hash"], extra["catalog_hash"]))
    try:
        result, path = evaluate(panel, policy, tok, hosts, tag="result", out_dir=args.out, reset_flags=flags,
                                policy_info={"checkpoint": str(args.checkpoint), "version": version,
                                             "checkpoint_sha256": checkpoint_digest,
                                             "panel_sha256": panel_digest,
                                             "range": [args.start, args.start+len(expected)],
                                             "weights": "ema", "device": args.device, "reset_flags": flags,
                                             "inference": "greedy_eager", "hosts": min(args.envs, len(expected)),
                                             "vocab_hash": extra["vocab_hash"], "catalog_hash": extra["catalog_hash"],
                                             "max_episode_decisions": 30000, "round_budget_s": args.time_limit},
                                max_batch=args.envs, max_episode_decisions=30000, round_budget_s=args.time_limit)
    finally:
        policy.close()
        for host in hosts:
            host.close()
    seen = [episode["seed"] for episode in result.episodes]
    if result.partial or len(seen) != len(expected) or set(seen) != set(expected):
        raise RuntimeError(f"incomplete or mispaired results in {path}")
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0
    print(f"{path} games={len(seen)} decisions={result.decisions} seconds={result.seconds:.2f} peak_gpu_mb={peak:.1f}")


if __name__ == "__main__":
    main()
