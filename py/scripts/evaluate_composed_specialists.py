"""Evaluate a frozen combat/macro composition with the formal policy-only contract."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import torch

from spire.actor import TorchPolicy
from spire.evalpanel import evaluate, load_panel, load_policy_net
from spire.host import real_host_spec
from spire.specialists import RoutedSpireNet, SharedHeadSpireNet
from spire.train import HostSection, make_hosts


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_component(path: Path, expected: str, role: str, spec):
    observed = digest(path)
    if observed != expected:
        raise ValueError(f"{path} checksum differs from the frozen composition")
    net, tokenizer, version, extra = load_policy_net(path, device="cuda:0", weights="ema",
                                                      vocab_path=spec.vocab, catalog_path=spec.catalog)
    if extra.get("actor_reset_flags", 15131) != 15131 or isinstance(net, SharedHeadSpireNet):
        raise ValueError(f"{path} is incompatible with the composition contract")
    if isinstance(net, RoutedSpireNet):
        component = net.experts[role]
        architecture = "independent_experts"
    else:
        component = net
        architecture = "single_model"
    return component, tokenizer, extra, {
        "checkpoint":str(path.resolve()),"sha256":observed,"version":version,
        "weight_type":"ema","architecture":architecture,"mode":role,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--panel-sha256", required=True)
    parser.add_argument("--combat", required=True, type=Path)
    parser.add_argument("--combat-sha256", required=True)
    parser.add_argument("--macro", required=True, type=Path)
    parser.add_argument("--macro-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--envs", type=int, default=64)
    parser.add_argument("--time-limit", type=int, default=1500)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    if digest(args.panel) != args.panel_sha256:
        raise ValueError("evaluation panel differs from the preregistered digest")
    panel = load_panel(args.panel)
    if panel.lineups != ("IRONCLAD",) or panel.ascensions != (10,) or len(set(panel.seeds)) != len(panel.seeds):
        raise ValueError("expected distinct Ironclad A10 seeds")
    config = "configs/hosts/linux.toml"
    spec = real_host_spec(config)
    combat, tok, a_extra, a = load_component(args.combat, args.combat_sha256, "combat", spec)
    macro, other, b_extra, b = load_component(args.macro, args.macro_sha256, "macro", spec)
    if tok.config != other.config or tok.config.rules_mode != "free" or not tok.config.commit_select:
        raise ValueError("tokenizer or player-visible rule contracts differ")
    hashes = (a_extra["vocab_hash"], a_extra["catalog_hash"])
    if hashes != (b_extra["vocab_hash"], b_extra["catalog_hash"]):
        raise ValueError("composition vocabulary and catalog differ")
    net = RoutedSpireNet(combat, macro).eval()
    tok.config = replace(tok.config, removal_ratings="configs/removal-ratings.json")
    components = {"combat":a,"macro":b}
    fingerprint = hashlib.sha256(json.dumps(components, sort_keys=True).encode()).hexdigest()
    policy = TorchPolicy(net, tok, mode="greedy", use_graphs=False, version=0)
    hosts = make_hosts(HostSection(real=True, real_config=config, step_timeout=60),
                       min(args.envs,len(panel.seeds)), seed=0, log_dir=args.out/"host-logs",
                       name="compose", expected_hashes=hashes)
    try:
        result, path = evaluate(
            panel, policy, tok, hosts, tag="result", out_dir=args.out, reset_flags=15131,
            policy_info={"checkpoint":fingerprint,"components":components,
                         "panel_sha256":args.panel_sha256,"weights":"ema","device":"cuda:0","reset_flags":15131,
                         "inference":"greedy_eager","vocab_hash":hashes[0],"catalog_hash":hashes[1]},
            max_batch=args.envs, max_episode_decisions=30000, round_budget_s=args.time_limit,
        )
    finally:
        policy.close()
        for host in hosts:
            host.close()
    seen = [row["seed"] for row in result.episodes]
    if result.partial or len(seen) != len(panel.seeds) or set(seen) != set(panel.seeds):
        raise RuntimeError(f"incomplete or mispaired composed results in {path}")
    print(f"{path} games={len(seen)} decisions={result.decisions} seconds={result.seconds:.2f}")


if __name__ == "__main__":
    main()
