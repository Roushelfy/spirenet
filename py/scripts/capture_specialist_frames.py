"""Archive public Host frames and the actual tokenized inputs from S49 decisions."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from spire.actor import TorchPolicy
from spire.evalpanel import evaluate, load_panel, load_policy_net
from spire.host import real_host_spec
from spire.schema import ActionCol, G, Kind, Table, Verb
from spire.tokenize import CYCLE_BAN_SLOTS, Ent, SampleBlock
from spire.train import HostSection, make_hosts


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class CapturePolicy(TorchPolicy):
    def __init__(self, net, tokenizer, version: int) -> None:
        super().__init__(net, tokenizer, version=version, mode="greedy", use_graphs=False)
        self.samples = []
        self.batch_sizes = []

    def launch_encoded(self, enc, lo, hi, n_actions, **kwargs):
        self.samples.extend(enc.sample(row) for row in range(lo, hi))
        self.batch_sizes.append(hi - lo)
        return super().launch_encoded(enc, lo, hi, n_actions, **kwargs)


def capture(args) -> None:
    torch.set_num_threads(2)
    spec_path = "configs/hosts/linux.toml"
    spec = real_host_spec(spec_path)
    network, tokenizer, version, extra = load_policy_net(
        args.checkpoint, device=args.device, vocab_path=spec.vocab, catalog_path=spec.catalog
    )
    tokenizer.config = replace(tokenizer.config, removal_ratings="configs/removal-ratings.json")
    if not tokenizer.config.cycle_ban or tokenizer.config.rules_mode != "free":
        raise ValueError("capture requires the formal comparison tokenizer contract")
    panel = load_panel(args.panel)
    if panel.lineups != ("IRONCLAD",) or panel.ascensions != (10,):
        raise ValueError("capture requires standard Ironclad A10")
    args.out.mkdir(parents=True, exist_ok=True)
    policy = CapturePolicy(network, tokenizer, version)
    hosts = make_hosts(
        HostSection(real=True, real_config=spec_path, step_timeout=60), min(args.hosts, len(panel.seeds)),
        seed=0, log_dir=args.out / "host-logs", name="parity",
        expected_hashes=(extra["vocab_hash"], extra["catalog_hash"]),
    )
    scope = {}
    preceding = {}
    trace = []
    contexts = Counter()

    def on_job(env, job):
        scope[env] = None if job is None else job.seed
        preceding.pop(env, None)

    def on_decision(env, frame, action):
        g = frame.gvals
        mode = bool(g[G.IN_COMBAT])
        kind = Kind(g[G.KIND]).name
        room = tokenizer.vocab.name("enum:RoomType", g[G.ROOM_TYPE])
        actions = frame.table(Table.ACTIONS)
        prev = preceding.get(env)
        contexts[f"{'combat' if mode else 'macro'}:{kind}"] += 1
        contexts[f"act:{g[G.ACT_INDEX]}"] += 1
        if prev is not None:
            if prev["combat"] != mode:
                contexts["combat_entry" if mode else "combat_exit"] += 1
                if mode and (prev["kind"] == "EVENT" or "event" in room.lower()):
                    contexts["event_combat_entry"] += 1
            if prev["act"] != g[G.ACT_INDEX]:
                contexts["act_transition"] += 1
            if kind == prev["kind"] == "CARD_SELECT" and g[G.PROMPT_KEY] != prev["prompt"]:
                contexts["card_select_prompt_transition"] += 1
        if mode and "boss" in room.lower():
            contexts["boss_combat"] += 1
        if any(verb == Verb.USE_POTION and target >= 0
               for verb, target in actions[:, [ActionCol.VERB, ActionCol.TGT_ROW]]):
            contexts["targeted_potion_available"] += 1
        info = {
            "raw_frame_sha256": hashlib.sha256(frame.payload).hexdigest(), "seed": scope[env], "env": env,
            "episode_id": frame.episode_id, "step_id": frame.step_id, "action": int(action),
            "combat": mode, "kind": kind, "room": room, "act": g[G.ACT_INDEX],
            "floor": g[G.TOTAL_FLOOR], "prompt": g[G.PROMPT_KEY],
            "action_verbs": actions[:, ActionCol.VERB].tolist(),
        }
        preceding[env] = info
        trace.append(info)

    try:
        result, _ = evaluate(
            panel, policy, tokenizer, hosts, tag="capture", out_dir=args.out, reset_flags=15131,
            policy_info={"checkpoint": str(args.checkpoint), "checkpoint_sha256": sha(args.checkpoint),
                         "version": version, "weights": "ema", "reset_flags": 15131},
            max_batch=args.hosts, max_episode_decisions=30_000, round_budget_s=args.seconds,
            on_decision=on_decision, on_job=on_job,
        )
    finally:
        policy.close()
        for host in hosts:
            host.close()

    if len(trace) != len(policy.samples) or len(trace) < 1000:
        raise ValueError(f"unexpected capture alignment or coverage: {len(trace)} frames, {len(policy.samples)} inputs")
    mode_slot = tokenizer.layout.slot(Ent.GLOBAL, G.IN_COMBAT)
    kind_slot = tokenizer.layout.slot(Ent.GLOBAL, G.KIND)
    floor_slot = tokenizer.layout.slot(Ent.GLOBAL, G.TOTAL_FLOOR)
    verb_slot = tokenizer.layout.slot(Ent.ACTION, ActionCol.VERB)
    for index, (record, sample) in enumerate(zip(trace, policy.samples, strict=True)):
        actual = (bool(sample.raw[0, mode_slot]), Kind(int(sample.raw[0, kind_slot])).name, int(sample.raw[0, floor_slot]))
        expected = (record["combat"], record["kind"], record["floor"])
        verbs = [] if not sample.n_actions else sample.raw[-sample.n_actions:, verb_slot].tolist()
        if actual != expected or verbs != record["action_verbs"]:
            raise ValueError(f"frame/input mapping differs at row {index}: {expected} versus {actual}")
        h = hashlib.sha256()
        for array in (sample.types, sample.raw, sample.rel, sample.edges, sample.cond, sample.history):
            h.update(array.tobytes())
        record["input_sha256"] = h.hexdigest()
        if sample.history[-CYCLE_BAN_SLOTS:].any():
            contexts["cycle_restricted"] += 1
        if sample.history[:-CYCLE_BAN_SLOTS].any():
            contexts["nonzero_history"] += 1

    block = SampleBlock.from_samples(policy.samples)
    archive = args.out / "samples.npz"
    np.savez_compressed(
        archive, types=block.types, raw=block.raw, rel=block.rel, edges=block.edges, cond=block.cond,
        counts=block.counts, history=block.history, edge_counts=np.diff(block.edge0),
        batch_sizes=np.asarray(policy.batch_sizes, dtype=np.int64),
    )
    index_path = args.out / "frames.jsonl"
    with index_path.open("w") as stream:
        for row in trace:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    report = {
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha(args.checkpoint), "version": version,
        "panel_sha256": sha(args.panel), "sample_sha256": sha(archive), "index_sha256": sha(index_path),
        "decisions": len(trace), "contexts": dict(contexts), "completed_games": result.completed_episodes,
        "expected_games": result.expected_episodes, "partial": result.partial,
        "vocab_hash": extra["vocab_hash"], "catalog_hash": extra["catalog_hash"],
        "token_buckets": sorted(set(tokenizer.bucket_of(block.counts[:, 0]).tolist())),
        "action_sizes": sorted(set(block.counts[:, 3].tolist())), "round_seconds": result.seconds,
    }
    (args.out / "capture.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--panel", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--hosts", default=12, type=int)
    p.add_argument("--seconds", default=720, type=int)
    capture(p.parse_args())


if __name__ == "__main__":
    main()
