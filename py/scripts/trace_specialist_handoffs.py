"""Record policy-only Ironclad decisions and host terminals for paired diagnostics."""
from __future__ import annotations

import argparse
from dataclasses import replace
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from spire.actor import EpisodeJob, PolicyOut, TorchPolicy
from spire.evalpanel import evaluate, load_panel, load_policy_net
from spire.host import real_host_spec
from spire.proto import Frame
from spire.rewards import frame_facts
from spire.schema import (
    ActionCol, CardCol, CreatureCol, CreatureKind, G, ItemZone, Kind, PotionCol,
    RelicCol, SeatCol, Table, Verb, Zone,
)
from spire.specialists import RoutedSpireNet
from spire.train import HostSection, make_hosts
from spire.vocab import Vocab


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def public_snapshot(frame: Frame) -> dict:
    if frame.hd_rows >= 0:
        raise ValueError("diagnostic contract forbids HDRAW")
    extras = ("forecast", "turn", "foe", "route", "struct_refs", "pub_run", "pub_card_meta",
              "pub_foe_passive", "pub_card_row_extra", "pub_map_node_odds", "pub_parent_menu")
    return {
        "globals": frame.glob.tolist(),
        "tables": {t.name.lower(): frame.table(t).tolist() for t in Table},
        "trailers": {name: values.tolist() for name in extras
                     if (values := getattr(frame, name)) is not None},
    }


def action_detail(frame: Frame, row: np.ndarray, vocab: Vocab) -> dict:
    action = {col.name.lower(): int(row[col]) for col in ActionCol}
    verb = Verb(action["verb"])
    action["name"] = verb.name
    table, source, target = action["src_table"], action["src_row"], action["tgt_row"]
    if 0 <= table < len(Table) and 0 <= source < len(frame.table(Table(table))):
        source_row = frame.table(Table(table))[source]
        action["source_table"] = Table(table).name
        action["source_data"] = source_row.tolist()
        if table == Table.CARDS:
            action["source_name"] = vocab.name("card", int(source_row[CardCol.CARD_ID]))
        if table == Table.POTIONS:
            action["source_name"] = vocab.name("potion", int(source_row[PotionCol.POTION_ID]))
    if verb in (Verb.PLAY_CARD, Verb.USE_POTION) and 0 <= target < len(frame.table(Table.CREATURES)):
        creature = frame.table(Table.CREATURES)[target]
        if creature[CreatureCol.KIND] == CreatureKind.ENEMY:
            action["target_name"] = vocab.name("monster", int(creature[CreatureCol.MODEL_ID]))
        else:
            action["target_name"] = f"ally seat {int(creature[CreatureCol.SEAT])}"
    return action


class PublicTrace:
    def __init__(self, stream, vocab: Vocab, full_seeds: set[str]):
        self.stream = stream
        self.vocab = vocab
        self.full_seeds = full_seeds
        self.seeds = {}

    def on_job(self, env: int, job: EpisodeJob | None) -> None:
        if job is None:
            self.seeds.pop(env, None)
        else:
            self.seeds[env] = job.seed

    def frame_row(self, env: int, frame: Frame) -> dict:
        if frame.hd_rows >= 0:
            raise ValueError("trace received privileged draw order")
        facts = frame_facts(frame)
        gv = frame.gvals
        enemies = frame.table(Table.CREATURES)
        seats = frame.table(Table.SEATS)
        potions = [self.vocab.name("potion", int(row[PotionCol.POTION_ID]))
                   for row in frame.table(Table.POTIONS) if row[PotionCol.ZONE] == ItemZone.OWNED]
        return {
            "seed": self.seeds[env], "step": frame.step_id, "facts": facts._asdict(),
            "act": gv[G.ACT_INDEX] + 1, "kind": Kind(gv[G.KIND]).name,
            "room": self.vocab.name("enum:RoomType", facts.room_type),
            "enemies": [self.vocab.name("monster", int(row[CreatureCol.MODEL_ID]))
                        for row in enemies if row[CreatureCol.KIND] == CreatureKind.ENEMY],
            "hp": [int(row[SeatCol.HP]) for row in seats],
            "max_hp": [int(row[SeatCol.MAX_HP]) for row in seats],
            "gold": [int(row[SeatCol.GOLD]) for row in seats],
            "potions": potions,
            "potion_slots": [int(row[SeatCol.POTION_SLOTS]) for row in seats],
        }

    def write(self, row: dict) -> None:
        self.stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")

    def step(self, env: int, frame: Frame, action: int, version: int, out: PolicyOut, row: int) -> None:
        trace = self.frame_row(env, frame)
        if out.logits is None or out.logp_all is None or out.pwin_logit is None:
            raise RuntimeError("trace requires masked logits, base probabilities and the pwin head")
        if action != int(out.actions[row]) or not np.isfinite(out.logits[row, action]):
            raise RuntimeError("the applied action differs from the legal greedy action")
        value, pwin_logit = float(out.value[row]), float(out.pwin_logit[row])
        if not math.isfinite(value) or not math.isfinite(pwin_logit):
            raise ValueError("non-finite live critic outputs")
        trace.update(type="decision", action=action, version=version, value=value, pwin_logit=pwin_logit,
                     mode="combat" if trace["facts"]["in_combat"] else "macro")
        if trace["seed"] in self.full_seeds:
            snapshot = public_snapshot(frame)
            trace["public"] = snapshot
            trace["public_sha256"] = hashlib.sha256(
                json.dumps(snapshot, separators=(",", ":"), sort_keys=True).encode()).hexdigest()
            trace["action_detail"] = action_detail(frame, frame.actions[action], self.vocab)
            trace["legal_actions"] = [
                [int(index), float(out.logits[row, index]), math.exp(float(out.logp_all[row, index]))]
                for index in np.flatnonzero(np.isfinite(out.logits[row, :frame.n_actions]))
            ]
            trace["deck"] = [
                [self.vocab.name("card", int(card[CardCol.CARD_ID])),
                 *[int(card[col]) for col in (CardCol.COUNT, CardCol.UPGRADE_LEVEL,
                                             CardCol.ENCHANT_ID, CardCol.AFFLICTION_ID)]]
                for card in frame.table(Table.CARDS) if card[CardCol.ZONE] == Zone.DECK
            ]
            trace["relics"] = [
                [self.vocab.name("relic", int(relic[RelicCol.RELIC_ID])),
                 int(relic[RelicCol.COUNTER]), int(relic[RelicCol.STATUS])]
                for relic in frame.table(Table.RELICS) if relic[RelicCol.ZONE] == ItemZone.OWNED
            ]
        self.write(trace)

    def terminal(self, env: int, frame: Frame) -> None:
        trace = self.frame_row(env, frame)
        trace["type"] = "terminal"
        if trace["seed"] in self.full_seeds:
            trace["public"] = public_snapshot(frame)
        self.write(trace)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--panel-sha256", required=True)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--arm", required=True, choices=("A1", "C"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--envs", type=int, default=12)
    parser.add_argument("--time-limit", type=int, default=330)
    parser.add_argument("--full", action="store_true", help="retain resolved public tables and legal-action scores")
    args = parser.parse_args()
    if sha256(args.panel) != args.panel_sha256 or sha256(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("checkpoint or game panel differs from the registered file")
    panel = load_panel(args.panel)
    if panel.lineups != ("IRONCLAD",) or panel.ascensions != (10,) or len(set(panel.seeds)) != len(panel.seeds):
        raise ValueError("expected distinct Ironclad A10 seeds")
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    config = "configs/hosts/linux.toml"
    spec = real_host_spec(config)
    net, tok, version, extra = load_policy_net(args.checkpoint, device="cuda:0", weights="ema",
                                                vocab_path=spec.vocab, catalog_path=spec.catalog)
    if extra.get("actor_reset_flags", 15131) != 15131 or (isinstance(net, RoutedSpireNet) != (args.arm == "C")):
        raise ValueError("checkpoint differs from the registered eval architecture or flags")
    if tok.config.rules_mode != "free" or not tok.config.commit_select or tok.config.public_history:
        raise ValueError("checkpoint differs from the registered public rule settings")
    tok.config = replace(tok.config, removal_ratings="configs/removal-ratings.json")
    hashes = (extra["vocab_hash"], extra["catalog_hash"])
    info = {
        "arm": args.arm, "checkpoint": str(args.checkpoint), "sha256": args.checkpoint_sha256,
        "version": version, "weights": "ema", "panel_sha256": args.panel_sha256,
        "inference": "greedy_eager", "reset_flags": 15131, "full_trace": args.full,
        "vocab_hash": hashes[0], "catalog_hash": hashes[1], "batch_limit": 64,
        "hosts": min(args.envs, len(panel.seeds)),
    }
    policy = TorchPolicy(net, tok, version=version, mode="greedy", use_graphs=False, include_pwin=True)
    args.out.mkdir(parents=True, exist_ok=True)
    hosts = make_hosts(HostSection(real=True, real_config=config, step_timeout=60),
                       info["hosts"], seed=0, log_dir=args.out/"host-logs", name="public-trace",
                       expected_hashes=hashes)
    try:
        with gzip.open(args.out/"public-trace.jsonl.gz", "xt", compresslevel=1) as stream:
            trace = PublicTrace(stream, tok.vocab, set(panel.seeds) if args.full else set())
            result, path = evaluate(
                panel, policy, tok, hosts, tag="result", out_dir=args.out, reset_flags=15131,
                max_batch=64, max_episode_decisions=30000, round_budget_s=args.time_limit, policy_info=info,
                on_job=trace.on_job, on_policy_step=trace.step, on_terminal_frame=trace.terminal,
            )
    finally:
        policy.close()
        for host in hosts:
            host.close()
    seen = [row["seed"] for row in result.episodes]
    if result.partial or len(seen) != len(panel.seeds) or set(seen) != set(panel.seeds):
        raise RuntimeError(f"incomplete or mispaired trace results in {path}")
    print(f"{path} games={len(seen)} decisions={result.decisions} seconds={result.seconds:.2f}")


if __name__ == "__main__":
    main()
