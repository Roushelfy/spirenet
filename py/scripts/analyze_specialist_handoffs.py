"""Audit active-value transitions and align paired public failure traces."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from spire.host import real_host_spec
from spire.rewards import Facts, RewardConfig, RoomIds, episode_targets
from spire.schema import ActionCol, Verb
from spire.vocab import Vocab


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def write_line(stream, row: dict) -> None:
    stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def checked_trace(root: Path, protocol: dict, job: dict, cohort: str):
    arm, train_seed = job["arm"], job["training_seed"]
    name = "p1-handoff-calibration" if cohort == "calibration" else f"p1-failure-{train_seed}"
    panel_path = root/"panels"/f"{name}.json"
    directory = root/"diagnostics/traces"/cohort/f"{arm}-{train_seed}"
    summary = load(directory/name/"result.json")
    policy = summary["policy"]
    panel_sha = hashlib.sha256(panel_path.read_bytes()).hexdigest()
    if cohort == "calibration" and panel_sha != protocol["panel_sha256"]:
        raise ValueError("calibration panel changed")
    expected = {
        "checkpoint": job["checkpoint"], "sha256": job["checkpoint_sha256"], "version": job["version"],
        "weights": "ema", "panel_sha256": panel_sha, "arm": arm, "inference": "greedy_eager",
        "reset_flags": 15131, "full_trace": cohort == "failure",
    }
    if summary["partial"] or any(policy[k] != v for k, v in expected.items()):
        raise ValueError(f"{directory}: unexpected trace contract")
    episodes = {item["seed"]: item for item in summary["episodes"]}
    if len(episodes) != len(summary["episodes"]) or set(episodes) != set(load(panel_path)["seeds"]):
        raise ValueError(f"{directory}: unexpected seed set")
    rows = defaultdict(list)
    with gzip.open(directory/"public-trace.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            rows[row["seed"]].append(row)
    if set(rows) - set(episodes):
        raise ValueError(f"{directory}: unregistered trace seeds")
    for seed, episode in episodes.items():
        frames = rows[seed]
        decisions = [row for row in frames if row["type"] == "decision"]
        if [r["step"] for r in decisions] != list(range(len(decisions))):
            raise ValueError(f"{directory} {seed}: noncontiguous decisions")
        if len(decisions) != episode["decisions"] or any(
                row["version"] != job["version"] or
                row["mode"] != ("combat" if row["facts"]["in_combat"] else "macro") for row in decisions):
            raise ValueError(f"{directory} {seed}: decision count, mode or policy version differs")
        terminals = [row for row in frames if row["type"] == "terminal"]
        if len(terminals) > 1 or (terminals and (frames[-1] is not terminals[0] or
                terminals[0]["facts"]["terminal_reason"] != episode["terminal_reason"])):
            raise ValueError(f"{directory} {seed}: malformed host terminal")
        if episode["result"] in ("win", "loss", "decision_cap", "turn_cap", "truncated") and not terminals:
            raise ValueError(f"{directory} {seed}: ended outcome is missing the host terminal")
    return episodes, rows


def reward_configuration(protocol: dict, reproduction: dict, tag: str) -> RewardConfig:
    history = reproduction["training"][tag]["resolved_configs"]
    gammas = {item["ppo"]["gae"]["gamma"] for item in history}
    if gammas != {protocol["training_rule"]["gamma"]} or any(
            item["rewards"] != history[0]["rewards"] for item in history):
        raise ValueError(f"{tag}: reward or gamma varied across phases")
    return replace(RewardConfig(**history[0]["rewards"]), gamma=gammas.pop())


def transition_rows(frames: list[dict], episode: dict, job: dict, rooms: RoomIds,
                    cfg: RewardConfig, progress: float, low_hp: float):
    decisions = [row for row in frames if row["type"] == "decision"]
    if not decisions:
        return
    target = episode_targets([Facts(**row["facts"]) for row in frames], rooms, cfg)
    total = len(target.rewards)
    if len(decisions) != len(target.combat_id) or total not in (len(decisions), len(decisions)-1):
        raise ValueError("reward and decision array lengths differ")
    active_values = [frame["value"] for frame in decisions]
    modes = [frame["mode"] for frame in decisions]
    components = {key: value.astype(np.float64) for key, value in target.components.items()}
    shaped = components["terminal"] + components["hp"] + progress * (
        components["floor"] + components["elite"] + components["boss"]
    )
    returns = np.zeros(total, dtype=np.float64)
    encounter = {}
    for frame, index in zip(decisions, target.combat_id, strict=True):
        if index >= 0:
            encounter.setdefault(int(index), "+".join(frame["enemies"]) or None)
    tail = 0.0
    for index in range(total-1, -1, -1):
        tail = float(shaped[index]) + cfg.gamma * tail
        returns[index] = tail

    def make_row(index: int, end: int, direction: str, combat_index: int, context: dict) -> dict:
        span = end - index
        if not 0 < span <= total-index:
            raise ValueError("invalid reward span")
        powers = cfg.gamma ** np.arange(span)
        aggregate = {k: float(powers @ values[index:end]) for k, values in components.items()}
        reward = float(powers @ shaped[index:end])
        next_observed = end < len(decisions)
        zero_bootstrap = not next_observed and target.outcome.finished
        next_value = active_values[end] if next_observed else 0.0 if zero_bootstrap else None
        value = active_values[index]
        delta = reward + cfg.gamma**span * next_value - value if next_value is not None else None
        if not math.isclose(reward, aggregate["terminal"] + aggregate["hp"] + progress * (
                aggregate["floor"] + aggregate["elite"] + aggregate["boss"]), rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError("reward components do not reconstruct the discounted reward")
        logit = float(decisions[index]["pwin_logit"])
        return {
            "arm": job["arm"], "training_seed": job["training_seed"], "game_seed": episode["seed"],
            "checkpoint_sha256": job["checkpoint_sha256"], "policy_pair_version": job["version"],
            "step": decisions[index]["step"], "next_step": frames[end]["step"], "span": span,
            "gamma_power": cfg.gamma**span, "direction": direction, "mode": modes[index],
            "next_mode": modes[end] if next_observed else "terminal",
            "bootstrap": "active" if next_observed else "zero" if zero_bootstrap else "unavailable",
            "reward_components": aggregate, "reward": reward, "active_value": value,
            "next_active_value": active_values[end] if next_observed else None, "bootstrap_value": next_value,
            "one_step_or_span_residual": delta,
            "complete_return": float(returns[index]) if target.outcome.finished else None,
            "pwin": float(1.0/(1.0 + np.exp(-np.clip(logit, -100, 100)))),
            "complete_win": target.win, "terminal_class": target.outcome.name,
            "host_episode_result": episode["result"], "host_terminal_reason": episode["terminal_reason"],
            "act": context["act"], "room": context["room"], "encounter": encounter.get(combat_index),
            "hp_fraction": context["facts"]["hp_frac"], "low_hp": context["facts"]["hp_frac"] <= low_hp,
            "has_potion": bool(context["potions"]),
        }

    for index in range(total):
        current = int(target.combat_id[index])
        if index+1 == len(decisions):
            yield make_row(index, index+1, "terminal", current, decisions[index])
            continue
        nxt = int(target.combat_id[index+1])
        if current < 0 <= nxt:
            yield make_row(index, index+1, "entry", nxt, decisions[index+1])
            end = index + 2
            while end < len(decisions) and target.combat_id[end] >= 0:
                end += 1
            if end <= total:
                yield make_row(index, end, "macro_over_combat", nxt, decisions[index+1])
        elif current >= 0 > nxt:
            yield make_row(index, index+1, "exit", current, decisions[index])
        elif current >= 0 and nxt >= 0 and current != nxt:
            yield make_row(index, index+1, "combat_to_combat", nxt, decisions[index+1])


def metrics(rows: list[dict], bins: int) -> dict:
    complete = [row for row in rows if row["complete_return"] is not None]
    result = {
        "transitions": len(rows),
        "complete_transitions": len(complete),
        "complete_games": len({(r["training_seed"], r["game_seed"]) for r in complete}),
        "terminal_classes": dict(Counter(row["terminal_class"] for row in rows)),
    }
    if not complete:
        return result
    truth = np.array([r["complete_return"] for r in complete])
    value = np.array([r["active_value"] for r in complete])
    win = np.array([r["complete_win"] for r in complete])
    pwin = np.array([r["pwin"] for r in complete])
    error = value-truth
    variance = float(truth.var())
    result.update(bias=float(error.mean()), mae=float(np.abs(error).mean()),
                  explained_variance=float(1-error.var()/variance) if variance > 1e-12 else None,
                  pwin_brier=float(((pwin-win)**2).mean()),
                  win_frequency=float(win.mean()), mean_pwin=float(pwin.mean()))
    result["reliability"] = []
    for bin_ in range(bins):
        low, high = bin_/bins, (bin_+1)/bins
        match = (pwin >= low) & ((pwin <= high) if bin_+1 == bins else (pwin < high))
        if match.any():
            result["reliability"].append({"bin": [low, high], "n": int(match.sum()),
                                          "predicted": float(pwin[match].mean()), "win": float(win[match].mean())})
    return result


def analyze_calibration(root: Path, output: Path, protocol: dict) -> None:
    reproduction = load(root/"diagnostics/reproduction.json")
    rooms = RoomIds.from_vocab(Vocab.load(real_host_spec("configs/hosts/linux.toml").vocab))
    grouped = defaultdict(list)
    counts = {}
    with gzip.open(output/"handoffs.jsonl.gz", "wt", compresslevel=1) as stream:
        for job in protocol["jobs"]:
            tag = f"{job['arm']}-{job['training_seed']}"
            episodes, traces = checked_trace(root, protocol, job, "calibration")
            cfg = reward_configuration(protocol, reproduction, tag)
            counts[tag] = dict(Counter(ep["result"] for ep in episodes.values()))
            for seed, episode in episodes.items():
                for row in transition_rows(traces[seed], episode, job, rooms, cfg,
                                           protocol["training_rule"]["historical_progress_scale"],
                                           protocol["low_hp_threshold"]):
                    write_line(stream, row)
                    cell = (row["arm"], row["direction"])
                    grouped[(*cell, "all", "all")].append(row)
                    for key in ("training_seed", "act", "room", "encounter", "low_hp", "has_potion"):
                        grouped[(*cell, key, str(row[key]))].append(row)
    summary = [
        {"arm": arm, "direction": direction, "stratum": key, "level": level, **metrics(rows, protocol["pwin_bins"])}
        for (arm, direction, key, level), rows in sorted(grouped.items())
    ]
    (output/"handoff-calibration.json").write_text(json.dumps(
        {"episodes":counts,"metrics":summary,
         "target":"Discounted complete continuation shape from fixed EMA pair; residual uses observed active next value.",
         "weighting":"Each observed transition counts once; game counts report clustering.",
         "signed_bias":"active value minus completed discounted return",
         "strata_timing":"act/encounter/HP/potions use first combat state on entry and final combat state on exit"},
        indent=2,allow_nan=False)+"\n")


def frame_reference(row: dict) -> dict:
    return {key: value for key, value in row.items() if key != "public"}


def first_divergence(a: list[dict], c: list[dict]) -> dict:
    equivalent = 0
    for i, (left, right) in enumerate(zip(a, c)):
        if left["public_sha256"] != right["public_sha256"]:
            return {"type":"different_public_state_before_choice","step":i,"equivalent_choices":equivalent,
                    "A1":left,"C":right}
        if left["action"] == right["action"]:
            continue
        if i+1 < min(len(a),len(c)) and a[i+1]["public_sha256"] == c[i+1]["public_sha256"]:
            equivalent += 1
            continue
        return {"type":"choice_at_same_public_state","step":i,"equivalent_choices":equivalent,"A1":left,"C":right}
    return {"type":"no_distinguishable_shared_choice","shared_steps":min(len(a),len(c)),
            "equivalent_choices":equivalent}


def resource_events(rows: list[dict]) -> dict:
    boundaries = []
    previous = None
    prior_deck = None
    recent_legal_potions = []
    for row in rows:
        mode = row["mode"]
        floor = row["facts"]["total_floor"]
        if row["deck"]:
            prior_deck = {"step": row["step"], "floor":floor, "deck": row["deck"]}
        if (previous is None or mode != previous["mode"] or
                (mode == "combat" and floor != previous["facts"]["total_floor"])):
            boundaries.append({
                "state": {k: row[k] for k in ("step","mode","act","room","facts","enemies","hp","max_hp","gold",
                                              "potions","potion_slots","relics")},
                "last_observed_deck":prior_deck,
            })
        if mode == "combat":
            legal_potions = [
                [row["public"]["tables"]["actions"][index], logit, probability]
                for index, logit, probability in row["legal_actions"]
                if row["public"]["tables"]["actions"][index][ActionCol.VERB] == Verb.USE_POTION
            ]
            if legal_potions:
                recent_legal_potions.append({"step":row["step"],"floor":floor,"room":row["room"],
                                            "owned":row["potions"],"chosen":row["action_detail"],
                                            "legal_alternatives":legal_potions})
        previous = row
    end_floor = rows[-1]["facts"]["total_floor"] if rows else None
    end_potions = [row for row in recent_legal_potions if row["floor"] == end_floor]
    return {"handoffs":boundaries, "final_floor_potion_opportunities":end_potions[-8:],
            "last_decision":frame_reference(rows[-1]) if rows else None}


def compare_failures(root: Path, output: Path, protocol: dict) -> None:
    registration = root/"diagnostics/composition-analysis/failure-trace-assignments.jsonl"
    assignments = [json.loads(line) for line in registration.read_text().splitlines()]
    jobs = {(job["training_seed"],job["arm"]):job for job in protocol["jobs"]}
    provenance = Counter()
    divergence_counts = Counter()
    by_training_seed = defaultdict(list)
    for item in assignments:
        by_training_seed[item["training_seed"]].append(item)
    with gzip.open(output/"failure-review.jsonl.gz","wt",compresslevel=1) as stream, (
            output/"failure-review-index.jsonl").open("w") as index:
        for training_seed, cases in sorted(by_training_seed.items()):
            source = {arm: checked_trace(root, protocol, jobs[training_seed, arm], "failure") for arm in ("A1", "C")}
            for case in cases:
                divergence = review_case(case, source, provenance, stream, index)
                divergence_counts[str(divergence)] += 1
            del source
    (output/"failure-review-summary.json").write_text(json.dumps(
        {"pairs":len(assignments),"strata":dict(Counter(row["stratum"] for row in assignments)),
         "drift":{f"{a}:{k}":v for (a,k),v in sorted(provenance.items())},
         "first_observed_divergence":dict(divergence_counts),
         "interpretation":"Observed choices and resources support hypotheses. The selected cohort is outcome-stratified."},
        indent=2)+"\n")


def review_case(case: dict, source: dict, provenance: Counter, stream, index) -> tuple:
    training_seed, seed = case["training_seed"], case["game_seed"]
    details = {}
    decisions = {}
    for arm in ("A1","C"):
        episodes, traces = source[arm]
        record, frames = episodes[seed], traces[seed]
        decisions[arm] = [row for row in frames if row["type"] == "decision"]
        match_keys = ("result","act","floor","room","enemies","decisions","terminal_reason")
        different = [key for key in match_keys if record[key] != case[arm][key]]
        provenance[arm, "all"] += 1
        for key in different:
            provenance[arm,key] += 1
        details[arm] = {"archived":case[arm],"replayed":record,"different_fields":different,
                        "public_terminal":frames[-1] if frames and frames[-1]["type"]=="terminal" else None,
                        **resource_events(decisions[arm])}
    divergence = first_divergence(decisions["A1"],decisions["C"])
    rows = [divergence[arm] for arm in ("A1","C") if arm in divergence]
    mode = rows[0]["mode"] if rows else None
    small = {
        "training_seed":training_seed,"game_seed":seed,"stratum":case["stratum"],
        "divergence":{k:v for k,v in divergence.items() if k not in ("A1","C")},
        "side":{arm:{"outcomes":[d["archived"]["result"],d["replayed"]["result"]],
                     "different_fields":d["different_fields"],
                     "last_decision":d["last_decision"],
                     "first_choice":frame_reference(divergence[arm]) if arm in divergence else None,
                     "last_combat_potion_opportunities":len(d["final_floor_potion_opportunities"])}
                for arm,d in details.items()},
    }
    write_line(index, small)
    write_line(stream, {"training_seed":training_seed,"game_seed":seed,"stratum":case["stratum"],
                        "divergence":divergence,**details})
    return (divergence["type"], mode)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cohort", choices=("calibration","failure","both"), default="both")
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    protocol = load(args.study/"p1-handoffs-protocol.json")
    if args.cohort != "failure":
        analyze_calibration(args.study,args.out,protocol)
    if args.cohort != "calibration":
        compare_failures(args.study,args.out,protocol)


if __name__ == "__main__":
    main()
