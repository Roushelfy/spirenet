"""Verify real S49 and A1-wrapper inference on archived public Host inputs."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from spire.actor import TorchPolicy, group_ranges
from spire.evalpanel import load_catalog, load_policy_net
from spire.host import real_host_spec
from spire.learner import FileWeightPublisher, FileWeightSource
from spire.schema import G
from spire.specialists import RoutedSpireNet, SharedHeadSpireNet
from spire.tokenize import CYCLE_BAN_SLOTS, Ent, SampleBlock


def sha(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def write(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2) + "\n")


def corpus(root: Path) -> tuple[SampleBlock, list[dict], dict]:
    meta = read(root / "capture.json")
    samples, index = root / "samples.npz", root / "frames.jsonl"
    assert sha(samples) == meta["sample_sha256"] and sha(index) == meta["index_sha256"]
    with np.load(samples, allow_pickle=False) as data:
        block = SampleBlock(*(data[k] for k in ("types", "raw", "rel", "edges", "cond", "counts", "history")))
        block.set_edge_counts(data["edge_counts"])
    rows = [json.loads(line) for line in index.read_text().splitlines()]
    assert len(block) == len(rows) == meta["decisions"]
    return block, rows, meta


def probe_batches(block, rows):
    counts = Counter()
    chosen = set(np.random.default_rng(20261204).choice(len(rows), size=min(1200, len(rows)), replace=False).tolist())
    previous = {}
    for i, row in enumerate(rows):
        context = (row["act"], row["room"], row["combat"], row["kind"])
        stream = (row["env"], row["seed"])
        prev = previous.get(stream)
        transition = prev is not None and (
            row["act"] != prev["act"] or row["combat"] != prev["combat"] and prev["kind"] == "EVENT"
            or row["kind"] == prev["kind"] == "CARD_SELECT" and row["prompt"] != prev["prompt"]
        )
        if counts[context] < 4 or transition:
            chosen.add(i)
        counts[context] += 1
        previous[stream] = row
    chosen.update(np.argsort(block.counts[:, 3])[-12:].tolist())
    chosen.update(np.flatnonzero(block.history[:, -CYCLE_BAN_SLOTS:].any(axis=1))[:24].tolist())
    keys = sorted(chosen)
    assert len(keys) >= 1000
    batches = [keys[i:i+32] for i in range(0, len(keys), 32)]
    for combat in (False, True):
        eligible = [i for i in keys if rows[i]["combat"] == combat]
        batches.append(eligible[:32])
    return batches


def make_policy(net, tok, graphs: bool, **kwargs) -> TorchPolicy:
    return TorchPolicy(net, tok, mode="greedy", include_pwin=True, high_priority=True,
                       use_graphs=graphs, route_min_group=8, route_max_batch=32, **kwargs)


def launch(policy: TorchPolicy, samples):
    return policy.launch(samples, np.asarray([s.n_actions for s in samples], dtype=np.int64))


def records(out, samples):
    result = []
    for i, sample in enumerate(samples):
        legal = np.isfinite(out.logits[i, :sample.n_actions])
        probs = np.where(legal, np.exp(out.logp_all[i, :sample.n_actions]), 0)
        action = int(out.actions[i])
        assert legal[action] and abs(probs.sum() - 1) < 1e-6
        assert abs(float(out.logp_all[i, action]) - float(out.logp[i])) < 1e-6
        result.append((legal, out.logits[i, :sample.n_actions], probs, action, float(out.value[i]),
                       float(out.pwin_logit[i]), float(out.logp[i])))
    return result


def run(policy: TorchPolicy, samples):
    return records(policy.finish(launch(policy, samples)), samples)


def split(policies, tok, samples, *, graphs: bool):
    """Assemble the reference from independent calls to the single model."""
    slot = tok.layout.slot(Ent.GLOBAL, G.IN_COMBAT)
    output = {}
    for combat, policy in policies.items():
        indices = [i for i, row in enumerate(samples) if bool(row.raw[0, slot]) == combat]
        if not indices:
            continue
        if graphs:
            buckets = tok.bucket_of(np.array([samples[i].n_tokens for i in indices], dtype=np.int32))
            order = np.argsort(buckets, kind="stable")
            indices = [indices[i] for i in order]
            groups = group_ranges(buckets[order], 8, 32)
        else:
            groups = [(0, len(indices))]
        for lo, hi in groups:
            ids = indices[lo:hi]
            for i, result in zip(ids, run(policy, [samples[j] for j in ids]), strict=True):
                output[i] = result
    return [output[i] for i in range(len(samples))]


def measure(left, right):
    a_mask, a, ap, ai, av, aw, alp = left
    b_mask, b, bp, bi, bv, bw, blp = right
    np.testing.assert_array_equal(a_mask, b_mask)
    logits = float(np.max(np.abs(a[a_mask] - b[b_mask])))
    ranked = np.sort(a[a_mask])
    return {"max_logit": logits, "total_variation": float(np.abs(ap - bp).sum() / 2),
            "value": abs(av - bv), "pwin_logit": abs(aw - bw), "behavior_logp": abs(alp - blp),
            "greedy_changed": ai != bi,
            "margin": float(ranked[-1] - ranked[-2]) if len(ranked) > 1 else None}


def require_same(left, right):
    for want, got in zip(left, right, strict=True):
        delta = measure(want, got)
        if delta["greedy_changed"] or any(delta[key] > 1e-6 for key in
                                         ("max_logit", "total_variation", "value", "pwin_logit", "behavior_logp")):
            raise AssertionError(f"identical-shape policy outputs differ: {delta}")


def check_storage(original, pair):
    source = original.state_dict()
    combat, macro = (pair.experts[name].state_dict() for name in ("combat", "macro"))
    for key, expected in source.items():
        assert torch.equal(combat[key], expected) and torch.equal(macro[key], expected), key
        assert not expected.numel() or combat[key].data_ptr() != macro[key].data_ptr(), key


def record_to_json(record):
    mask, logits, p, action, value, pwin, logp = record
    return {"legal_rows": np.flatnonzero(mask).tolist(), "finite_logits": logits[mask].tolist(),
            "probabilities": p[mask].tolist(), "greedy_action": action, "value": value,
            "pwin_logit": pwin, "chosen_logp": logp}


def compare_checkpoint(name, net, tok, catalog, batches, block, rows, output):
    base_eager = make_policy(net, tok, False)
    base_graph = make_policy(net, tok, True)
    split_eager = {mode: make_policy(net, tok, False) for mode in (False, True)}
    split_graph = {mode: make_policy(net, tok, True) for mode in (False, True)}
    calibration, repeated = Counter(), Counter()
    tolerance_keys = ("max_logit", "total_variation", "value", "pwin_logit", "behavior_logp")
    for ids in batches:
        samples = [block[i] for i in ids]
        eager, graph = run(base_eager, samples), run(base_graph, samples)
        grouped_graph = split(split_graph, tok, samples, graphs=True)
        for label, reference, regrouped in (
            ("eager", eager, split(split_eager, tok, samples, graphs=False)),
            ("graph", graph, grouped_graph),
            ("grouped-graph-from-eager", eager, grouped_graph),
            ("engine", eager, graph),
        ):
            for expected, actual in zip(reference, regrouped, strict=True):
                delta = measure(expected, actual)
                repeated[label] += delta["greedy_changed"]
                for key in tolerance_keys:
                    calibration[key] = max(calibration[key], delta[key])
    limits = {key: calibration[key] + 1e-6 for key in tolerance_keys}
    write(output / f"{name}-shape-calibration.json",
          {"checkpoint": name, "baseline_repeatability_bounds": limits, "baseline_shape_action_changes": repeated})
    del base_graph, split_graph

    pair = RoutedSpireNet(copy.deepcopy(net), copy.deepcopy(net)).eval()
    check_storage(net, pair)
    routed_eager, routed_graph = make_policy(pair, tok, False), make_policy(pair, tok, True)
    shared = None
    if name == "A0":
        shared = SharedHeadSpireNet(tok.layout, net.config, catalog).to(next(net.parameters()).device).eval()
        shared.load_initial_ema(net.state_dict())
        shared_policy = make_policy(shared, tok, False)
    # The reference graph runners start a fresh cache so their shape growth matches the routed runners.
    split_graph = {mode: make_policy(net, tok, True) for mode in (False, True)}
    changed = Counter()
    with (output / f"{name}-predictions.jsonl").open("w") as out:
        for n, ids in enumerate(batches):
            samples = [block[i] for i in ids]
            expected_eager = split(split_eager, tok, samples, graphs=False)
            expected_graph = split(split_graph, tok, samples, graphs=True)
            actual_eager, actual_graph = run(routed_eager, samples), run(routed_graph, samples)
            require_same(expected_eager, actual_eager)
            require_same(expected_graph, actual_graph)
            baseline = run(base_eager, samples)
            if shared is not None:
                require_same(baseline, run(shared_policy, samples))
            for offset, (i, unsplit, eager, graph) in enumerate(zip(ids, baseline, actual_eager, actual_graph, strict=True)):
                delta = measure(unsplit, graph)
                if any(delta[key] > limits[key] for key in tolerance_keys):
                    raise AssertionError(f"shape difference exceeds unchanged baseline for {name}, frame {i}: {delta}")
                if delta["greedy_changed"]:
                    if delta["margin"] is None or delta["margin"] > 2 * limits["max_logit"]:
                        raise AssertionError(f"high-margin greedy action mismatch for {name}, frame {i}: {delta}")
                    changed["near_tie_shape_difference"] += 1
                out.write(json.dumps({"frame": i, "batch": n, "row": offset, "combat": rows[i]["combat"],
                                      "input_sha256": rows[i]["input_sha256"], "single_eager": record_to_json(unsplit),
                                      "routed_eager": record_to_json(eager), "routed_graph": record_to_json(graph),
                                      "cross_shape_difference": delta}, separators=(",", ":")) + "\n")
    return {"frames": sum(map(len,batches)), "initial_tensors_exact_and_independent": True,
            "manual_split_matches_eager_and_graph": True, "B_initial_matches_eager": shared is not None,
            "graph_routes": routed_graph.route_graph_stats(), "greedy_change_explanations": changed}


def publication(old, new, tok, samples, output):
    publisher = FileWeightPublisher(output/"weights", keep=2)
    publisher.publish(old.state_dict(), 0)
    policy = make_policy(RoutedSpireNet(copy.deepcopy(old.experts["combat"]),
                                       copy.deepcopy(old.experts["macro"])), tok, True,
                         weights=FileWeightSource(output/"weights"))
    try:
        assert policy.wait_for_weights(60) and policy.version == 0
        expected_old = run(make_policy(old,tok,True), samples)
        requests = [(policy.version, launch(policy,samples)), (policy.version, launch(policy,samples))]
        publisher.publish(new.state_dict(), 1)
        assert policy.wait_for_weights(60) and policy.version == 1
        old_version, old_handle = requests[0]
        require_same(expected_old, records(policy.finish(old_handle), samples))
        new_version, new_handle = policy.version, launch(policy,samples)
        require_same(expected_old, records(policy.finish(requests[1][1]), samples))
        got = records(policy.finish(new_handle), samples)
        expected_new = run(make_policy(new,tok,True), samples)
        require_same(expected_new, got)
        assert any(measure(a,b)["max_logit"] > 1e-3 for a,b in zip(expected_old,expected_new,strict=True))
        return {"old_versions": [old_version, requests[1][0]], "new_version": new_version,
                "differing_trained_pair_verified": True,
                "in_flight_old_batches_preserved_after_refresh": 2}
    finally:
        policy.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--capture",type=Path,required=True)
    cli.add_argument("--archive",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    block, rows, meta = corpus(args.capture)
    batches = probe_batches(block, rows)
    spec = real_host_spec("configs/hosts/linux.toml")
    selection = read(args.archive/"selection.json")["selected"]
    reports = {}
    def load(member):
        selected = selection[member]
        path = Path(selected["checkpoint"])
        assert sha(path) == selected["sha256"]
        net, tok, _, _ = load_policy_net(path, device="cuda:0", vocab_path=spec.vocab, catalog_path=spec.catalog)
        tok.config = replace(tok.config, removal_ratings="configs/removal-ratings.json")
        return net, tok
    for member in ["A0", *sorted(x for x in selection if x.startswith("A1-"))]:
        net, tok = load(member)
        catalog = load_catalog(str(spec.catalog), tok.vocab)
        reports[member] = compare_checkpoint(member,net,tok,catalog,batches,block,rows,args.out)
        print(member, reports[member], flush=True)
    reference, tok = load("A0")
    trained, _ = load("C-20261231")
    case = next(ids for ids in batches if {rows[i]["combat"] for i in ids} == {True,False})
    refresh = publication(RoutedSpireNet(copy.deepcopy(reference),copy.deepcopy(reference)),trained,tok,
                          [block[i] for i in case], args.out)
    write(args.out/"parity.json", {"capture":meta,"models":reports,"publication":refresh,
                                   "public_history_active":tok.config.public_history,
                                   "unique_frames":len({i for ids in batches for i in ids})})


if __name__ == "__main__":
    main()
