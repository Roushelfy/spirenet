"""Run one registered real-Host replay and record the observation-to-action sequence."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from spire.actor import TorchPolicy
from spire.evalpanel import evaluate, load_panel, load_policy_net
from spire.host import real_host_spec
from spire.train import HostSection, make_hosts


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path: Path, expected: str) -> None:
    if digest(path) != expected:
        raise ValueError(f"Hashed input changed at {path}")


def arrays_sha(arrays) -> str:
    hasher = hashlib.sha256()
    for array in arrays:
        if array is None:
            hasher.update(b"none")
            continue
        shape_dtype = repr((array.shape, array.dtype.str)).encode()
        hasher.update(len(shape_dtype).to_bytes(4, "little"))
        hasher.update(shape_dtype)
        hasher.update(np.ascontiguousarray(array).view(np.uint8))
    return hasher.hexdigest()


def frame_hash(frame) -> str:
    return arrays_sha((np.asarray(frame.gvals, dtype=np.int32), *frame.tables,
                       frame.forecast, frame.turn, frame.foe, frame.route,
                       *(frame.pub_v2_table(index) for index in range(len(frame.pub_rows or ())))))


class TracingPolicy(TorchPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.launched = {}
        self.last_samples = []
        self.last_batch = {}

    def _remember(self, handle, samples):
        self.launched[id(handle)] = samples
        return handle

    def launch(self, samples, n_actions, **kwargs):
        return self._remember(super().launch(samples, n_actions, **kwargs), samples)

    def launch_encoded(self, encoded, lo, hi, n_actions, **kwargs):
        return self._remember(super().launch_encoded(encoded, lo, hi, n_actions, **kwargs),
                              encoded.samples()[lo:hi])

    def finish(self, handle):
        result = super().finish(handle)
        self.last_samples = self.launched.pop(id(handle))
        rows = self.last_samples
        mode = self._in_combat_slot
        shapes = [[s.n_tokens, s.n_actions, bool(s.raw[0, mode])] for s in rows]
        self.last_batch = {"rows": len(rows), "shapes": shapes}
        return result


def run(protocol_path: Path, protocol_sha: str, index: int, out: Path) -> None:
    verify(protocol_path, protocol_sha)
    plan = json.loads(protocol_path.read_text())
    task = plan["tasks"][index]
    evaluator = plan["evaluators"][task["contract"]]
    trainer = Path(evaluator["path"])
    if Path.cwd() != trainer / "py":
        raise ValueError("Wrong pinned evaluator working directory")
    manifest = Path(evaluator["source"]["path"])
    verify(manifest, evaluator["source"]["sha256"])
    subprocess.run(["sha256sum", "-c", "--quiet", str(manifest)], check=True)
    commit = subprocess.check_output(["git", "-C", trainer, "rev-parse", "HEAD"], text=True).strip()
    if commit != evaluator["commit"]:
        raise ValueError("Pinned evaluator commit changed")
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                   "--format=csv,noheader,nounits"], text=True).strip()
    name, mem, driver = [field.strip() for field in gpu.split(",")]
    hardware = evaluator["hardware"]
    if (name.removeprefix("NVIDIA ") != hardware["name"] or int(mem) != hardware["memory_mib"]
            or driver != hardware["driver"] or not torch.cuda.is_available()
            or str(torch.__version__) != hardware["torch"] or sys.version != hardware["python"]):
        raise ValueError(f"Unexpected evaluator runtime {gpu}")
    chk = plan["models"][task["role"]]
    verify(Path(chk["path"]), chk["sha256"])
    panel_path = Path(plan["panel"]["path"])
    verify(panel_path, plan["panel"]["sha256"])
    panel = load_panel(panel_path)
    n = len(panel.seeds)
    settings = plan["contract"]
    if n != settings["diagnostic_hosts"] or n != plan["panel"]["count"]:
        raise ValueError("Unexpected diagnostic roster")
    torch.set_num_threads(2)
    spec = real_host_spec("configs/hosts/linux.toml")
    net, tok, version, extra = load_policy_net(chk["path"], device="cuda:0",
                                              vocab_path=spec.vocab, catalog_path=spec.catalog)
    if (version != chk["version"] or extra["actor_reset_flags"] != settings["reset_flags"]
            or tok.config.rules_mode != "free" or not tok.config.commit_select or not tok.config.removal_rule):
        raise ValueError("Diagnostic inference changed the public contract")
    tok.config = replace(tok.config, removal_ratings="configs/removal-ratings.json")
    policy = TracingPolicy(net, tok, mode="greedy", use_graphs=False, version=version)
    out.mkdir(parents=True, exist_ok=False)
    hosts = make_hosts(HostSection(real=True, real_config="configs/hosts/linux.toml", step_timeout=60), n,
                       seed=0, log_dir=out / "host-logs", name="d0",
                       expected_hashes=(extra["vocab_hash"], extra["catalog_hash"]))
    try:
        with ExitStack() as stack:
            traces = {seed: stack.enter_context((out / f"{seed}.jsonl").open("w")) for seed in panel.seeds}
            active = {}
            decisions = dict.fromkeys(panel.seeds, 0)

            def on_job(env, job):
                if job is not None:
                    active[env] = job.seed

            def on_policy_step(env, frame, action, weight_version, result, row):
                seed = active[env]
                decisions[seed] += 1
                sample = policy.last_samples[row]
                if result.logits is None:
                    raise RuntimeError("Greedy evaluation did not expose its decision logits")
                logits = result.logits[row, :frame.n_actions]
                finite = np.flatnonzero(np.isfinite(logits)).tolist()
                scores = sorted(finite, key=lambda i: (-float(logits[i]), i))
                if action != scores[0]:
                    raise RuntimeError("Action differs from stable greedy legal argmax")
                encoded = arrays_sha((sample.types, sample.raw, sample.rel, sample.edges, sample.cond,
                                      sample.history, sample.ban_cards))
                record = {"decision": decisions[seed], "kind": int(frame.kind), "step": frame.step_id,
                          "observation": frame_hash(frame), "encoded": encoded, "action": int(action),
                          "legal": finite, "top": [[i, float(logits[i])] for i in scores[:3]],
                          "logits": arrays_sha((logits,)), "batch": policy.last_batch,
                          "batch_row": row, "version": weight_version}
                traces[seed].write(json.dumps(record, separators=(",", ":")) + "\n")

            def on_terminal(env, frame):
                seed = active[env]
                traces[seed].write(json.dumps({"terminal": frame_hash(frame), "steps": decisions[seed]}) + "\n")

            result, path = evaluate(panel, policy, tok, hosts, tag="result", out_dir=out,
                                    policy_info=task | {"gpu": gpu, "checkpoint_sha256": chk["sha256"],
                                                        "protocol_sha256": protocol_sha, "version": version},
                                    reset_flags=settings["reset_flags"], max_batch=n,
                                    max_episode_decisions=settings["decision_cap"],
                                    round_budget_s=plan["compute"]["round_budget_seconds"],
                                    on_job=on_job, on_policy_step=on_policy_step, on_terminal_frame=on_terminal)
    finally:
        policy.close()
        for host in hosts:
            host.close()
    if result.partial or {row["seed"] for row in result.episodes} != set(panel.seeds) or len(result.episodes) != n:
        raise RuntimeError("D0 result did not complete the entire registered diagnostic roster")
    if any(row["result"] in ("error", "aborted", "lost", "overflow") for row in result.episodes):
        raise RuntimeError("D0 has an invalid-action, Host or infrastructure failure that needs review")
    receipt = {"result": str(path), "result_sha256": digest(path), "task": task, "gpu": gpu,
               "trace_sha256": {seed: digest(out / f"{seed}.jsonl") for seed in panel.seeds}}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("index", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.protocol, args.sha256, args.index, args.output)
