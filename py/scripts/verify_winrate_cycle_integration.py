"""Check a winning fixed pair's EMA export against real archived Advisor inputs."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from scripts.verify_specialist_resume import require_equal
from scripts.winrate_fixed_pair import freeze, reference
from scripts.winrate_shards import digest, read
from spire.evalpanel import load_policy_net
from spire.specialists import RoutedSpireNet
from spire.tokenize import Sample, batch_to


def verify(root: Path, advisor: Path, archive: Path) -> dict:
    decision_path = root / "confirmation/decision.json"
    result = read(decision_path)
    if result["decision"] != "integration_required":
        raise ValueError("Inference integration for promotion requires the registered final test to pass")
    model = result["candidate"]
    checkpoint = Path(model["checkpoint"])
    if digest(checkpoint) != model["sha256"]:
        raise ValueError("Winning checkpoint changed after confirmation")
    fixture = archive / "archived-inputs-and-expected.npz"
    if digest(fixture) != read(archive / "reference.json")["input_sha256"]:
        raise ValueError("Archived real inference input identity changed")
    folder = root / "confirmation/integration"
    folder.mkdir(exist_ok=True)
    export = folder / f"IRONCLAD-C-cycle-v{model['version']}-ema.pt"
    source = torch.load(checkpoint, map_location="cpu", weights_only=True)
    published = {"ema": source["ema"], "config": source["config"], "extra": source["extra"],
                 "counters": source["counters"]}
    if not export.exists():
        tmp = export.with_suffix(".pt.tmp")
        torch.save(published, tmp)
        tmp.replace(export)
    exact = require_equal(published, torch.load(export, map_location="cpu", weights_only=True), "EMA export")
    del source, published
    parity = compare_export(checkpoint, export, fixture, advisor, model["version"])
    report = {"passed": True, "confirmation": reference(decision_path), "checkpoint": reference(checkpoint),
              "export": reference(export), "export_exact_tensors": exact, "advisor_loader": reference(advisor / "server/infer.py"),
              "fixture": reference(fixture), "new_rollout_games": 0} | parity
    freeze(folder / "result.json", report)
    return report


def compare_export(checkpoint: Path, export: Path, fixture: Path, advisor: Path, expected_version: int) -> dict:
    from infer import attach_score_hook, load_model

    loaded = load_model(export, device=torch.device("cpu"), weights="ema", vocab_dir=advisor / "vocab")
    native, tokenizer, version, extra = load_policy_net(
        checkpoint, device="cpu", vocab_path=loaded.vocab_path, catalog_path=loaded.catalog_path,
    )
    if (not isinstance(native, RoutedSpireNet) or loaded.macro_net is None
            or loaded.version != expected_version or loaded.version != version
            or loaded.reset_flags != extra["actor_reset_flags"] or loaded.reset_flags != 15131
            or loaded.tok.config.rules_mode != tokenizer.config.rules_mode):
        raise ValueError("Advisor routing/RESET contract differs from the confirmed policy")
    native_scores = {name: attach_score_hook(expert) for name, expert in native.experts.items()}
    matches, errors = Counter(), Counter()
    with np.load(fixture, allow_pickle=False) as data, torch.inference_mode():
        count = sum(name.endswith("_types") for name in data.files)
        for index in range(count):
            p = f"{index}_"
            sample = Sample(*(data[p + key] for key in ("types", "raw", "rel", "edges", "cond")),
                            tuple(data[p + "counts"]), data[p + "history"], data.get(p + "ban_cards"))
            combat = bool(native.combat_rows(tokenizer, [sample])[0])
            mode = "combat" if combat else "macro"
            expert = loaded.net_for(sample)
            if expert is not (loaded.net if combat else loaded.macro_net):
                raise ValueError(f"Advisor selected the wrong expert on archived sample {index}")
            orig = native.forward_samples(tokenizer, [sample], torch.device("cpu"))
            actual = expert(batch_to(loaded.tok.collate([sample]), loaded.device, non_blocking=False))
            expected_logits = orig["logits"][0, :sample.n_actions]
            got_logits = actual["logits"][0, :sample.n_actions]
            legal = torch.isfinite(expected_logits)
            if not torch.equal(legal, torch.isfinite(got_logits)) or expected_logits.argmax() != got_logits.argmax():
                raise ValueError(f"Advisor legal mask or greedy action differs on archived sample {index}")
            errors["legal_logits"] = max(errors["legal_logits"], float((expected_logits[legal]-got_logits[legal]).abs().max()))
            baseline = native_scores[mode][0].reshape(1, -1)[0, :sample.n_actions]
            unmasked = loaded.raw_score_box[0].reshape(1, -1)[0, :sample.n_actions]
            errors["unmasked_logits"] = max(errors["unmasked_logits"], float((baseline - unmasked).abs().max()))
            for field in ("value", "pwin_logit", "floors_pred", "hp_pred"):
                errors[field] = max(errors[field], float((orig[field] - actual[field]).abs().max()))
            matches[mode] += 1
    if not all(matches[key] for key in ("combat", "macro")) or max(errors.values()) > 2e-6:
        raise ValueError(f"Advisor EMA forward parity failed: {errors}")
    return {"matches": dict(matches), "max_absolute_errors": dict(errors), "legal_masks_equal": True,
            "greedy_actions_equal": True, "reset_flags": loaded.reset_flags}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("advisor", type=Path)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    print(verify(args.root, args.advisor, args.archive)["export"])
