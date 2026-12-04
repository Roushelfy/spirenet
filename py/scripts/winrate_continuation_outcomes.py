"""Prepare every registered continuation endpoint and analyze complete paired matrices."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from scripts.winrate_continuation_wave import LABELS, SEEDS, SUITES, freeze_stop
from scripts.winrate_fixed_pair import freeze, reference
from scripts.winrate_shards import digest, load_panel, read, verify_completed
from spire.continuation import ARMS

STAGES = ("screening", "ranking")


def evaluation_models(root: Path, stage: str, *, ready_only: bool = False) -> list[dict]:
    plan = read(root / "protocol.json")
    refs = read(Path(plan["references"]["path"]))
    models = []
    labels = LABELS[1:] if stage == "screening" else LABELS[-1:]
    for run in plan["runs"]:
        for label in labels:
            name = run["name"]
            stop = root / "train" / name / "ckpt" / f"{label}-continuation.json"
            if ready_only and not stop.exists():
                continue
            if ready_only:
                # The stop was hashed before publication and winrate_shards checks the weight file again at launch.
                frozen = read(stop)
            else:
                frozen = freeze_stop(root, name, label, create=False)
            milestone = read(Path(frozen["milestone"]["path"]))
            if (milestone["decisions"] != plan["milestones"][label]
                    or milestone["sha256"] != frozen["checkpoint"]["sha256"]
                    or milestone["checkpoint"] != frozen["checkpoint"]["path"]
                    or frozen["continuation"]["registration_sha256"] != run["branch"]["sha256"]):
                raise ValueError(f"{name} {label} changed its registered stop")
            models.append({
                "recipe": run["arm"], "suite": run["suite"], "training_seed": run["seed"], "label": label,
                **{key: milestone[key] for key in (
                    "checkpoint", "sha256", "version", "decisions", "updates", "samples_seen",
                )},
            })
    for suite, role in plan["reference_roles"].items():
        model = refs["parents"][suite]
        models.append({
            "recipe": role, "suite": suite, "training_seed": None, "label": "fixed",
            "checkpoint": model["path"], "sha256": model["sha256"], "version": model["version"],
        })
    return models


def prepare_tasks(root: Path, stage: str, models: list[dict]) -> dict:
    plan = read(root / "protocol.json")
    panel_ref = plan["panels"][stage]
    panel = load_panel(panel_ref)
    # The archived complete source guards differ from U's registered source guard.
    # Both reference slots were preallocated for this case.
    tasks = []
    for model in models:
        name = model["recipe"]
        if model["training_seed"] is not None:
            name += f"-{model['training_seed']}-{model['label']}"
        for start in range(0, len(panel["seeds"]), plan["evaluation"]["shard_size"]):
            stop = min(start + plan["evaluation"]["shard_size"], len(panel["seeds"]))
            key = f"{name}-{start:05d}"
            tasks.append({
                "id": key, "checkpoint": model, "start": start, "stop": stop,
                "output": str(root / stage / key),
            })
    return {"stage": stage, "panel": panel_ref, "evaluation": plan["evaluation"],
            "protocol_sha256": digest(root / "protocol.json"), "tasks": tasks}


def grid(root: Path, stage: str) -> dict:
    prepared = prepare_tasks(root, stage, evaluation_models(root, stage))
    freeze(root / f"{stage}-jobs.json", prepared)
    return prepared


def frozen_task(root: Path, stage: str, registration: dict, task: dict) -> Path:
    folder = root / "scoring-submissions" / stage
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{task['id']}.json"
    freeze(path, registration | {"tasks": [task]})
    return path


def collect(root: Path, stage: str) -> tuple[dict, dict]:
    prepared = read(root / f"{stage}-jobs.json")
    plan = read(root / "protocol.json")
    if (prepared["protocol_sha256"] != digest(root / "protocol.json")
            or prepared["panel"] != plan["panels"][stage] or prepared["stage"] != stage
            or prepared["evaluation"] != plan["evaluation"]):
        raise ValueError("Development grid changed after registration")
    panel = load_panel(prepared["panel"])
    source_sha = digest(root / "inputs.SHA256SUMS")
    models, episodes, provenance = {}, {}, {}
    for task in prepared["tasks"]:
        model = task["checkpoint"]
        key = (model["recipe"], model["training_seed"], model["label"])
        value = verify_completed(task, panel, prepared["panel"]["sha256"], source_sha)
        if key in models and models[key] != model:
            raise ValueError(f"Evaluation mixed checkpoints for {key}")
        models[key] = model
        records = episodes.setdefault(key, {})
        for row in value["episodes"]:
            if row["seed"] in records:
                raise ValueError(f"Evaluation repeated {row['seed']} for {key}")
            records[row["seed"]] = row
        provenance.setdefault(key, []).append(reference(Path(task["output"]) / "completed.json"))
    vectors, rows = {}, []
    for key, model in models.items():
        if episodes[key].keys() != set(panel["seeds"]):
            raise ValueError(f"{key} does not cover the complete {stage} panel")
        vector = np.array([episodes[key][seed]["result"] == "win" for seed in panel["seeds"]], dtype=np.int8)
        vectors[key] = vector
        rows.append(model | {
            "games": len(vector), "wins": int(vector.sum()), "win_rate": float(vector.mean()),
            "all_outcomes": dict(Counter(row["result"] for row in episodes[key].values())),
            "receipt": provenance[key],
        })
    series = {"panel": prepared["panel"], "evaluations": rows}
    freeze(root / f"{stage}-evidence.json", series)
    return series, vectors


def paired_interval(delta: np.ndarray, seed: int, replicates: int, contrast: int) -> dict:
    """Resample training seeds and shared game seeds independently with all pairings intact."""
    rng = np.random.default_rng(np.random.SeedSequence((seed, contrast)))
    patterns, frequencies = np.unique(delta.T, axis=0, return_counts=True)
    n_runs, n_games = delta.shape
    weights = rng.multinomial(n_runs, np.full(n_runs, 1 / n_runs), size=replicates)
    game_counts = rng.multinomial(n_games, frequencies / n_games, size=replicates)
    score = np.einsum("ri,rj,ij->r", weights, game_counts, patterns.T) / (n_runs * n_games)
    return {
        "seed_differences": dict(zip(map(str, SEEDS), delta.mean(axis=1).tolist(), strict=True)),
        "mean_difference": float(delta.mean()),
        "ci95_paired_training_and_game": np.quantile(score, (0.025, 0.975), method="inverted_cdf").tolist(),
        "positive_seed_differences": int((delta.mean(axis=1) > 0).sum()),
    }


def analyze(root: Path) -> dict:
    plan = read(root / "protocol.json")
    screens, _ = collect(root, "screening")
    ranks, wins = collect(root, "ranking")
    settings = plan["analysis"]
    ref_roles = plan["reference_roles"]
    matrix = {arm: np.stack([wins[arm, seed, settings["endpoint"]] for seed in SEEDS]) for arm in ARMS}
    parent = {suite: wins[role, None, "fixed"] for suite, role in ref_roles.items()}
    contrasts = [
        ("C-UNFREEZE10 minus C-CONT", matrix["C-UNFREEZE10"] - matrix["C-CONT"]),
        *((f"{arm} minus {ref_roles[suite]}", matrix[arm] - parent[suite])
          for suite, arms in SUITES.items() for arm in arms),
        *((f"{arm} minus A1-CONT", matrix[arm] - matrix["A1-CONT"]) for arm in SUITES["C"]),
    ]
    paired = {label: paired_interval(delta, settings["seed"], settings["replicates"], index)
              for index, (label, delta) in enumerate(contrasts)}
    threshold = settings["own_parent_improvement"]
    min_positive = settings["positive_seeds_required"]
    advances = {}
    for suite, arms in SUITES.items():
        for arm in arms:
            own = paired[f"{arm} minus {ref_roles[suite]}"]
            advances[arm] = own["mean_difference"] >= threshold
            if arm == "C-UNFREEZE10":
                primary = paired[settings["primary"]]
                advances[arm] &= primary["mean_difference"] > 0 and primary["positive_seed_differences"] >= min_positive
            else:
                advances[arm] &= own["positive_seed_differences"] >= min_positive
    replacements = {}
    for suite, arms in SUITES.items():
        winner = min((row for row in ranks["evaluations"] if row["recipe"] in arms),
                     key=lambda row: (-row["wins"], row["training_seed"], row["recipe"]))
        frozen = next(row for row in ranks["evaluations"] if row["recipe"] == ref_roles[suite])
        replacements[suite] = {"candidate": winner, "parent": frozen, "strict_improvement": winner["wins"] > frozen["wins"]}
    result = {
        "protocol": reference(root / "protocol.json"), "analysis": settings,
        "screening": reference(root / "screening-evidence.json"), "ranking": reference(root / "ranking-evidence.json"),
        "completed_games": sum(row["games"] for stage in (screens, ranks) for row in stage["evaluations"]),
        "paired_contrasts": paired, "advancement_signals": advances, "research_replacements": replacements,
        "development_only": True,
    }
    if result["completed_games"] != plan["compute"]["development_completed_game_ceiling"]:
        raise ValueError("Development game count differs from the registered complete matrix")
    freeze(root / "result.json", result)
    return result
