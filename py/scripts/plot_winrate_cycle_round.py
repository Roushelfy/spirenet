"""Render equal-opportunity screening curves on four training cost axes."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import runpy

from scripts.winrate_fixed_pair import freeze, reference
from scripts.winrate_shards import digest, read


def plot(folder: Path, style_path: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    source = folder / "screen-curves.csv"
    screening = folder / "screening/scored.json"
    manifest = folder / "screen-curve-exports.json"
    inputs = {"source": reference(source), "screening": reference(screening), "style": reference(style_path)}
    if manifest.exists():
        result = read(manifest)
        artifacts = [*result["outputs"].values(), result["preview"]]
        if (any(result[key] != value for key, value in inputs.items())
                or any(digest(Path(ref["path"])) != ref["sha256"] for ref in artifacts)):
            raise ValueError("Frozen screening curves or their inputs changed")
        return result
    plan = read(folder / "protocol.json")
    scores = read(screening)["results"]
    with source.open() as stream:
        rows = list(csv.DictReader(stream))
    scored = defaultdict(list)
    for row in rows:
        if not row["screen_games"]:
            continue
        key = row["policy"] + "-" + row["milestone"]
        result = scores[key]
        if int(row["screen_wins"]) != result["wins"] or int(row["screen_games"]) != 256 or result["games"] != 256:
            raise ValueError(f"{key} differs from the verified screening result")
        scored[row["policy"]].append(row)
    if set(scored) != {row["id"] for row in plan["tasks"]} or any(len(rows) != 3 for rows in scored.values()):
        raise ValueError("Every trajectory must include three scored checkpoints")
    axes = (
        ("local_decisions", "New environment decisions (millions)", 1e6),
        ("unique_applied_value_rows", "Unique applied value rows (millions)", 1e6),
        ("applied_value_exposures", "Applied value exposures (millions)", 1e6),
        ("allocated_gpu_hours", "Allocated training GPU-hours", 1.0),
    )
    style = runpy.run_path(str(style_path))
    style["apply_nature_style"](matplotlib)
    matplotlib.rcParams["savefig.bbox"] = None
    palette = style["WONG_PALETTE"]
    fig, panels = plt.subplots(2, 2, sharey=True, figsize=style["figure_size"]("double", 115))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.12, top=0.83, wspace=0.12, hspace=0.45)
    methods = {row["id"]: (palette[color], marker) for row, color, marker in
               zip(plan["arms"], ("black", "blue", "vermillion"), ("o", "s", "^"))}
    refs = {key: (label, dash) for key, label, dash in (
        ("working-parent", "Working parent", "--"), ("C-anchor", "C-anchor", ":"),
    ) if key in scores}
    for index, (ax, (field, label, scale)) in enumerate(zip(panels.flat, axes, strict=True)):
        style["style_axes"](ax)
        style["add_panel_label"](ax, "abcd"[index], x=0, y=1.035)
        ax.set_xlabel(label)
        if index % 2 == 0:
            ax.set_ylabel("Screening win rate (%)")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        for key, (_, dash) in refs.items():
            ax.axhline(100 * scores[key]["wins"] / 256, linestyle=dash, color=palette["grey"], linewidth=0.75)
        for policy, records in scored.items():
            ordered = sorted(records, key=lambda row: int(row["local_decisions"]))
            color, marker = methods[policy.rsplit("-", 1)[0]]
            ax.plot([float(row[field]) / scale for row in ordered],
                    [100 * int(row["screen_wins"]) / 256 for row in ordered],
                    color=color, marker=marker, alpha=0.72, linewidth=0.85, markersize=3.25)
    guides = [Line2D([0], [0], color=color, marker=marker, label=recipe)
              for recipe, (color, marker) in methods.items()]
    guides.extend(Line2D([0], [0], color=palette["grey"], linestyle=dash, label=label)
                  for label, dash in refs.values())
    fig.legend(handles=guides, ncol=3, loc="upper center", bbox_to_anchor=(0.53, 0.98), frameon=False)
    output = {}
    for extension in ("svg", "pdf", "png"):
        path = folder / f"screen-curves.{extension}"
        fig.savefig(path, dpi=300)
        output[extension] = reference(path)
    preview = folder / "screen-curves-preview.png"
    fig.savefig(preview, dpi=150)
    plt.close(fig)
    if "<text" not in (folder / "screen-curves.svg").read_text():
        raise ValueError("The learning-curve SVG lost editable text")
    report = inputs | {"visible_curve_points": sum(len(points) for points in scored.values()),
                       "outputs": output, "preview": reference(preview)}
    freeze(manifest, report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("round_folder", type=Path)
    p.add_argument("style", type=Path)
    args = p.parse_args()
    print(plot(args.round_folder, args.style)["preview"])
