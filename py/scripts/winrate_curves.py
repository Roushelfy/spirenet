"""Join verified development scores to exact training budgets and export the learning curves."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import runpy
import subprocess

from scripts.winrate_shards import atomic_json, digest, load_panel, read


def train_allocations(phase: Path) -> tuple[dict, list[str]]:
    names = [line.split("\t", 1)[0] for line in (phase/"train-index.tsv").read_text().splitlines()]
    journal = phase/"job-submissions.jsonl"
    if journal.is_file():
        jobs = [row["job"] for row in map(json.loads, journal.read_text().splitlines())
                if row["kind"] in ("training", "training_recovery")]
    else:
        jobs = [(phase/"train.job").read_text().strip()]
    output = subprocess.run(
        ["sacct", "-n", "-X", "-P", "-j", ",".join(jobs), "--format=JobID,Start,End,AllocTRES%200"],
        text=True, check=True, capture_output=True, env={**os.environ,"TZ":"UTC"},
    ).stdout
    allocations = defaultdict(list)
    for line in output.splitlines():
        job, start, end, resources = line.split("|")[:4]
        index = job.partition("_")[2]
        if not index.isdecimal() or start == "Unknown":
            continue
        if end == "Unknown":
            raise ValueError(f"training allocation {job} has no end time")
        gpu = next((int(part.split("=")[1]) for part in resources.split(",") if part.startswith("gres/gpu=")),0)
        if gpu < 1:
            raise ValueError(f"training allocation {job} has no recorded GPU")
        lo, hi = (datetime.fromisoformat(value).replace(tzinfo=timezone.utc).timestamp()
                  for value in (start, end))
        allocations[names[int(index)]].append((lo,hi,gpu,job))
    if allocations.keys() != set(names):
        raise ValueError(f"incomplete training allocation history in {phase}")
    return allocations, output.splitlines()


def training_points(phase: Path, allocations: dict) -> dict:
    protocol = read(phase/"protocol.json")
    points = {}
    for run, intervals in allocations.items():
        folder = phase/"train"/run
        checkpoints = {}
        for item in protocol["milestones"]:
            path = folder/"ckpt"/f"{item['id']}.json"
            receipt = read(path)
            if receipt["decisions"] != item["decisions"]:
                raise ValueError(f"{path} differs from its declared decision budget")
            key = receipt["version"], receipt["updates"], receipt["samples_seen"]
            if key in checkpoints:
                raise ValueError(f"{run} contains ambiguous milestone counters")
            checkpoints[key] = receipt, path
        exposures = defaultdict(int)
        matched = set()
        with (folder/"metrics.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["kind"] == "learner":
                    for mode, detail in row["optimization_modes"]["modes"].items():
                        exposures[mode] += detail["applied_exposures"]["policy"]
                elif row["kind"] == "checkpoint" and row["reason"] == "final":
                    key = row["version"], row["updates"], row["samples_seen"]
                    if key not in checkpoints:
                        continue
                    if key in matched:
                        raise ValueError(f"{run} has duplicate final checkpoint events for a milestone")
                    matched.add(key)
                    receipt, path = checkpoints[key]
                    t = row["t"]
                    if not any(lo-2 <= t <= hi+2 for lo,hi,_,_ in intervals):
                        raise ValueError(f"{path} was not saved within a recorded training allocation")
                    hours = sum(max(0,min(t,hi)-lo)*gpu for lo,hi,gpu,_ in intervals)/3600
                    points[receipt["sha256"]] = {
                        "run":run, "phase":protocol["phase"], "decisions":receipt["decisions"],
                        "policy_exposures":sum(exposures.values()), "combat_policy_exposures":exposures["combat"],
                        "macro_policy_exposures":exposures["macro"], "training_gpu_hours":hours,
                        "checkpoint_sha256":receipt["sha256"], "checkpoint_receipt":str(path),
                    }
        if matched != checkpoints.keys():
            raise ValueError(f"{run} lacks exact milestone events")
    return points


def result_episodes(row: dict, registration: dict) -> list[dict]:
    if "result" in row:
        record = read(Path(row["result"]))
        if (record["partial"] or record["policy"]["panel_sha256"] != registration["sha256"]
                or record["policy"]["checkpoint_sha256"] != row["sha256"]):
            raise ValueError("P2 evaluation receipt does not match the selected policy")
        return record["episodes"]
    episodes = []
    for receipt in row["result_receipts"]:
        path = Path(receipt["path"])
        if digest(path) != receipt["sha256"]:
            raise ValueError(f"scored receipt {path} changed after selection")
        record = read(path)
        if record["panel_sha256"] != registration["sha256"] or record["checkpoint"]["sha256"] != row["sha256"]:
            raise ValueError(f"{path} differs from its selected policy and panel")
        episodes.extend(record["episodes"])
    return episodes


def validate_score(row: dict, registration: dict, panel_seeds: set[str]) -> None:
    episodes = result_episodes(row,registration)
    if ({x["seed"] for x in episodes} != panel_seeds or len(episodes) != len(panel_seeds)
            or len(episodes) != row["games"] or sum(x["result"]=="win" for x in episodes) != row["wins"]):
        raise ValueError("scored games, seeds or win count changed")


def collect(phase: Path) -> tuple[list[dict], dict]:
    selection_path=phase/"selection.json"
    selection=read(selection_path)
    protocol=read(phase/"protocol.json")
    study=phase.parent
    screen=protocol["screening_panel"]
    screen_seeds=set(load_panel(screen)["seeds"])
    a0=read(study/"p2/selection.json")["a0"]
    validate_score(a0,screen,screen_seeds)
    stage=protocol["phase"].lower()
    if stage == "p2":
        curves=[{**checkpoint,"recipe":recipe["recipe"],"training_seed":row["training_seed"]}
                for recipe in selection["ranking"] for row in recipe["training_runs"] for checkpoint in row["checkpoints"]]
        ranked={}
    else:
        curves=selection["screening_curves"]
        ranked={row["sha256"]:row for row in selection["ranking_curves"] if row["recipe"]!="A0"}
    points, slurm = {}, []
    paths=(study/"p3",phase) if stage=="p4" else (phase,)
    for path in paths:
        allocations, raw=train_allocations(path)
        values=training_points(path,allocations)
        if points.keys() & values.keys():
            raise ValueError("training checkpoints overlap across replication phases")
        points.update(values)
        slurm.extend(raw)
    if points.keys() != {row["sha256"] for row in curves}:
        raise ValueError("the score table and completed training milestones disagree")
    rank_panel=protocol.get("ranking_panel")
    rank_seeds=set(load_panel(rank_panel)["seeds"]) if ranked else set()
    values=[]
    for point in curves:
        validate_score(point,screen,screen_seeds)
        training=points[point["sha256"]]
        if training["run"] != f"{point['recipe']}-{point['training_seed']}" or training["decisions"] != point["decisions"]:
            raise ValueError("score row does not match the training budget and replicate")
        rank=ranked.get(point["sha256"])
        if rank:
            validate_score(rank,rank_panel,rank_seeds)
        values.append({
            **training,"recipe":point["recipe"],"training_seed":point["training_seed"],"milestone":point["label"],
            "screen_wins":point["wins"],"screen_games":point["games"],"screen_win_rate":point["wins"]/point["games"],
            "ranking_wins":rank["wins"] if rank else None,"ranking_games":rank["games"] if rank else None,
        })
    return values, {
        "phase":protocol["phase"],"selection":{"path":str(selection_path),"sha256":digest(selection_path)},
        "screening_panel":screen,"ranking_panel":rank_panel,"a0_wins":a0["wins"],"a0_games":a0["games"],
        "a0_result":{"path":a0["result"],"sha256":digest(Path(a0["result"]))},
        "slurm_records":slurm,
        "gpu_measure":"UTC Slurm GPU allocation intervals clipped at the matching checkpoint-save event.",
        "exposure_measure":"Cumulative applied policy row exposures logged by the optimizer, including repeat exposures.",
        "screening_role":"Descriptive within-run trends on the common development panel. Ranking scores have separate rows only where shortlisted.",
    }


def render(rows: list[dict], evidence: dict, style_path: Path, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    style=runpy.run_path(str(style_path))
    style["apply_nature_style"](matplotlib)
    matplotlib.rcParams["savefig.bbox"]=None
    palette=style["WONG_PALETTE"]
    recipes=sorted({row["recipe"] for row in rows}, key=lambda tag:(tag!="A1-ref",tag))
    colours=[palette[name] for name in ("black","blue","bluish_green","vermillion","reddish_purple","orange")]
    markers=("o","s","^","D","P","v")
    if len(recipes)>len(markers):
        raise ValueError("too many recipes for a readable shared key")
    groups=defaultdict(list)
    for row in rows:
        groups[row["recipe"],row["training_seed"]].append(row)
    fig, axes=plt.subplots(1,3,sharey=True,figsize=style["figure_size"]("double",62),layout=None)
    axes[0].set_ylabel("Screening wins (%)")
    fig.subplots_adjust(left=.082,right=.985,bottom=.20,top=.79,wspace=.19)
    x_axes=[
        ("decisions","Environment decisions (M)",1e6),("policy_exposures","Applied policy row exposures (M)",1e6),
        ("training_gpu_hours","Allocated training GPU-hours",1),
    ]
    baseline=100*evidence["a0_wins"]/evidence["a0_games"]
    for letter,ax,(field,label,divisor) in zip("abc",axes,x_axes,strict=True):
        style["style_axes"](ax)
        style["add_panel_label"](ax,letter,x=0,y=1.06)
        ax.axhline(baseline,color=palette["grey"],linestyle="--",linewidth=.70,zorder=0)
        ax.set_xlabel(label)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        if field=="decisions":
            ax.set_xticks(sorted({row[field]/divisor for row in rows}))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        for (recipe,_), values in groups.items():
            i=recipes.index(recipe)
            ordered=sorted(values,key=lambda row:row["decisions"])
            ax.plot([r[field]/divisor for r in ordered],[100*r["screen_win_rate"] for r in ordered],
                    color=colours[i],marker=markers[i],alpha=.72,linewidth=.8,markersize=2.7)
    handles=[Line2D([0],[0],color=colours[i],marker=markers[i],label=recipe,linewidth=1)
             for i,recipe in enumerate(recipes)]
    handles.append(Line2D([0],[0],color=palette["grey"],linestyle="--",label="Released A0",linewidth=.8))
    fig.legend(handles=handles,ncol=len(handles),loc="upper center",bbox_to_anchor=(.5,.99),columnspacing=1.2)
    fig.savefig(out/"learning-curves.svg",bbox_inches=None)
    fig.savefig(out/"learning-curves.pdf",bbox_inches=None)
    fig.savefig(out/"learning-curves.png",dpi=300,bbox_inches=None)
    fig.savefig(out/"learning-curves-preview.png",dpi=180,bbox_inches=None)
    plt.close(fig)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--style",type=Path,required=True)
    args=parser.parse_args()
    rows, evidence=collect(args.phase)
    args.out.mkdir(parents=True,exist_ok=True)
    path=args.out/"learning-curves.csv"
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows,key=lambda row:(row["recipe"],row["training_seed"],row["decisions"])))
    render(rows,evidence,args.style,args.out)
    evidence["data_sha256"]=digest(path)
    evidence["visual_source_sha256"]=digest(Path(__file__))
    evidence["style_sha256"]=digest(args.style)
    atomic_json(args.out/"learning-curves-evidence.json",evidence)
    print(f"Exported {len(rows)} verified checkpoint points to {args.out}")


if __name__=="__main__":
    main()
