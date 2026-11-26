"""Compare the original and replication cohorts with equal weight per object."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import runpy
from statistics import fmean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METHODS = ("mlp", "learned")
ERRORS = ("mae", "broad_near_mae")
METRICS = (*ERRORS, "median_cpu_ms")
DATASETS = {"Thingi10K/Thingi10K": "Thingi10K", "ShapeNet/ShapeNetCore": "ShapeNetCore v2"}


def read(path):
    return json.loads(path.read_text())


def original_thingi(path):
    with path.open() as handle:
        return [{"model_id": r["object_id"], "category": "#" + r["object_id"],
                 "method": r["family"], "seed": int(r["seed"]), "mae": float(r["primary_mae"]),
                 "broad_near_mae": float(r["broad_near_mae"]), "median_cpu_ms": float(r["forward_ms_per_1024"]),
                 "topology_match": r["topology_matches128"] == "True"} for r in csv.DictReader(handle)
                if r["family"] in METHODS and r["status"] == "complete"]


def change(baseline, learned):
    return 100 * (learned / baseline - 1)


def summarize_objects(rows, dataset, cohort):
    objects = []
    for oid in dict.fromkeys(r["model_id"] for r in rows):
        cells = [r for r in rows if r["model_id"] == oid]
        fits = {(r["method"], r["seed"]): r for r in cells}
        if len(cells) != 6 or set(fits) != {(m, s) for m in METHODS for s in (0,1,2)}:
            raise ValueError(f"Incomplete paired measurements for {oid}")
        item = {"dataset": dataset, "cohort": cohort, "model_id": oid, "label": cells[0]["category"]}
        for m in METHODS:
            values = [fits[m, s] for s in (0,1,2)]
            item[m] = {k: fmean(v[k] for v in values) for k in METRICS}
            item[m]["topology_matches"] = sum(v["topology_match"] for v in values)
        item["change_pct"] = {k: change(item["mlp"][k], item["learned"][k]) for k in ERRORS}
        item["lower_pairs"] = {k: sum(fits["learned",s][k] < fits["mlp",s][k] for s in (0,1,2)) for k in ERRORS}
        objects.append(item)
    return objects


def aggregate(objects):
    result = {"object_count": len(objects), "paired_cells": 3*len(objects)}
    for method in METHODS:
        result[method] = {k: fmean(o[method][k] for o in objects) for k in METRICS}
        result[method]["topology_matches"] = sum(o[method]["topology_matches"] for o in objects)
    result["change_pct"] = {k: change(result["mlp"][k], result["learned"][k]) for k in ERRORS}
    result["latency_ratio"] = result["learned"]["median_cpu_ms"] / result["mlp"]["median_cpu_ms"]
    result["lower_pairs"] = {k: sum(o["lower_pairs"][k] for o in objects) for k in ERRORS}
    result["lower_objects"] = {k: sum(o["change_pct"][k] < 0 for o in objects) for k in ERRORS}
    return result


def summarize(run):
    first_thingi = ROOT / "runs/multiseed-step8/test_runs.csv"
    first_shape = ROOT / "runs/shapenet-comparison/summary.json"
    objects = summarize_objects(original_thingi(first_thingi), "Thingi10K", "original")
    objects += summarize_objects(read(first_shape)["results"], "ShapeNetCore v2", "original")
    new = read(run / "summary.json")
    assert new["completed"] == new["planned"] == 36
    protocol = read(run / "protocol.json")
    by_dataset = {}
    for repo, dataset in DATASETS.items():
        ids = {o["model_id"] for o in protocol["objects"] if o["dataset"] == repo}
        rows = [r for r in new["results"] if r["model_id"] in ids]
        objects += summarize_objects(rows, dataset, "replication")
        all_objects = [o for o in objects if o["dataset"] == dataset]
        original = [o for o in all_objects if o["cohort"] == "original"]
        replication = [o for o in all_objects if o["cohort"] == "replication"]
        assert len(original) == len(replication) == 3 and len({o["model_id"] for o in all_objects}) == 6
        new_cohort = aggregate(replication)
        by_dataset[dataset] = {"original": aggregate(original), "replication": new_cohort,
            "all_six": aggregate(all_objects), "common_mae_gain_replicated": new_cohort["change_pct"]["mae"] < 0}
    files = {"plan": HERE / "plan.json", "original_thingi": first_thingi, "original_shape": first_shape,
             "replication_summary": run / "summary.json", "replication_audit": run / "audit.json"}
    return {"datasets": by_dataset, "objects": objects, "source_sha256":
            {name: hashlib.sha256(path.read_bytes()).hexdigest() for name,path in files.items()}}


def plot(report, destination):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(7.7, 2.1))
    labels = []
    for idx, (dataset, cohort) in enumerate((d,c) for d in DATASETS.values() for c in ("original","replication")):
        group = [o for o in report["objects"] if o["dataset"] == dataset and o["cohort"] == cohort]
        color = "#244965" if cohort == "original" else "#087575"
        xs = [o["change_pct"]["mae"] for o in group]
        ax.scatter(xs, [idx+j for j in (-.14,0,.14)], s=38, facecolors="white", edgecolors=color, linewidths=1.5)
        ax.scatter(report["datasets"][dataset][cohort]["change_pct"]["mae"], idx, s=48,
                   marker="D", color=color, zorder=3)
        cohort_label = "original" if cohort == "original" else "new objects"
        labels.append(f"{dataset}, {cohort_label}")
    ax.axvline(0, color="#667475", lw=1, zorder=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", lw=.6, color="#d6dfdf")
    ax.set(yticks=range(4),yticklabels=labels,ylim=(3.55,-.55),xlabel="MoE change in common MAE relative to MLP (%)")
    ax.spines[["top","right","left"]].set_visible(False)
    ax.spines["bottom"].set_color("#a7b3b4")
    ax.tick_params(length=0, labelsize=8.8)
    fig.subplots_adjust(left=.30,right=.97,top=.98,bottom=.25)
    fig.savefig(destination, dpi=210, facecolor="white")
    plt.close(fig)


def mesh_panels(run):
    draw = runpy.run_path(str(ROOT / "runs/shapenet-extension/paired_figure.py"))["draw_comparison"]
    records = read(run / "protocol.json")["objects"]
    thingi = [(i, "#" + r["model_id"]) for i,r in enumerate(records,1) if r["dataset"] == "Thingi10K/Thingi10K"]
    shape = [(i, r["category"].title()) for i,r in enumerate(records,1) if r["dataset"] == "ShapeNet/ShapeNetCore"]
    draw(run, thingi, "Thingi10K replication", run / "thingi-reconstructions-local.png", (.53,-.62,.58), (0.,0.,1.))
    draw(run, shape, "ShapeNetCore v2 replication", run / "shape-reconstructions-local.png", (.49,.56,.67), (0.,1.,0.))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--local-meshes", action="store_true", help="Also render the locally authorized source and reconstructed meshes")
    args = parser.parse_args()
    report = summarize(args.run)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.figure:
        plot(report, args.figure)
    if args.local_meshes:
        mesh_panels(args.run)
