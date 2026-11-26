"""Plot matched ShapeNet reconstruction errors for the two query distributions."""
import argparse
import json
import os
from pathlib import Path
import runpy

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


def plot(run):
    summary = json.loads((run / "summary.json").read_text())
    rows = {(r["category"], r["seed"], r["method"]): r for r in summary["results"]}
    categories = list(dict.fromkeys(c for c, _, _ in rows))
    seeds = sorted({s for _, s, _ in rows})
    colors = ["#0b645f", "#b95923", "#4c62a1"]
    fig, axes = plt.subplots(1, 2, figsize=(7.9, 2.45), sharex=True, sharey=True)
    spans = []
    for ax, metric, name in zip(axes, ("mae", "broad_near_mae"), ("Common query mixture", "Broad near-surface queries")):
        ax.axvline(0, color="#686f70", lw=1)
        for i, seed in enumerate(seeds):
            diffs = [100*(rows[c, seed, "learned"][metric] / rows[c, seed, "mlp"][metric] - 1) for c in categories]
            spans.extend(abs(v) for v in diffs)
            pos = np.arange(len(categories)) + (i-1)*.19
            ax.scatter(diffs, pos, s=28, c=colors[i], marker=("o","s","^")[i], label=f"Seed {seed}", zorder=3)
        ax.set_title(name, fontsize=11, fontweight="bold", color="#172e38", pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=.6, color="#d6dfdf")
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#a7b3b4")
        ax.tick_params(length=0, labelsize=9, pad=4)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
    extent = max(spans) * 1.12
    axes[0].set(xlim=(-extent, extent), yticks=range(len(categories)),
                yticklabels=[s.title() for s in categories], ylim=(len(categories)-.55,-.45))
    fig.supxlabel("MoE change in MAE relative to the paired MLP (%)", y=.16, fontsize=10, color="#172e38")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(seeds),
               frameon=False, fontsize=8.5, handletextpad=.25, columnspacing=1.3, borderaxespad=0)
    fig.subplots_adjust(left=.137, right=.98, top=.86, bottom=.31, wspace=.2)
    fig.savefig(run / "paired-errors.png", dpi=220, facecolor="white")
    plt.close(fig)


def mesh_comparison(run):
    protocol = json.loads((run / "protocol.json").read_text())
    rows = [(i, obj["category"].title()) for i, obj in enumerate(protocol["objects"], 1)]
    draw_comparison(run, rows, "ShapeNetCore v2 reconstructions", run / "reconstructions-local.png",
                    (.49,.56,.67), (0.,1.,0.))


def draw_comparison(run, rows, title, destination, camera, up_axis):
    import trimesh
    root = Path(__file__).resolve().parents[2]
    draw_mesh = runpy.run_path(str(root / "runs/anchors-step10/figures.py"))["draw_mesh"]
    fig, axes = plt.subplots(len(rows), 3, figsize=(8.1, 6.8), squeeze=False)
    direction = np.array(camera)
    direction /= np.linalg.norm(direction)
    right = np.cross(up_axis, direction)
    right /= np.linalg.norm(right)
    up = np.cross(direction, right)
    for i, (number, label) in enumerate(rows):
        directory = run / f"object-{number}"
        with np.load(directory / "data/mesh.npz") as source:
            meshes = [trimesh.Trimesh(vertices=source["vertices"], faces=source["faces"], process=False)]
        for name in ("mlp", "learned"):
            path = directory / f"{name}-s1/selected.ply"
            meshes.append(trimesh.load_mesh(path, process=False) if path.exists() else None)
        bounds = []
        for vec in (right, up):
            coords = np.concatenate([m.vertices @ vec for m in meshes if m is not None])
            pad = .075*np.ptp(coords)
            bounds.append((coords.min()-pad, coords.max()+pad))
        for ax, mesh in zip(axes[i], meshes):
            if mesh is None:
                ax.set_axis_off()
                ax.text(.5,.5,"No zero crossing", ha="center", transform=ax.transAxes)
                continue
            draw_mesh(ax, mesh, (right, up, direction), bounds)
            noun = "component" if mesh.body_count == 1 else "components"
            ax.text(.5, -.015, f"{mesh.body_count} {noun}   ·   Euler {mesh.euler_number}", ha="center",
                    va="top", fontsize=8, color="#40585b", transform=ax.transAxes)
    for ax, name in zip(axes[0], ("Source", "Global MLP", "Learned-distance MoE")):
        ax.set_title(name, fontweight="bold", color="#172e38", fontsize=11)
    fig.suptitle(title, x=.53, y=.977, fontsize=16, fontweight="bold", color="#172e38")
    fig.text(.53,.027,"Seed 1   ·   128³ extraction   ·   Same view and scale within each row",
             ha="center", fontsize=9, color="#40585b")
    fig.subplots_adjust(left=.105,right=.98,top=.865,bottom=.095,wspace=.10,hspace=.25)
    for i, (number, label) in enumerate(rows):
        row = axes[i,0].get_position(original=True)
        fig.text(.07, row.y0 + row.height/2, label, rotation=90,
                 ha="center", va="center", fontsize=10, fontweight="bold", color="#172e38")
    fig.savefig(destination, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--meshes", action="store_true", help="Also render the local authorized meshes at seed 1")
    args = parser.parse_args()
    plot(args.run)
    if args.meshes:
        mesh_comparison(args.run)
