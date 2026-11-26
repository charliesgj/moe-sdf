"""Create the two figures used by the submission from the saved paired results."""
import csv
import json
import os
from pathlib import Path

import numpy as np
import trimesh

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw_mesh(ax, mesh, frame, bounds):
    right, up, direction = frame
    # Orthographic depth buffer. Large triangles on the sources can pass in
    # front of small triangles; sorting faces by mean depth creates false seams.
    (xmin, xmax), (ymin, ymax) = bounds
    scale = 600 / max(xmax-xmin, ymax-ymin)
    width, height = int(np.ceil((xmax-xmin)*scale))+1, int(np.ceil((ymax-ymin)*scale))+1
    vertices = np.column_stack([(mesh.vertices @ right-xmin)*scale, (mesh.vertices @ up-ymin)*scale,
                                mesh.vertices @ direction])
    image = np.ones((height, width, 3))
    depth = np.full((height, width), -np.inf)
    light = .45 * direction - .35 * right + .82 * up
    illumination = .45 + .55 * np.clip(mesh.face_normals @ light, 0, 1)
    colors = np.clip(illumination[:, None] * np.array([.48, .75, .80]) + .08, 0, 1)
    for index in np.flatnonzero(mesh.face_normals @ direction > 0):
        a, b, c = vertices[mesh.faces[index]]
        corners = np.array([a[:2], b[:2], c[:2]])
        x0, y0 = np.maximum(0, np.floor(corners.min(axis=0)).astype(int))
        x1, y1 = np.minimum([width-1, height-1], np.ceil(corners.max(axis=0)).astype(int))
        yy, xx = np.ogrid[y0:y1+1, x0:x1+1]
        u, v = b-a, c-a
        det = u[0]*v[1]-u[1]*v[0]
        if abs(det) < 1e-12:
            continue
        s = ((xx-a[0])*v[1]-(yy-a[1])*v[0])/det
        t = (u[0]*(yy-a[1])-u[1]*(xx-a[0]))/det
        z = a[2]+s*u[2]+t*v[2]
        layer = depth[y0:y1+1, x0:x1+1]
        visible = (s >= 0) & (t >= 0) & (s+t <= 1) & (z > layer)
        layer[visible] = z[visible]
        image[y0:y1+1, x0:x1+1][visible] = colors[index]
    ax.imshow(image, extent=(xmin, xmax, ymin, ymax), origin="lower", interpolation="bilinear")
    ax.set(xlim=bounds[0], ylim=bounds[1], aspect="equal")
    ax.set_axis_off()


def main():
    cells = list(csv.DictReader((OUT / "cells.csv").open()))
    ids = ["40311", "1536353", "472082"]
    colors = ["#a05332", "#087575", "#3e6692"]
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.15), layout="constrained")
    for ax, metric, label in zip(axes, ("coverage_p95", "mae"), ("95th-percentile anchor distance", "Common-profile SDF MAE")):
        for oid, color in zip(ids, colors):
            for seed in (0, 1, 2):
                pair = {r["method"]: float(r[metric]) for r in cells if r["object"] == oid and int(r["seed"]) == seed}
                ax.plot([0, 1], [pair["random"], pair["fps"]], "o-", color=color, lw=1.3, ms=4,
                        alpha=.85, label=oid if seed == 0 else None)
        ax.set_xticks([0, 1], ["Random", "FPS"])
        ax.set(xlim=(-.2, 1.2), title=label)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#d7dfe0", lw=.6)
    axes[0].legend(title="Thingi10K file", fontsize=7, title_fontsize=7, loc="best")
    fig.savefig(OUT / "anchor-pairs.png", dpi=180)
    plt.close(fig)

    registry = json.loads((ROOT / "runs/multiseed-step8/selected_frozen.json").read_text())
    fig, axes = plt.subplots(2, 3, figsize=(8.1, 4.3))
    direction = np.array([.53, -.62, .58])
    direction /= np.linalg.norm(direction)
    right = np.cross([0., 0., 1.], direction)
    right /= np.linalg.norm(right)
    up = np.cross(direction, right)
    for row, oid in enumerate(["1536353", "40311"]):
        paths = [ROOT / "data/prepared/topology-stability-step6" / oid / "ground_truth_normalized.ply"]
        for family in ("mlp", "learned"):
            c = next(c for c in registry if c["object_id"] == oid and c["seed"] == 1 and c["family"] == family)
            paths.append(ROOT / c["geometry_out"] / "selected-r128.ply")
        meshes = [trimesh.load_mesh(p, process=False) for p in paths]
        limits = []
        for vec in (right, up):
            all_proj = np.concatenate([m.vertices @ vec for m in meshes])
            pad = .045*(np.ptp(all_proj)+.01)
            limits.append([all_proj.min()-pad, all_proj.max()+pad])
        for ax, mesh in zip(axes[row], meshes):
            draw_mesh(ax, mesh, (right, up, direction), limits)
            ax.text(.5, -.005, f"{mesh.body_count} component{'s' if mesh.body_count != 1 else ''}    Euler {mesh.euler_number}",
                    ha="center", va="top", transform=ax.transAxes, fontsize=8, color="#30464a")
        axes[row, 0].text(-.05, .5, f"#{oid}", rotation=90, ha="right", va="center", transform=axes[row, 0].transAxes)
    for ax, title in zip(axes[0], ("Source", "Global MLP", "Distance-modulated MoE")):
        ax.set_title(title, fontsize=10)
    fig.subplots_adjust(left=.09, right=.98, top=.9, bottom=.08, hspace=.25, wspace=.09)
    fig.savefig(OUT / "reconstruction-pair.png", dpi=195)
    plt.close(fig)


if __name__ == "__main__":
    main()
