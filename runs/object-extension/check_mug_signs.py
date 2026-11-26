"""Evaluate the six frozen mug fits with two solid-angle sign conventions."""
import argparse
import json
from pathlib import Path
from statistics import fmean
import sys

import numpy as np
import torch
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sdf_project.journal import sha256
from sdf_project.mesh_data import PreparedMesh
from sdf_project.models import load_model


def winding_number(mesh, points):
    triangles = np.asarray(mesh.triangles, dtype=np.float64)
    values = []
    for start in range(0, len(points), 64):
        offsets = triangles[None] - points[start:start + 64, None, None, :]
        a, b, c = offsets.transpose(2, 0, 1, 3)
        la, lb, lc = np.linalg.norm(offsets, axis=-1).transpose(2, 0, 1)
        numerator = np.einsum("bfi,bfi->bf", a, np.cross(b, c))
        denominator = la * lb * lc + (a*b).sum(-1)*lc + (b*c).sum(-1)*la + (c*a).sum(-1)*lb
        values.extend(np.arctan2(numerator, denominator).sum(axis=1) / (2*np.pi))
    return np.asarray(values)


def diagnose(run):
    torch.set_num_threads(1)
    np.random.seed(261125)
    box = trimesh.creation.box()
    probes = np.array([[0., .1, -.2], [2., .1, -.2]])
    for expected in (1, -1):
        np.testing.assert_allclose(winding_number(box, probes), [expected, 0], atol=1e-12)
        box.invert()

    protocol = json.loads((run / "protocol.json").read_text())
    index, mug = next((i, o) for i, o in enumerate(protocol["objects"], 1) if o["category"] == "mug")
    directory = run / f"object-{index}"
    mesh = PreparedMesh(directory / "data", mode="train").mesh()
    summary = json.loads((run / "summary.json").read_text())
    shape_ids = {o["model_id"] for o in protocol["objects"] if o["dataset"] == mug["dataset"]}
    rows = [r for r in summary["results"] if r["model_id"] in shape_ids]
    assert len(rows) == 18
    result = {"model_id": mug["model_id"], "primary_summary_sha256": sha256(run / "summary.json"),
              "fresh_queries_sha256": sha256(directory / "fresh-queries.npz"), "profiles": {}}
    with np.load(directory / "fresh-queries.npz") as data:
        for metric, x_key, y_key in (("mae", "x", "sdf"), ("broad_near_mae", "near", "near_sdf")):
            points, y = data[x_key], data[y_key]
            w = winding_number(mesh, points)
            integer = np.rint(w).astype(int)
            residual = float(np.max(np.abs(w - integer)))
            assert residual < 1e-5
            inside = {"primary": y < 0, "nonzero_winding": np.abs(w) > .5, "odd_winding": integer % 2 == 1}
            ray = mesh.contains(points)
            probe = np.random.default_rng(8750 + index).choice(len(y), 64, replace=False)
            _, distance, _ = trimesh.proximity.closest_point_naive(mesh, points[probe])
            np.testing.assert_allclose(distance, np.abs(y[probe]), rtol=1e-5, atol=1e-6)
            counts = {str(k): int(v) for k, v in zip(*np.unique(integer, return_counts=True))}
            entry = {"queries": len(y), "winding_histogram": counts, "max_integer_residual": residual,
                     "probe_ray_vs_primary_disagreements": int(np.sum(ray[probe] != inside["primary"][probe])),
                     "ray_vs_primary_disagreements": int(np.sum(ray != inside["primary"])),
                     "probe_max_unsigned_error": float(np.max(np.abs(distance - np.abs(y[probe])))),
                     "conventions": {}}
            preds = {}
            for row in (r for r in rows if r["model_id"] == mug["model_id"]):
                ck = run / row["checkpoint"]
                assert sha256(ck) == row["sha256"]
                model = load_model(torch.load(ck, map_location="cpu", weights_only=True)).eval()
                with torch.inference_mode():
                    pred = torch.cat([model(batch) for batch in torch.from_numpy(points).split(512)]).numpy()
                np.testing.assert_allclose(np.abs(pred-y).mean(), row[metric], rtol=2e-5, atol=2e-8)
                preds[row["method"], row["seed"]] = pred
            for name, mask in inside.items():
                labels = np.where(mask, -np.abs(y), np.abs(y))
                means, cohort = {}, {}
                for method in protocol["models"]:
                    means[method] = fmean(float(np.abs(preds[method, seed] - labels).mean())
                                          for seed in protocol["seeds"])
                    others = [r[metric] for r in rows if r["method"] == method and r["model_id"] != mug["model_id"]]
                    cohort[method] = (means[method] + 2*fmean(others)) / 3
                entry["conventions"][name] = {
                    "changed_signs_vs_primary": int(np.sum(mask != inside["primary"])),
                    "disagreements_vs_ray": int(np.sum(mask != ray)), "mug_mae": means,
                    "mug_moe_change_pct": 100*(means["learned"]/means["mlp"]-1),
                    "new_shapenet_mae": cohort, "new_shapenet_moe_change_pct": 100*(cohort["learned"]/cohort["mlp"]-1)}
            result["profiles"][metric] = entry
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(diagnose(args.run), indent=2, allow_nan=False) + "\n")
