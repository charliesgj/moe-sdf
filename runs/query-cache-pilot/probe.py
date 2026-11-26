"""Compare direct SDF queries with trilinear lookup on the existing extraction grid."""
from collections import defaultdict
import json
from pathlib import Path
import runpy
import statistics
import sys
from time import perf_counter

import numpy as np
from scipy.interpolate import RegularGridInterpolator
import torch
import torch.nn.functional as F
import trimesh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / "runs/object-replication"
sys.path.insert(0, str(ROOT))
from sdf_project.journal import sha256
from sdf_project.mesh_data import PreparedMesh
from sdf_project.mesh_evaluation import extract_surface
from sdf_project.models import load_model

queries = runpy.run_path(str(ROOT / "runs/topology-recovery-pilot/prepare_and_train.py"))["queries"]
RESOLUTION = 128
QUERY_SEED = 2026112600


def build_grid(field):
    axis = torch.linspace(-1, 1, RESOLUTION)
    xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(-1, 3)
    values = torch.cat([field(batch) for batch in xyz.split(4096)])
    return values.reshape((RESOLUTION,) * 3).permute(2, 1, 0).contiguous()[None, None]


def lookup(grid, xyz):
    # grid_sample expects a volume indexed by z,y,x and query coordinates in x,y,z order.
    return F.grid_sample(grid, xyz.reshape(1, 1, 1, -1, 3), mode="bilinear",
                         align_corners=True).reshape(-1)


def time_queries(methods, batches):
    repeats = defaultdict(list)
    names = list(methods)
    for method in methods.values():
        for batch in batches:
            method(batch)
    for repeat in range(7):
        start = repeat % len(names)
        for name in names[start:] + names[:start]:
            forward = methods[name]
            t0 = perf_counter()
            for i in range(20):
                forward(batches[i % len(batches)])
            repeats[name].append((perf_counter() - t0) * 1000 / 20)
    return dict(repeats)


def topology(mesh):
    return [bool(mesh.is_watertight), int(mesh.body_count), int(mesh.euler_number)]


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    protocol = json.loads((RUN / "protocol.json").read_text())
    registry = json.loads((RUN / "selected.json").read_text())
    assert protocol["resolution"] == RESOLUTION
    rows = []
    for i, obj in enumerate(protocol["objects"]):
        folder = RUN / f"object-{i + 1}"
        source = PreparedMesh(folder / "data", mode="train").mesh()
        xyz, labels, _ = queries(source, 4096, QUERY_SEED + i)
        assert np.abs(xyz).max() <= 1
        order = np.random.default_rng(QUERY_SEED + 100 + i).permutation(len(xyz))
        points = torch.from_numpy(xyz[order])
        target = torch.from_numpy(labels[order])
        batches = points.split(1024)
        methods, objects = {}, []
        for name in ("mlp", "learned"):
            rec = next(r for r in registry if (r["model_id"], r["seed"], r["method"]) == (obj["model_id"], 0, name))
            checkpoint = RUN / rec["checkpoint"]
            assert sha256(checkpoint) == rec["sha256"]
            field = load_model(torch.load(checkpoint, map_location="cpu", weights_only=True)).eval()
            start = perf_counter()
            grid = build_grid(field)
            build_seconds = perf_counter() - start
            def cached(x, volume=grid):
                return lookup(volume, x)
            methods[name], methods[name + "_grid"] = field, cached
            direct = torch.cat([field(b) for b in batches])
            approx = torch.cat([cached(b) for b in batches])
            axis = torch.linspace(-1, 1, RESOLUTION).numpy()
            reference = RegularGridInterpolator((axis, axis, axis), grid[0, 0].permute(2, 1, 0).numpy())
            np.testing.assert_allclose(approx[::31].numpy(), reference(points[::31].numpy()), rtol=0, atol=2e-6)
            extracted, _ = extract_surface(cached, RESOLUTION)
            saved = trimesh.load_mesh(checkpoint.with_name("selected.ply"), process=False)
            entry = {"dataset": obj["dataset"].split("/")[0], "object": obj["category"], "method": name,
                     "checkpoint_sha256": rec["sha256"], "probe_seed": QUERY_SEED + i,
                     "build_seconds": build_seconds, "grid_bytes": grid.numel() * grid.element_size(),
                     "direct_mae": float((direct - target).abs().mean()),
                     "grid_mae": float((approx - target).abs().mean()),
                     "mean_prediction_change": float((approx-direct).abs().mean()),
                     "max_prediction_change": float((approx-direct).abs().max()),
                     "direct_mesh_topology": topology(saved), "grid_mesh_topology": topology(extracted),
                     "source_topology": topology(source)}
            objects.append(entry)
        times = time_queries(methods, batches)
        for entry in objects:
            name = entry["method"]
            for key, label in ((name, "direct"), (name + "_grid", "grid")):
                entry[label + "_ms_per_1024"] = statistics.median(times[key])
                entry[label + "_ms_repeats"] = times[key]
        rows.extend(objects)
        print(f"Measured {obj['category']} with both models", flush=True)
    report = {"resolution": RESOLUTION, "domain": [-1, 1], "weight_seed": 0, "torch": str(torch.__version__),
              "cpu_threads": 1, "queries_per_object": 4096, "query_profile": "fresh equal-quarter common mixture",
              "timing": "Seven interleaved timing rounds, 20 batches of 1024 per path per round after four warmups. "
                        "Same shuffled queries for both methods. Build time reported separately.",
              "results": rows}
    (HERE / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
