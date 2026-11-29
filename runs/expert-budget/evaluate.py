"""Evaluate the frozen budget study, or replay its stored quality measurements."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import platform
import runpy
import sys
from time import perf_counter

import numpy as np
import torch
from scipy.spatial import cKDTree

from freeze import verify_snapshot
from train import HERE, ROOT, digest, matrix, read, save

sys.path.insert(0, str(ROOT))
from sdf_project.mesh_data import PreparedMesh, sample_queries, sample_surface, signed_distance
from sdf_project.mesh_evaluation import extract_surface
from sdf_project.models import load_model
from sdf_project.journal import sha256

common_queries = runpy.run_path(str(ROOT / "runs/topology-recovery-pilot/prepare_and_train.py"))[
    "queries"
]


def key(row):
    return row["object"], row["seed"], row["sampler"], row["k"]


def split_check(training, validation, common, broad):
    def coordinates(arr):
        if arr.ndim != 2 or arr.shape[1] != 3 or not np.isfinite(arr).all():
            raise ValueError("Each split must contain finite 3D coordinates")
        a = np.array(arr, dtype=np.float32, order="C", copy=True)
        a[a == 0] = 0  # Geometrically identical signed zeros must match by bytes.
        return a.view(np.dtype((np.void, a.itemsize * a.shape[1]))).ravel()

    previous = coordinates(training)
    for fresh in (validation, common, broad):
        points = coordinates(fresh)
        if np.intersect1d(points, previous).size:
            raise ValueError("Evaluation coordinates overlap another split")
        previous = np.concatenate((previous, points))


def probes(data, settings, obj):
    mesh = data.mesh()
    n = settings["queries_per_profile"]
    common_seed, broad_seed, surface_seed = settings["seeds_by_object"][obj]
    x, y, group = common_queries(mesh, n, common_seed)
    broad = sample_queries(mesh, n, np.random.default_rng(broad_seed), "near", 0.05)
    labels = signed_distance(mesh, broad)
    surface, _ = sample_surface(mesh, settings["surface_probes"], np.random.default_rng(surface_seed))
    split_check(data.arrays["train_x"], data.arrays["validation_x"], x, broad)
    return x, y, group, broad, labels, surface


@torch.inference_mode()
def predict(field, x):
    return torch.cat([field(q) for q in torch.from_numpy(x).split(1024)]).numpy()


def balanced(pred, target):
    if (
        pred.shape != target.shape
        or pred.ndim != 1
        or not (np.isfinite(pred).all() and np.isfinite(target).all())
    ):
        raise ValueError("Predictions and targets must be matching finite vectors")
    inside, outside = target < 0, target > 0
    if not inside.any() or not outside.any():
        raise ValueError("Both sign classes are required")
    return 0.5 * (float(np.mean(pred[inside] < 0)) + float(np.mean(pred[outside] > 0)))


def cell(row, work, data, samples):
    path = work / row["path"]
    if digest(path) != row["sha256"]:
        raise ValueError(f"Changed checkpoint: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    obj, seed, sampler, k = key(row)
    assert cfg["samples_sha256"] == data.samples_sha256 and cfg["seed"] == seed
    assert cfg["model"] == ("attention" if k else "baseline") and cfg["distance_loss"] == "scaled-huber"
    assert (cfg["width"], cfg["depth"]) == ((32, 2) if k else (99, 3))
    assert (cfg["steps"], cfg["batch_size"], cfg["grad_batch_size"], cfg["validation_every"]) == (
        12000,
        256,
        64,
        100,
    )
    assert ck["selected_step"] == row["selected_step"]
    model = load_model(ck).eval()
    if k:
        assert cfg["experts"] == k and cfg["anchors"] == sampler and cfg["attention_mode"] == "learned"
        ids = data.anchor_indices(k, seed + 100, sampler)
        assert ids.tolist() == cfg["anchor_indices"]
        torch.testing.assert_close(
            model.normals,
            torch.nn.functional.normalize(data.tensor("train_n")[ids], dim=-1),
            atol=1e-7,
            rtol=1e-7,
        )
        torch.testing.assert_close(model.points, data.tensor("train_p")[ids], atol=0, rtol=0)
    vx, vy = data.arrays["validation_x"], data.arrays["validation_sdf"]
    val = np.mean((predict(model, vx) - vy) ** 2)
    if not np.isclose(val, row["validation_mse"], rtol=2e-4, atol=1e-9):
        raise ValueError(f"Validation selection mismatch for {key(row)}")
    x, y, group, broad, labels, surface = samples
    pred = predict(model, x)
    broad_pred = predict(model, broad)
    if pred.shape != y.shape or broad_pred.shape != labels.shape or y.ndim != 1 or labels.ndim != 1:
        raise ValueError("Predictions and labels must be matched pointwise")
    err = np.abs(pred.astype(np.float64) - y)
    offset = group == 3
    result = {
        k: row[k]
        for k in ("object", "seed", "sampler", "k", "sha256", "seconds", "selected_step", "parameters")
    }
    assert result["parameters"] == sum(p.numel() for p in model.parameters())
    result.update(
        common_mae=float(err.mean()),
        broad_mae=float(np.mean(np.abs(broad_pred.astype(np.float64) - labels))),
        offset_sign=balanced(pred[offset], y[offset]),
        offset_inside=int(np.sum(y[offset] < 0)),
        offset_outside=int(np.sum(y[offset] > 0)),
        common_group_mae=[float(err[group == i].mean()) for i in range(4)],
        coverage_p95=(
            float(np.quantile(cKDTree(model.points.numpy()).query(surface)[0], 0.95)) if k else None
        ),
    )
    return model, result


def extract_geometry(job):
    path, grid = job
    torch.set_num_threads(1)
    field = load_model(torch.load(path, map_location="cpu", weights_only=True)).eval()
    _, geometry = extract_surface(field, grid)
    return geometry


def measure_geometry(rows, work, data, grid, workers):
    jobs = [(work / r["path"], grid) for r in rows]
    if workers == 1:
        geometries = list(map(extract_geometry, jobs))
    else:
        # Join all workers before starting the serial inference benchmark.
        with ProcessPoolExecutor(max_workers=workers) as pool:
            geometries = list(pool.map(extract_geometry, jobs))
    return [
        (
            g,
            bool(
                g.get("reconstruction_watertight")
                and g.get("reconstruction_components") == data.metadata["connected_components"]
                and g.get("reconstruction_euler_number") == data.metadata["euler_number"]
            ),
        )
        for g in geometries
    ]


@torch.inference_mode()
def time_object(models, x, broad):
    rng = np.random.default_rng(112911)
    batch = torch.from_numpy(
        np.concatenate((x, broad))[rng.choice(len(x) + len(broad), 1024, replace=False)]
    )
    samples = [[] for _ in models]
    for field in models:
        for _ in range(3):
            field(batch)
    for _ in range(7):
        for i in rng.permutation(len(models)):
            start = perf_counter()
            for _ in range(20):
                models[i](batch)
            samples[i].append((perf_counter() - start) * 1000 / 20)
    return samples


def check_metrics(row, expected):
    for name in (
        "reconstruction_status",
        "reconstruction_watertight",
        "reconstruction_components",
        "reconstruction_euler_number",
    ):
        assert row["geometry"].get(name) == expected["geometry"].get(name), (key(row), name)
    for name in (
        "sha256",
        "parameters",
        "selected_step",
        "offset_inside",
        "offset_outside",
        "topology_match",
    ):
        assert row[name] == expected[name], (key(row), name)
    for name in ("common_mae", "broad_mae", "common_group_mae", "coverage_p95", "offset_sign"):
        if name == "coverage_p95" and not row["k"]:
            assert expected[name] is None
            continue
        atol = (
            0.5 / min(row["offset_inside"], row["offset_outside"]) + 1e-12
            if name == "offset_sign"
            else 1e-6
        )
        np.testing.assert_allclose(
            row[name],
            expected[name],
            rtol=0 if name == "offset_sign" else 1e-5,
            atol=atol,
            err_msg=f"{key(row)} {name}",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--out", type=Path)
    dest.add_argument("--verify", type=Path)
    parser.add_argument("--receipt", type=Path, help="Write counts of successfully repeated checks")
    parser.add_argument(
        "--geometry-workers",
        type=int,
        default=1,
        help="Parallel CPU processes used only for grid extraction",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("The study checks require Python assertions enabled")
    if args.geometry_workers < 1:
        parser.error("--geometry-workers must be positive")
    if args.receipt and not args.verify:
        parser.error("--receipt requires --verify")
    plan = read(HERE / "plan.json")
    rows = verify_snapshot(args.work, plan)
    settings = plan["evaluation"]
    expected = {}
    if args.verify:
        old = read(args.verify)
        if old["selection_registry_sha256"] != digest(args.work / "selected.json"):
            raise ValueError("Measurements were computed from a different selected registry")
        assert old["plan_sha256"] == digest(HERE / "plan.json") and Counter(
            map(key, old["cells"])
        ) == Counter(matrix(plan))
        expected = {key(r): r for r in old["cells"]}
    elif args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    results = []
    for obj, entry in plan["objects"].items():
        data = PreparedMesh(ROOT / entry["data"], expected_hash=entry["samples_sha256"], mode="train")
        assert sha256(data.directory / "mesh.npz") == entry["mesh_sha256"]
        samples = probes(data, settings, obj)
        fields = []
        obj_results = []
        object_rows = [r for r in rows if r["object"] == obj]
        for r in object_rows:
            field, measured = cell(r, args.work, data, samples)
            obj_results.append(measured)
            fields.append(field)
        surfaces = measure_geometry(
            object_rows, args.work, data, settings["grid"], args.geometry_workers
        )
        for measured, (geometry, matched) in zip(obj_results, surfaces, strict=True):
            measured.update(geometry=geometry, topology_match=matched)
            if args.verify:
                check_metrics(measured, expected[key(measured)])
        if not args.verify:
            for measured, times in zip(
                obj_results, time_object(fields, samples[0], samples[3]), strict=True
            ):
                measured["query_ms"] = float(np.median(times))
                measured["query_ms_rounds"] = times
        results.extend(obj_results)
        print("Evaluated", obj, len(obj_results), flush=True)
    if args.out:
        save(
            args.out,
            dict(
                plan_sha256=digest(HERE / "plan.json"),
                selection_registry_sha256=digest(args.work / "selected.json"),
                environment=dict(
                    python=platform.python_version(),
                    platform=platform.platform(),
                    torch=str(torch.__version__),
                    numpy=np.__version__,
                    machine=platform.machine(),
                    cpu_threads=torch.get_num_threads(),
                ),
                cells=results,
            ),
        )
    if args.receipt:
        save(
            args.receipt,
            dict(
                plan_sha256=digest(HERE / "plan.json"),
                measurements_sha256=digest(args.verify),
                selection_registry_sha256=digest(args.work / "selected.json"),
                cells_replayed=len(results),
                meshes_re_extracted=len(results),
                validation_minima_checked=len(results),
                prediction_queries=len(results) * settings["queries_per_profile"] * 2,
                common_and_broad_profiles=2,
                surface_probes_per_object=settings["surface_probes"],
                recorded_training_and_inference_times_rebenchmarked=False,
            ),
        )
    print(f"Checked {len(results)} selected fields", flush=True)


if __name__ == "__main__":
    main()
