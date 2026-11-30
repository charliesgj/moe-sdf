"""Replay the original 45 field fits on their frozen Thingi10K test seeds."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import runpy
import sys
import tempfile

import numpy as np
import torch
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sdf_project.journal import sha256
from sdf_project.mesh_data import PreparedMesh, sample_queries, signed_distance
from sdf_project.models import load_model
sys.path.insert(0, str(ROOT / "runs/distance-fit-round"))
from verify_round import exhaustive_distances
from check_mug_signs import winding_number

STUDY = ROOT / "runs/multiseed-step8"
MAE_ATOL, MAE_RTOL = 2e-8, 2e-5


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def cell_key(row):
    return row["object_id"], int(row["seed"]), row["family"]


def test_queries(obj, settings):
    data = PreparedMesh(ROOT / obj["data"], expected_hash=obj["samples_sha256"], mode="train")
    if data.metadata["mesh_sha256"] != obj["mesh_sha256"]:
        raise ValueError(f"Wrong source mesh for {obj['object_id']}")
    mesh = data.mesh()
    seeds = settings["seeds"][obj["object_id"]]
    sample_common = runpy.run_path(str(ROOT / "runs/topology-recovery-pilot/prepare_and_train.py"))["queries"]
    common, truth, group = sample_common(mesh, 4096, seeds["common_profile"])
    queries, targets = {"common": common}, {"common": truth}
    for name, distribution, count_key in (
        ("uniform", "uniform", "additional_uniform_queries"),
        ("near_0.05", "near", "additional_near_std_0.05_queries"),
    ):
        queries[name] = sample_queries(mesh, settings[count_key], np.random.default_rng(seeds[name]), distribution)
        targets[name] = signed_distance(mesh, queries[name])

    # Check actual coordinates across the splits. A different RNG seed alone
    # cannot establish disjointness when sampling points from a finite surface.
    seen = set()
    for name, points in [("training", data.arrays["train_x"]), ("validation", data.arrays["validation_x"]),
                         *queries.items()]:
        points_here = set(map(tuple, points))
        if not seen.isdisjoint(points_here):
            raise ValueError(f"Coordinate overlap in {obj['object_id']} {name}")
        seen.update(points_here)
    probes = {}
    for name, points in queries.items():
        ids = np.linspace(0, len(points) - 1, 64, dtype=int)
        _, magnitude = exhaustive_distances(mesh, points, targets[name])
        if magnitude["outside_library_tie_rule"]:
            raise ValueError(f"Triangle distances exceed the documented near-tie rule on {obj['object_id']} {name}")
        inside = targets[name][ids] < 0
        probes[name] = dict(queries=len(points), exhaustive_magnitudes=magnitude, sign_probes=len(ids),
                            ray_vs_primary_sign_disagreements=int(np.sum(mesh.contains(points[ids]) != inside)),
                            winding_vs_primary_sign_disagreements=int(np.sum((winding_number(mesh, points[ids]) > .5) != inside)))
    return queries, targets, group, probes


def require_close(label, observed, recorded, atol, rtol):
    if not np.isclose(observed, recorded, atol=atol, rtol=rtol):
        raise ValueError(f"{label}: observed {observed}, recorded {recorded}")


def field_metrics(predictions, targets, group):
    if any(y.ndim != 1 or predictions[name].shape != y.shape for name, y in targets.items()):
        raise ValueError("Expected one signed distance per query")
    errors = {name: np.abs(predictions[name] - y) for name, y in targets.items()}
    y, pred = targets["common"][group == 3], predictions["common"][group == 3]
    inside, outside = y < 0, y > 0
    if not inside.any() or not outside.any():
        raise ValueError("Missing paired sign class")
    metrics = dict(primary_mae=float(errors["common"].mean()),
                   fine_near_mae=float(errors["common"][group != 0].mean()),
                   uniform_mae=float(errors["uniform"].mean()), broad_near_mae=float(errors["near_0.05"].mean()),
                   paired_sign_accuracy=float(((pred[inside] < 0).mean() + (pred[outside] > 0).mean()) / 2))
    return metrics, 0.5 / min(inside.sum(), outside.sum()) + 1e-12


def replay_cell(row, expected, obj, queries, targets, group):
    path = ROOT / row["checkpoint"]
    if sha256(path) != row["sha256"]:
        raise ValueError(f"Changed checkpoint: {row['checkpoint']}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["config"]["seed"], saved["config"]["samples_sha256"]) != (row["seed"], obj["samples_sha256"]):
        raise ValueError(f"Checkpoint and data disagree for {cell_key(row)}")
    field = load_model(saved).eval()
    with torch.inference_mode():
        predictions = {name: torch.cat([field(batch) for batch in torch.from_numpy(x).split(1024)]).numpy()
                       for name, x in queries.items()}
    metrics, sign_step = field_metrics(predictions, targets, group)
    differences = {}
    for name, value in metrics.items():
        recorded = float(expected[name])
        # Allow at most one near-zero sign decision to cross the threshold.
        atol, rtol = (sign_step, 0) if name == "paired_sign_accuracy" else (MAE_ATOL, MAE_RTOL)
        require_close(f"{cell_key(row)} {name}", value, recorded, atol, rtol)
        differences[name] = abs(value - recorded)
    return dict(object_id=row["object_id"], seed=row["seed"], family=row["family"],
                checkpoint_sha256=row["sha256"], metrics=metrics, absolute_differences=differences)


def audit():
    torch.set_num_threads(1)
    # Trimesh's ray-containment diagnostic can retry ambiguous rays.
    np.random.seed(261129)
    plan = json.loads((STUDY / "plan.json").read_text())
    registry = json.loads((STUDY / "selected_frozen.json").read_text())
    table = read_csv(STUDY / "test_runs.csv")
    families = [rec["name"] for rec in plan["families"]]
    objects = [obj["object_id"] for obj in plan["objects"]]
    matrix = {(oid, seed, family) for oid in objects for seed in plan["seeds"] for family in families}
    by_key = {cell_key(rec): rec for rec in table}
    if (len(registry) != len(table) or len(matrix) != len(table) or set(by_key) != matrix
            or {cell_key(rec) for rec in registry} != matrix or len(matrix) != plan["planned_cells"]):
        raise ValueError("Original results do not cover the planned cells exactly")
    if any(rec["status"] != "complete" for rec in table):
        raise ValueError("Original measurement table contains an incomplete fit")
    rows, probe_log = [], {}
    for obj in plan["objects"]:
        oid = obj["object_id"]
        queries, targets, group, probes = test_queries(obj, plan["final_test"])
        pair_y = targets["common"][group == 3]
        probe_log[oid] = dict(profiles=probes, common_group_counts=np.bincount(group).tolist(),
                              paired_negative=int((pair_y < 0).sum()), paired_positive=int((pair_y > 0).sum()))
        for rec in registry:
            if rec["object_id"] == oid:
                rows.append(replay_cell(rec, by_key[cell_key(rec)], obj, queries, targets, group))

    recorded_macro = read_csv(STUDY / "test_macro.csv")
    if len(recorded_macro) != len(families) or {r["family"] for r in recorded_macro} != set(families):
        raise ValueError("Wrong method inventory in the published macro table")
    means = {}
    for rec in recorded_macro:
        family = rec["family"]
        shape_means = [np.mean([r["metrics"]["primary_mae"] for r in rows if r["object_id"] == oid
                               and r["family"] == family]) for oid in objects]
        macro = float(np.mean(shape_means))
        require_close(f"{family} primary macro MAE", macro, float(rec["primary_mae_mean"]), MAE_ATOL, MAE_RTOL)
        means[family] = dict(equal_object_primary_mae=macro, published_primary_mae=float(rec["primary_mae_mean"]),
                             object_primary_mae=dict(zip(objects, map(float, shape_means), strict=True)))
    max_diff = {key: max(r["absolute_differences"][key] for r in rows) for key in rows[0]["metrics"]}
    return dict(schema_version=1, status="passed", completed_utc=datetime.now(timezone.utc).isoformat(),
                python=platform.python_version(), platform=platform.platform(), torch=torch.__version__,
                numpy=np.__version__, trimesh=trimesh.__version__, weights_replayed=len(rows),
                prediction_queries=sum(r["queries"] for obj in probe_log.values() for r in obj["profiles"].values())
                                   * len(plan["seeds"]) * len(families),
                digests={name: sha256(STUDY / name) for name in ("plan.json", "selected_frozen.json", "test_runs.csv", "test_macro.csv")},
                mae_atol=MAE_ATOL, mae_rtol=MAE_RTOL, sign_tolerance="one sign decision per fit",
                max_absolute_difference=max_diff, inputs=probe_log, family_means=means, cells=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Write a fresh JSON replay receipt")
    args = parser.parse_args()
    try:
        receipt = audit()
    except Exception as exc:
        receipt = dict(schema_version=1, status="failed", completed_utc=datetime.now(timezone.utc).isoformat(),
                       error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=args.out.parent, delete=False) as temporary:
            json.dump(receipt, temporary, indent=2, allow_nan=False)
            temporary.write("\n")
        Path(temporary.name).replace(args.out)
    print(f"Replayed {receipt['weights_replayed']} checkpoints on {receipt['prediction_queries']:,} queries.")
