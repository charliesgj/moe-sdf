"""Cross-check the expert budget study with a float64 NumPy SDF implementation."""
import argparse
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
import platform
import sys
import tempfile

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax
import torch
import trimesh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "runs/distance-fit-round"))
from verify_round import exhaustive_distances
from check_mug_signs import winding_number
from sdf_project.journal import sha256


def read(path):
    return json.loads(path.read_text())


def key(row):
    return row["object"], row["seed"], row["sampler"], row["k"]


def cell_index(rows, expected):
    lookup = {key(row): row for row in rows}
    if len(rows) != len(expected) or set(lookup) != expected:
        raise ValueError("Incomplete, duplicate or unexpected study cells")
    return lookup


def mlp(x, weights, prefix, depth):
    for layer in range(depth + 1):
        index = f"{prefix}.{2 * layer}"
        x = x @ weights[index + ".weight"].T + weights[index + ".bias"]
        if layer < depth:
            x = np.logaddexp(0, 20 * x) / 20
    return x


def field(x, weights, config):
    """Evaluate the saved parameters directly, including every expert's local offset."""
    x = x.astype(np.float64)
    if config["model"] == "baseline":
        return mlp(x, weights, "net", config["depth"]).ravel()
    if (config["model"], config["attention_mode"]) != ("attention", "learned"):
        raise ValueError("Expected a learned-distance mixture")
    offsets = x[:, None, :] - weights["points"]
    tangent = np.einsum("bkd,kd->bk", offsets, weights["normals"])
    bandwidth = np.logaddexp(0, weights["raw_sigma"]) + 1e-4
    query = mlp(x, weights, "query_net", 1)
    logits = query @ weights["keys.weight"].T / weights["temperature"]
    logits -= np.einsum("bkd,bkd->bk", offsets, offsets) / (2 * bandwidth**2)
    corrections = np.column_stack([
        mlp(offsets[:, j, :], weights, f"experts.{j}.net", config["depth"])
        for j in range(config["experts"])
    ])
    return np.einsum("bk,bk->b", softmax(logits, axis=1), tangent + corrections)


def surface_points(mesh, count, rng):
    faces = rng.choice(len(mesh.faces), size=count, p=mesh.area_faces / mesh.area)
    uv = rng.random((count, 2))
    root, v = np.sqrt(uv[:, :1]), uv[:, 1:]
    triangles = mesh.triangles[faces]
    points = ((1 - root) * triangles[:, 0] + (root * (1 - v)) * triangles[:, 1]
              + (root * v) * triangles[:, 2])
    return points.astype(np.float32), mesh.face_normals[faces].astype(np.float32)


def make_samples(mesh, settings, oid):
    common_seed, broad_seed, surface_seed = settings["seeds_by_object"][oid]
    count = settings["queries_per_profile"]
    if count % 8:
        raise ValueError("Common profile requires four equal groups and paired offsets")
    quota = count // 4
    rng = np.random.default_rng(common_seed)
    groups = [rng.uniform(-1, 1, (quota, 3)).astype(np.float32)]
    for sigma in (.003, .01):
        p, _ = surface_points(mesh, quota, rng)
        groups.append((p + rng.normal(0, sigma, p.shape)).astype(np.float32))
    p, normals = surface_points(mesh, quota // 2, rng)
    groups.append(np.stack([p + .003 * normals, p - .003 * normals], axis=1).reshape(-1, 3))
    rng = np.random.default_rng(broad_seed)
    p, _ = surface_points(mesh, count, rng)
    broad = (p + rng.normal(0, .05, p.shape)).astype(np.float32)
    probes, _ = surface_points(mesh, settings["surface_probes"], np.random.default_rng(surface_seed))
    return np.concatenate(groups), broad, probes


def distance_labels(mesh, x):
    # Recreate the original signed-label convention, then independently check
    # every magnitude against all triangles and every sign by solid angle.
    primary = np.concatenate([
        -trimesh.proximity.signed_distance(mesh, batch) for batch in np.array_split(x, max(1, (len(x) + 511) // 512))
    ]).astype(np.float32)
    unsigned, magnitude = exhaustive_distances(mesh, x, primary)
    if magnitude["outside_library_tie_rule"]:
        raise ValueError("Accelerated distances exceed the library's near-tie rule")
    winding = winding_number(mesh, x)
    if not np.isfinite(winding).all():
        raise ValueError("Nonfinite solid-angle winding")
    inside = winding > .5
    alternate = np.where(inside, -np.abs(unsigned), np.abs(unsigned))
    diagnostics = dict(
        count=len(x), exhaustive=magnitude, winding_threshold=.5,
        winding_sign_changes=int(np.sum((primary < 0) != inside)),
        zero_primary_labels=int(np.sum(primary == 0)),
        mean_absolute_signed_label_change=float(np.mean(np.abs(alternate - primary))),
    )
    return primary, alternate, diagnostics


def compare(a, b, label, atol=1e-7, rtol=2e-5):
    np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, equal_nan=False, err_msg=label)
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def check_cell(checkpoints, rec, measured, mesh, samples, labels, alternate, training_digest):
    oid, seed, sampler, k = key(rec)
    path = checkpoints / rec["path"]
    if sha256(path) != rec["sha256"] or rec["sha256"] != measured["sha256"]:
        raise ValueError(f"Checkpoint byte mismatch in {key(rec)}")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    cfg = saved["config"]
    if (saved["selected_step"] != measured["selected_step"] or cfg["seed"] != seed
            or cfg["samples_sha256"] != training_digest):
        raise ValueError(f"Wrong validation selection, training data or seed in {key(rec)}")
    if k and (cfg["experts"], cfg["anchors"]) != (k, sampler):
        raise ValueError(f"Wrong budget or sampler in {key(rec)}")
    if (cfg["model"] == "baseline") != (k == 0):
        raise ValueError(f"Unexpected model family in {key(rec)}")
    weights = {name: value.numpy().astype(np.float64) for name, value in saved["state_dict"].items()}
    common, broad, probes = samples
    query_points = np.concatenate([common, broad])
    predictions = np.concatenate([field(batch, weights, cfg) for batch in np.array_split(query_points, 8)])
    pc, pb = np.split(predictions, [len(common)])
    yc, yb = labels
    error = np.abs(pc - yc)
    offset = slice(3 * len(common) // 4, None)
    inside, outside = yc[offset] < 0, yc[offset] > 0
    positives, negatives = int(outside.sum()), int(inside.sum())
    if not min(positives, negatives) or (negatives, positives) != (measured["offset_inside"], measured["offset_outside"]):
        raise ValueError(f"Paired sign classes disagree for {oid}")
    values = dict(common_mae=float(np.mean(error)), broad_mae=float(np.mean(np.abs(pb - yb))),
                  offset_sign=float(((pc[offset][inside] < 0).mean() + (pc[offset][outside] > 0).mean()) / 2),
                  common_group_mae=[float(group.mean()) for group in np.split(error, 4)])
    if k:
        values["coverage_p95"] = float(np.percentile(cdist(probes, weights["points"]).min(axis=1), 95))
    elif measured["coverage_p95"] is not None:
        raise ValueError("Global MLP has no anchors")
    differences = {}
    for metric, value in values.items():
        atol, rtol = (.5 / min(negatives, positives) + 1e-12, 0) if metric == "offset_sign" else (1e-7, 2e-5)
        differences[metric] = compare(value, measured[metric], f"{key(rec)} {metric}", atol, rtol)
    rounds = np.asarray(measured["query_ms_rounds"])
    if rounds.shape != (7,) or not np.isfinite(rounds).all() or np.min(rounds) <= 0:
        raise ValueError(f"Incomplete timing rounds in {key(rec)}")
    query_ms = float(np.median(rounds))
    compare(query_ms, measured["query_ms"], "timing median", atol=0, rtol=1e-12)
    geometry = measured["geometry"]
    topology_match = bool(geometry.get("reconstruction_watertight")
                          and geometry.get("reconstruction_components") == mesh.body_count
                          and geometry.get("reconstruction_euler_number") == mesh.euler_number)
    if topology_match != measured["topology_match"]:
        raise ValueError(f"Topology indicator disagrees with stored diagnostics in {key(rec)}")
    result = dict(object=oid, seed=seed, sampler=sampler, k=k, **values,
                  exact_common=float(np.abs(pc - alternate[0]).mean()),
                  exact_broad=float(np.abs(pb - alternate[1]).mean()), query_ms=query_ms,
                  topology_match=topology_match)
    return result, differences


def summarize(rows, arms, plan, recorded):
    summaries, contrasts = {}, {}
    lookup = {key(row): row for row in rows}
    for sampler, k in arms:
        name = "MLP" if k == 0 else f"{'FPS' if sampler == 'fps' else 'Random'} K={k}"
        selected = [r for r in rows if (r["sampler"], r["k"]) == (sampler, k)]
        expected = recorded["arms"][name]
        by_object = {obj: [r for r in selected if r["object"] == obj] for obj in plan["objects"]}
        fields = ["common_mae", "broad_mae", "offset_sign", "query_ms", "exact_common", "exact_broad"]
        if k:
            fields.append("coverage_p95")
        means = {m: [float(np.mean([r[m] for r in group])) for group in by_object.values()] for m in fields}
        metrics = {m: float(np.mean(values)) for m, values in means.items()}
        for metric in set(fields) - {"exact_common", "exact_broad"}:
            # A threshold crossing in one replay does not invalidate its mean.
            tolerance = .0011 if metric == "offset_sign" else 1e-7
            compare(metrics[metric], expected["macro"][metric], f"{name} {metric} macro", atol=tolerance)
        compare(np.std(means["common_mae"], ddof=1), expected["common_object_sd"], f"{name} object SD")
        if sum(r["topology_match"] for r in selected) != expected["topology_matches"]:
            raise ValueError(f"{name} topology count disagrees with source measurements")
        summaries[name] = metrics
        if sampler != "fps":
            continue
        pairs = [(r, lookup[r["object"], r["seed"], "random", k]) for r in selected]
        wins = {m: sum(a[m] < b[m] for a, b in pairs)
                for m in ("common_mae", "broad_mae", "coverage_p95", "exact_common", "exact_broad")}
        published = recorded["fps_vs_random"][str(k)]
        for m in ("common_mae", "broad_mae", "coverage_p95"):
            if wins[m] != published["fps_lower"][m]:
                raise ValueError(f"K={k} paired win count disagrees for {m}")
            pct = 100 * (np.mean([a[m] for a, _ in pairs]) / np.mean([b[m] for _, b in pairs]) - 1)
            compare(pct, published["fps_change_pct"][m], f"K={k} {m} relative change", atol=.001)
        for omitted in plan["objects"]:
            remaining = [(a["common_mae"], b["common_mae"]) for a, b in pairs if a["object"] != omitted]
            fps_mean, random_mean = np.mean(remaining, axis=0)
            pct = 100 * (fps_mean / random_mean - 1)
            compare(pct, published["leave_one_object_out_common_change_pct"][omitted],
                    f"K={k} omit {omitted} relative change", atol=.001)
        contrasts[str(k)] = wins
    return summaries, contrasts


def audit(checkpoints, measurement_path, summary_path):
    plan = read(HERE / "plan.json")
    summary, measurements = read(summary_path), read(measurement_path)
    digests = dict(plan=sha256(HERE / "plan.json"), selection=sha256(checkpoints / "selected.json"),
                   measurements=sha256(measurement_path), summary=sha256(summary_path))
    if (measurements["plan_sha256"], measurements["selection_registry_sha256"], summary["measurements_sha256"]) != (
        digests["plan"], digests["selection"], digests["measurements"]
    ):
        raise ValueError("Plan, selected weights, measurements and summary do not agree")
    arms = [("mlp", 0), *product(plan["samplers"], plan["budgets"])]
    expected = {(obj, seed, method, k) for obj, seed in product(plan["objects"], plan["seeds"])
                for method, k in arms}
    registry = cell_index(read(checkpoints / "selected.json"), expected)
    published = cell_index(measurements["cells"], expected)
    if len(expected) != 63:
        raise ValueError("This audit expects the frozen 63-fit study")
    rows, maximum, source_checks = [], {}, {}
    for obj, cfg in plan["objects"].items():
        data = ROOT / cfg["data"]
        if sha256(data / "mesh.npz") != cfg["mesh_sha256"] or sha256(data / "samples.npz") != cfg["samples_sha256"]:
            raise ValueError(f"Source mesh or training data mismatch for {obj}")
        with np.load(data / "mesh.npz") as source:
            mesh = trimesh.Trimesh(vertices=source["vertices"], faces=source["faces"], process=False)
        samples = make_samples(mesh, plan["evaluation"], obj)
        common_labels, broad_labels = (distance_labels(mesh, points) for points in samples[:2])
        primary = common_labels[0], broad_labels[0]
        alternate = common_labels[1], broad_labels[1]
        source_checks[obj] = dict(common=common_labels[2], broad=broad_labels[2])
        for seed, (method, k) in product(plan["seeds"], arms):
            index = obj, seed, method, k
            result, differences = check_cell(checkpoints, registry[index], published[index], mesh,
                                             samples, primary, alternate, cfg["samples_sha256"])
            rows.append(result)
            for metric, difference in differences.items():
                maximum[metric] = max(maximum.get(metric, 0), difference)
        print("Replayed all field fits for", obj, flush=True)
    summaries, contrasts = summarize(rows, arms, plan, summary)
    return dict(
        schema_version=1, status="passed", digests=digests, weights=len(rows),
        unique_labeled_queries=sum(profile["count"] for obj in source_checks.values() for profile in obj.values()),
        prediction_queries=len(rows) * plan["evaluation"]["queries_per_profile"] * 2,
        scope="Float64 NumPy fields, independently sampled queries and surface probes, exhaustive triangle magnitudes, "
              "solid-angle signs, equal-object means and matched FPS comparisons. Timing medians and topology indicators "
              "are recomputed from the stored rounds and reconstruction diagnostics.",
        environment=dict(python=platform.python_version(), platform=platform.platform(), numpy=np.__version__,
                         torch=str(torch.__version__), trimesh=trimesh.__version__),
        maximum_replay_discrepancies=maximum, objects=source_checks, arms=summaries, fps_wins=contrasts,
        cells=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=HERE / "checkpoints")
    parser.add_argument("--measurements", type=Path, default=HERE / "measurements.json")
    parser.add_argument("--summary", type=Path, default=HERE / "summary.json")
    parser.add_argument("--out", type=Path, required=True, help="JSON output for this audit")
    args = parser.parse_args()
    if (args.out.suffix.lower() != ".json" or args.out.resolve().is_relative_to(args.checkpoints.resolve())
            or args.out.resolve() in {args.summary.resolve(), args.measurements.resolve(), (HERE / "plan.json").resolve()}):
        parser.error("Choose a separate JSON output")
    receipt = {"schema_version": 1, "status": "interrupted"}
    try:
        receipt = audit(args.checkpoints, args.measurements, args.summary)
    except Exception as exc:
        receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        receipt["completed_utc"] = datetime.now(timezone.utc).isoformat()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=args.out.parent, delete=False) as handle:
            json.dump(receipt, handle, indent=2, allow_nan=False)
            handle.write("\n")
        Path(handle.name).replace(args.out)
    print(f"Verified {receipt['weights']} selected fits. Receipt written to {args.out}")
