"""Replay ShapeNet measurements and check them against the recorded source and validation decisions."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sdf_project.journal import sha256
from sdf_project.mesh_data import PreparedMesh, signed_distance
from sdf_project.models import load_model


def read(path):
    return json.loads(path.read_text())


def triangle_positions(path):
    triangles = trimesh.load_mesh(path, process=False).triangles
    return {tuple(sorted(map(tuple, tri))) for tri in triangles}


def audit_inputs(manifest, policy_path=Path(__file__).with_name("selection-policy.json")):
    selection = read(manifest.parent / "selection-audit-v2.json")
    assert selection["policy_sha256"] == sha256(policy_path)
    receipts = {}
    for obj in read(manifest):
        raw, prepared = (manifest.parent / obj[k] for k in ("raw_path", "path"))
        assert sha256(raw) == obj["raw_sha256"] and sha256(prepared) == obj["sha256"]
        checked = selection["categories"][obj["synset"]]["checked"]
        assert [v["model_id"] for v in checked if v["eligible"]] == [obj["model_id"]]
        assert checked[-1]["model_id"] == obj["model_id"]
        assert obj["revision"] == selection["revision"]
        original = triangle_positions(raw)
        assert original == triangle_positions(prepared)
        assert len(original) == checked[-1]["unique_faces"] == checked[-1]["faces"]
        receipts[obj["category"]] = {"model_id": obj["model_id"], "selection_rank": len(checked),
            "distinct_source_triangles": len(original), "raw_sha256": sha256(raw), "geometry_sha256": sha256(prepared)}
    return receipts


def point_set(x):
    return set(map(tuple, x))


def audit_results(manifest, out):
    fits = read(Path(__file__).with_name("selection-policy.json"))["fits"]
    return replay_measurements(manifest, out, audit_inputs(manifest), fits)


def replay_measurements(manifest, out, objects, fits):
    torch.set_num_threads(1)
    protocol, registry, summary = (read(out / f"{name}.json") for name in ("protocol", "selected", "summary"))
    assert protocol["objects"] == read(manifest)
    expected = {(o["model_id"], s, m) for o in protocol["objects"] for s in fits["seeds"] for m in fits["methods"]}
    assert len(expected) == len(registry) == summary["completed"] == summary["planned"] == len(summary["results"])
    assert {(r["model_id"], r["seed"], r["method"]) for r in registry} == expected
    assert all(cell.items() <= row.items() for cell, row in zip(registry, summary["results"], strict=True))
    checks, by_object = [], {}
    for index, obj in enumerate(protocol["objects"], 1):
        directory = out / f"object-{index}"
        prepared = PreparedMesh(directory / "data", mode="train")
        mesh = prepared.mesh()
        assert prepared.metadata["source_sha256"] == obj["sha256"]
        with np.load(directory / "fresh-queries.npz") as archive:
            x, y, near, near_y, group = (archive[k] for k in ("x", "sdf", "near", "near_sdf", "group"))
        train, val, common, broad = (point_set(a) for a in (prepared.arrays["train_x"],
                                      prepared.arrays["validation_x"], x, near))
        assert train.isdisjoint(val) and common.isdisjoint(broad) and (train | val).isdisjoint(common | broad)
        count = protocol["counts"]["eval"]
        assert len(x) == len(near) == count and np.bincount(group).tolist() == [count // 4] * 4
        probe = np.random.default_rng(8750 + index).choice(count, 64, replace=False)
        sign_disagreements = 0
        for points, labels in ((x, y), (near, near_y)):
            np.testing.assert_allclose(signed_distance(mesh, points[probe]), labels[probe], rtol=0, atol=1e-6)
            _, distances, _ = trimesh.proximity.closest_point_naive(mesh, points[probe])
            np.testing.assert_allclose(distances, np.abs(labels[probe]), rtol=1e-5, atol=1e-6)
            sign_disagreements += int(np.count_nonzero(mesh.contains(points[probe]) != (labels[probe] < 0)))
        rows = [r for r in summary["results"] if r["model_id"] == obj["model_id"]]
        for row in rows:
            ck = out / row["checkpoint"]
            assert sha256(ck) == row["sha256"]
            saved = torch.load(ck, map_location="cpu", weights_only=True)
            cfg = saved["config"]
            assert cfg["samples_sha256"] == prepared.samples_sha256 and cfg["seed"] == row["seed"]
            assert (cfg["steps"], row["geometry"]["grid_resolution"]) == (fits["steps"], fits["grid_resolution"])
            expected_model = ("baseline", 99, 3) if row["method"] == "mlp" else ("attention", 32, 2)
            assert (cfg["model"], cfg["width"], cfg["depth"]) == expected_model
            assert (cfg["batch_size"], cfg["grad_batch_size"], cfg["lr"], cfg["lambda_eik"],
                    cfg["lambda_surface"], cfg["lambda_normal"], cfg["validation_every"]) == (256,64,.001,.05,.1,.01,100)
            if row["method"] == "learned":
                assert (cfg["anchors"], cfg["experts"], cfg["attention_mode"]) == ("fps", 16, "learned")
            with ck.with_name("history.csv").open() as handle:
                history = list(csv.DictReader(handle))
            assert len(history) == fits["steps"] and int(history[-1]["step"]) == fits["steps"]
            best = min((float(r["validation_sdf_mse"]), int(r["step"])) for r in history if r["validation_sdf_mse"])
            assert best[1] == saved["selected_step"]
            field = load_model(saved).eval()
            with torch.inference_mode():
                for points, labels, metric in ((x, y, "mae"), (near, near_y, "broad_near_mae")):
                    prediction = torch.cat([field(batch) for batch in torch.from_numpy(points).split(512)]).numpy()
                    np.testing.assert_allclose(np.abs(prediction-labels).mean(), row[metric], rtol=2e-5, atol=2e-8)
            geom = row["geometry"]
            if geom["reconstruction_status"] == "extracted":
                surface = trimesh.load_mesh(ck.with_name("selected.ply"), process=False)
                topology = (surface.is_watertight, surface.body_count, surface.euler_number)
                assert topology == (geom["reconstruction_watertight"], geom["reconstruction_components"],
                                    geom["reconstruction_euler_number"])
                assert (topology == (mesh.is_watertight, mesh.body_count, mesh.euler_number)) == row["topology_match"]
            else:
                assert not ck.with_name("selected.ply").exists() and not row["topology_match"]
            assert row["timing_queries"] == 1024 and row["median_cpu_ms"] > 0
            checks.append({"category": obj["category"], "seed": row["seed"], "method": row["method"],
                           "validation_selected_step": best[1]})
        by_object[obj["category"]] = {m: {k: float(np.mean([r[k] for r in rows if r["method"] == m]))
            for k in summary["macro"][m]} for m in fits["methods"]}
        objects[obj["category"]].update(source_euler=int(mesh.euler_number), sign_disagreements_on_128_probes=sign_disagreements,
                                       fresh_queries_sha256=sha256(directory / "fresh-queries.npz"))
    for method, metrics in summary["macro"].items():
        for metric, value in metrics.items():
            np.testing.assert_allclose(value, np.mean([entry[method][metric] for entry in by_object.values()]), atol=1e-12, rtol=0)
    return {"objects": objects, "by_object": by_object, "replayed_checkpoints": len(checks), "checks": checks,
            "recomputed_triangle_labels": len(objects) * 2 * 64, "train_validation_test_coordinate_overlaps": 0,
            "summary_sha256": sha256(out / "summary.json"), "selection_registry_sha256": sha256(out / "selected.json")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run", type=Path, help="Replay and verify a completed comparison")
    args = parser.parse_args()
    if args.run:
        result = audit_results(args.manifest, args.run)
        (args.run / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"Verified {result['replayed_checkpoints']} checkpoints and {result['recomputed_triangle_labels']} triangle labels.")
    else:
        print(json.dumps(audit_inputs(args.manifest), indent=2))
