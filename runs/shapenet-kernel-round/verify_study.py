"""Replay the 27 selected models and check the field, geometry and query labels independently."""
import argparse
import csv
from itertools import combinations, product
from pathlib import Path
from statistics import median

import numpy as np
import torch
import trimesh

from train_study import PLAN, ROOT, RUN, read
from verify_round import exhaustive_distances, predict
from check_mug_signs import winding_number
from fetch_models import save
from sdf_project.journal import sha256
from sdf_project.mesh_data import PreparedMesh
from sdf_project.models import load_model


def key(row):
    return row["model_id"], row["method"], row["seed"]


def check_gradients(model, points):
    model.double()
    x = torch.from_numpy(points).double().requires_grad_()
    dense, cached = model.forward_dense(x), model.freeze()(x)
    grads = [torch.autograd.grad(y.sum(), x)[0] for y in (dense, cached)]
    error = float((grads[0] - grads[1]).abs().max())
    assert error < 1e-10
    return error


def verify(run):
    torch.set_num_threads(1)
    plan = read(PLAN)
    protocol, selected, measured = (read(run / f"{n}.json") for n in ("protocol", "selected", "measurements"))
    assert sha256(PLAN) == protocol["plan_sha256"] == measured["plan_sha256"]
    assert all(sha256(ROOT / p) == digest for p, digest in protocol["source_sha256"].items())
    assert measured["registry_sha256"] == sha256(run / "selected.json")
    fits = plan["fits"]
    expected = set(product([o["model_id"] for o in protocol["objects"]], fits["methods"], fits["seeds"]))
    assert expected == {key(r) for r in selected} == {key(r) for r in measured["results"]}
    assert len(selected) == len(measured["results"]) == measured["completed"] == fits["expected_cells"]
    registry = {key(r): r for r in selected}
    verified, exact_scores = {}, []
    max_difference, max_gradient = 0.0, 0.0
    meshes = 0
    for index, obj in enumerate(protocol["objects"]):
        folder = run / f"object-{index + 1}"
        prepared = PreparedMesh(folder / "data", mode="train")
        mesh = prepared.mesh()
        source_topology = (mesh.is_watertight, mesh.body_count, mesh.euler_number)
        qa = measured["query_audits"][obj["model_id"]]
        test_file = folder / "fresh-queries.npz"
        assert qa["queries_sha256"] == sha256(test_file) and qa["registry_sha256"] == measured["registry_sha256"]
        assert test_file.stat().st_mtime_ns >= (run / "selected.json").stat().st_mtime_ns
        with np.load(test_file) as archive:
            data = dict(archive)
        splits = [set(map(tuple, a)) for a in (prepared.arrays["train_x"], prepared.arrays["validation_x"],
                                               data["common"], data["broad"])]
        assert all(a.isdisjoint(b) for a, b in combinations(splits, 2))
        count = plan["counts"]["eval"]
        assert len(data["common"]) == len(data["broad"]) == count
        assert np.bincount(data["group"]).tolist() == [count // 4] * 4
        probe = np.random.default_rng(plan["data_seed_base"] + 100 * index + 6).choice(count, 64, replace=False)
        magnitudes, exact = {}, {}
        for profile, target in (("common", "sdf"), ("broad", "broad_sdf")):
            coords, labels = data[profile], data[target]
            exact[profile], magnitudes[profile] = exhaustive_distances(mesh, coords, labels)
            disagreements = int(np.count_nonzero(mesh.contains(coords[probe]) != (labels[probe] < 0)))
            assert disagreements == qa["profiles"][profile]["ray_sign_disagreements"]
            if profile + "_winding_sdf" in data:
                alt = data[profile + "_winding_sdf"]
                assert np.array_equal(alt < 0, np.abs(winding_number(mesh, coords)) > .5)
        anchors = {}
        for row in (r for r in measured["results"] if r["model_id"] == obj["model_id"]):
            method = row["method"]
            path = run / row["checkpoint"]
            assert registry[key(row)].items() <= row.items() and sha256(path) == row["sha256"]
            saved = torch.load(path, map_location="cpu", weights_only=True)
            cfg = saved["config"]
            assert cfg["samples_sha256"] == prepared.samples_sha256
            assert (cfg["model"], cfg["seed"], cfg["steps"], cfg["distance_loss"]) == (
                plan["model_args"][method][1], row["seed"], fits["steps"], fits["distance_loss"])
            assert (cfg["batch_size"], cfg["grad_batch_size"], cfg["lr"], cfg["lambda_eik"],
                    cfg["lambda_surface"], cfg["lambda_normal"], cfg["validation_every"]) == (256, 64, .001, .05, .1, .01, 100)
            if method != "mlp":
                assert (cfg["anchors"], cfg["experts"]) == ("fps", 16)
                assert anchors.setdefault(row["seed"], cfg["anchor_indices"]) == cfg["anchor_indices"]
            with path.with_name("history.csv").open() as handle:
                history = list(csv.DictReader(handle))
            best = min((float(v["validation_sdf_mse"]), int(v["step"])) for v in history if v["validation_sdf_mse"])
            assert len(history) == int(history[-1]["step"]) == fits["steps"] and best[1] == saved["selected_step"]
            model = load_model(saved).eval()
            assert sum(v.numel() for v in model.parameters()) == row["parameters"] == plan["parameters"][method]
            reference = model.forward_dense if method == "kernel" else model
            deploy = model.freeze() if method == "kernel" else model
            assert sum(x.numel() * x.element_size() for x in deploy.state_dict().values()) == row["deployed_tensor_bytes"]
            score = {k: row[k] for k in ("model_id", "method", "seed")}
            with np.load(path.with_name("predictions.npz")) as predictions:
                for profile, target, metric in (("common", "sdf", "mae"), ("broad", "broad_sdf", "broad_mae")):
                    arr = predict(reference, data[profile])
                    np.testing.assert_allclose(arr, predictions[profile], rtol=1e-4, atol=2e-6)
                    if method == "kernel":
                        max_difference = max(max_difference, float(np.abs(arr - predictions[profile]).max()))
                    np.testing.assert_allclose(np.abs(arr - data[target]).mean(), row[metric], rtol=1e-5, atol=1e-7)
                    if profile + "_winding_sdf" in data:
                        np.testing.assert_allclose(np.abs(arr - data[profile + "_winding_sdf"]).mean(),
                                                   row[profile + "_winding_mae"], rtol=1e-5, atol=1e-7)
                    score[metric] = float(np.abs(arr - exact[profile]).mean())
                pred = predictions["common"]
                mask = data["group"] == 3
                inside, outside = mask & (data["sdf"] < 0), mask & (data["sdf"] > 0)
                assert np.isclose(((pred[inside] < 0).mean() + (pred[outside] > 0).mean()) / 2, row["offset_sign"])
            exact_scores.append(score)
            assert len(row["query_ms_repeats"]) == 7 and row["query_ms"] == median(row["query_ms_repeats"]) > 0
            if method == "kernel":
                assert len(row["build_ms_repeats"]) == 7 and median(row["build_ms_repeats"]) == row["build_ms"] > 0
                assert median(row["dense_ms_repeats"]) == row["dense_ms"] > 0
                max_gradient = max(max_gradient, check_gradients(model, data["common"][probe]))
            else:
                assert row["build_ms"] == 0
            geom = row["geometry"]
            assert geom["grid_resolution"] == fits["grid_resolution"]
            if geom["reconstruction_status"] == "extracted":
                surface = trimesh.load_mesh(path.with_name("selected.ply"), process=False)
                indicators = (surface.is_watertight, surface.body_count, surface.euler_number)
                assert indicators == (geom["reconstruction_watertight"], geom["reconstruction_components"], geom["reconstruction_euler_number"])
                assert (indicators == source_topology) == row["topology_match"]
                meshes += 1
            else:
                assert not row["topology_match"] and not path.with_name("selected.ply").exists()
        verified[obj["model_id"]] = {"queries_sha256": sha256(test_file), "samples_sha256": prepared.samples_sha256,
            "mesh_sha256": prepared.metadata["mesh_sha256"], "magnitudes": magnitudes}
        print(f"Verified {obj['category']} weights, labels and surfaces", flush=True)
    audit = {"plan_sha256": sha256(PLAN), "measurements_sha256": sha256(run / "measurements.json"),
             "registry_sha256": measured["registry_sha256"], "replayed_weights": len(exact_scores), "reloaded_meshes": meshes,
             "kernel_weights_verified": sum(r["method"] == "kernel" for r in selected),
             "max_abs_dense_vs_deployed_error": max_difference, "max_abs_float64_gradient_error": max_gradient,
             "exhaustive_test_distances": sum(m["queries"] for o in verified.values() for m in o["magnitudes"].values()),
             "disjoint_splits": True, "objects": verified, "exhaustive_scores": exact_scores}
    save(run / "audit.json", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    verify(parser.parse_args().run.resolve())
