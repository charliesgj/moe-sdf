"""Compare the two selected checkpoints in every pair on identical new development samples."""
import argparse
import csv
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import torch
import trimesh

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))

from sdf_project.anchor_metrics import anchor_coverage
from sdf_project.journal import record, sha256
from sdf_project.mesh_data import PreparedMesh, sample_surface
from sdf_project.mesh_evaluation import extract_surface
from sdf_project.models import load_model

PILOT = OUT.parent / "topology-recovery-pilot"
queries = runpy.run_path(str(PILOT / "prepare_and_train.py"))["queries"]
scores = runpy.run_path(str(PILOT / "diagnose.py"))["scores"]


def read(path):
    return json.loads(path.read_text())


def sample_object(plan, object_id, data, output):
    settings = plan["development_queries"]
    qseed, pseed = settings["seeds"][object_id]
    mesh = data.mesh()
    x, sdf, group = queries(mesh, settings["counts"]["sdf"], qseed)
    p, n = sample_surface(mesh, settings["counts"]["surface"], np.random.default_rng(pseed))
    used = np.concatenate([data.arrays["train_x"], data.arrays["validation_x"]])
    if set(map(tuple, used)).intersection(map(tuple, x)):
        raise ValueError("Development queries overlap training or selection queries")
    path = output / object_id / "development.npz"
    np.savez_compressed(path, x=x, sdf=sdf, group=group, p=p, n=n)
    return x, sdf, group, p, n


def evaluate(pair, method, samples, data, reference_config, output):
    path = ROOT / pair[method]
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    differences = {k for k in set(config) | set(reference_config) if config.get(k) != reference_config.get(k)}
    if differences != (set() if method == "fps" else {"out", "anchors", "anchor_indices"}):
        raise ValueError(f"Unmatched training configuration: {differences}")
    ids = data.anchor_indices(16, pair["seed"] + 100, method).tolist()
    if ids != config["anchor_indices"] or config["anchors"] != method:
        raise ValueError("Anchor selection differs from recorded policy")
    with (path.parent / "history.csv").open() as history:
        rows = list(csv.DictReader(history))
    best = min((float(r["validation_sdf_mse"]), int(r["step"])) for r in rows if r["validation_sdf_mse"])
    if len(rows) != 12000 or checkpoint["selected_step"] != best[1]:
        raise ValueError("Incomplete training or wrong validation checkpoint")
    model = load_model(checkpoint).eval()
    if not torch.equal(model.points, data.tensor("train_p")[ids]):
        raise ValueError("Checkpoint anchors differ from training samples")
    x, target, group, p, n = samples
    with torch.inference_mode():
        prediction = torch.cat([model(chunk) for chunk in torch.from_numpy(x).split(1024)]).numpy()
    coverage = anchor_coverage(torch.from_numpy(p), torch.from_numpy(n), model.points, model.normals)
    if method == "fps":
        mesh_path = ROOT / pair["fps_mesh"]
        if sha256(mesh_path) != pair["fps_mesh_sha256"]:
            raise ValueError("Reference mesh changed")
        mesh = trimesh.load_mesh(mesh_path, process=False)
    else:
        mesh, _ = extract_surface(model, 128)
        mesh_path = path.parent / "selected-r128.ply"
        if mesh is not None:
            mesh.export(mesh_path)
    correct = bool(mesh is not None and mesh.is_watertight and mesh.body_count == 1
                   and mesh.euler_number == data.metadata["euler_number"])
    np.save(path.parent / "development_prediction.npy" if method == "random" else
            output / pair["object_id"] / f"fps-s{pair['seed']}-prediction.npy", prediction)
    return {"object": pair["object_id"], "seed": pair["seed"], "method": method, "selected_step": best[1],
            "checkpoint_sha256": sha256(path), "mesh_sha256": sha256(mesh_path) if mesh is not None else None,
            "mae": scores(prediction, target)["mae"], "coverage_p95": coverage["euclidean_p95"],
            "coverage_mean": coverage["euclidean_mean"],
            "paired_sign": scores(prediction[group == 3], target[group == 3])["balanced_sign_accuracy"],
            "topology_match": int(correct)}


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT, help="Study directory created by train_pairs.py")
    output = parser.parse_args().out.resolve()
    plan = read(output / "plan.json")
    registry = read(output / "pairs.json")
    if registry["plan_sha256"] != sha256(output / "plan.json"):
        raise ValueError("Evaluation plan changed")
    if (output / "summary.json").exists():
        raise SystemExit("Results already exist")
    for pair in registry["pairs"]:
        if not (ROOT / pair["random"]).is_file() or sha256(ROOT / pair["fps"]) != pair["fps_sha256"]:
            raise ValueError("Both selected checkpoints must exist before evaluation")
    results = []
    hashes = {}
    for oid in plan["objects"]:
        members = [p for p in registry["pairs"] if p["object_id"] == oid]
        data = PreparedMesh(ROOT / members[0]["data"], mode="train")
        samples = sample_object(plan, oid, data, output)
        hashes[oid] = sha256(output / oid / "development.npz")
        for pair in members:
            reference = read((ROOT / pair["fps"]).parent / "config.json")
            for method in plan["methods"]:
                results.append(evaluate(pair, method, samples, data, reference, output))
        print(f"Evaluated all six checkpoints for {oid}", flush=True)
    with (output / "cells.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    metrics = ["mae", "coverage_p95", "coverage_mean", "paired_sign", "topology_match"]
    def means(rows):
        return {method: {m: float(np.mean([r[m] for r in rows if r["method"] == method])) for m in metrics}
                for method in plan["methods"]}
    by_object = {oid: means([r for r in results if r["object"] == oid]) for oid in plan["objects"]}
    paired = []
    for fps, random in zip(results[::2], results[1::2], strict=True):
        paired.append({"object": fps["object"], "seed": fps["seed"],
                       **{m: fps[m] - random[m] for m in metrics}})
    summary = {"development_sha256": hashes, "cells": len(results), "by_object": by_object,
               "macro": means(results), "paired_fps_minus_random": paired,
               "fps_lower_mae": sum(p["mae"] < 0 for p in paired),
               "fps_lower_coverage_p95": sum(p["coverage_p95"] < 0 for p in paired)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    record("Paired anchor evaluation completed", f"Nine matched pairs on fresh development queries. "
           f"FPS has lower coverage p95 in {summary['fps_lower_coverage_p95']}/9 and lower MAE in "
           f"{summary['fps_lower_mae']}/9.", {"summary_sha256": sha256(output / "summary.json")}, output)
    print(json.dumps(summary["macro"], indent=2))


if __name__ == "__main__":
    main()
