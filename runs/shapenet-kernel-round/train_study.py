"""Train the prespecified three-way ShapeNet comparison on the selected source meshes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLAN = HERE / "plan.json"
INPUTS = ROOT / "data/raw/shapenet-kernel-round"
RUN = ROOT / "runs/shapenet-kernel-comparison"
sys.path[:0] = [str(ROOT / "runs/shapenet-extension"), str(ROOT / "runs/distance-fit-round"), str(ROOT)]
from audit_results import audit_inputs, read
from compare import prepare, train_fit
from train_round import freeze
from sdf_project.journal import record, sha256
from sdf_project.mesh_data import PreparedMesh


def fit(job, plan, out):
    directory, obj, method, seed = job
    fits = plan["fits"]
    loss = fits["distance_loss"]
    folder = directory / f"{method}-{loss}-s{seed}"
    checkpoint = folder / "checkpoint.pt"
    if (folder / "training_summary.json").is_file() and checkpoint.is_file():
        config = read(folder / "config.json")
        assert (config["seed"], config["model"], config["distance_loss"], config["steps"]) == (
            seed, plan["model_args"][method][1], loss, fits["steps"])
        assert config["samples_sha256"] == read(directory / "data/metadata.json")["samples_sha256"]
        return {"category": obj["category"], "model_id": obj["model_id"], "method": method, "seed": seed,
                "checkpoint": str(checkpoint.relative_to(out)), "sha256": sha256(checkpoint)}
    return train_fit(directory, obj, method, seed, fits["steps"], out, loss, model_args=plan["model_args"][method])


def train(inputs, out, workers):
    torch.set_num_threads(1)
    plan = read(PLAN)
    manifest = inputs / "manifest.json"
    objects = read(manifest)
    receipts = audit_inputs(manifest, PLAN)
    assert [obj["synset"] for obj in objects] == [c["synset"] for c in plan["categories"]]
    assert all(sha256(ROOT / p) == digest for p, digest in plan["prior_manifests"].items())
    seen = set(plan["excluded_shape_ids"]) | set(plan["excluded_shape_hashes"])
    for obj in objects:
        keys = {obj["model_id"], obj["sha256"], obj["raw_sha256"]}
        assert seen.isdisjoint(keys) and obj["revision"] == plan["revision"]
        seen.update(keys)
    out.mkdir(parents=True, exist_ok=True)
    fits = plan["fits"]
    source_files = ["sdf_project/train.py", "sdf_project/models.py", "sdf_project/kernel_model.py",
                    "runs/shapenet-extension/compare.py", "runs/shapenet-kernel-round/train_study.py"]
    freeze(out / "protocol.json", {"plan_sha256": sha256(PLAN), "input_manifest_sha256": sha256(manifest),
           "objects": objects, "geometry": receipts, "fits": fits, "model_args": plan["model_args"],
           "source_sha256": {p: sha256(ROOT / p) for p in source_files}})
    registry = out / "selected.json"
    if registry.exists():
        rows = read(registry)
        assert len(rows) == fits["expected_cells"] and all(sha256(out / r["checkpoint"]) == r["sha256"] for r in rows)
        return
    jobs = []
    for index, obj in enumerate(objects):
        directory = out / f"object-{index + 1}"
        directory.mkdir(exist_ok=True)
        data = directory / "data"
        base = plan["data_seed_base"] + 100 * index
        if not data.exists():
            with TemporaryDirectory(dir=directory) as temp:
                staging = Path(temp) / "data"
                prepare(obj, inputs / obj["path"], staging, base, plan["counts"])
                staging.rename(data)
        prepared = PreparedMesh(data, mode="train")
        assert prepared.metadata["source_sha256"] == obj["sha256"]
        assert prepared.metadata["seeds"] == {"train": base, "validation": base + 1, "train_surface": base + 2}
        jobs.extend((directory, obj, method, seed) for seed, method in product(fits["seeds"], fits["methods"]))
    assert len(jobs) == fits["expected_cells"]
    record("Three fresh ShapeNet inputs verified", "The first eligible bowl, mug and bathtub in the frozen ordering passed source checks. The 27 models share training points, tuning budget and loss within each object.", {"sampling": receipts, "protocol_sha256": sha256(out / "protocol.json")}, out)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda job: fit(job, plan, out), jobs))
    freeze(registry, rows)
    print(f"Froze {len(rows)} checkpoints", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--out", type=Path, default=RUN)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    train(args.inputs.resolve(), args.out.resolve(), args.workers)
