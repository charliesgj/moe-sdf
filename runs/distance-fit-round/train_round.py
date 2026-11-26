"""Fit the four predeclared distance-loss/model combinations on fresh meshes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "runs/object-extension"), str(ROOT / "runs/shapenet-extension"), str(ROOT)]
from compare import MODELS, prepare, train_fit
from fetch_models import save
from study import check_inputs
from sdf_project.journal import record, sha256
from sdf_project.mesh_data import PreparedMesh

PLAN = HERE / "plan.json"
DEFAULT_INPUTS = ROOT / "data/raw/distance-fit-round"
DEFAULT_RUN = ROOT / "runs/distance-fit-comparison"


def read(path):
    return json.loads(path.read_text())


def freeze(path, contents):
    if path.exists():
        if read(path) != contents:
            raise ValueError(f"Existing frozen record differs: {path}")
    else:
        save(path, contents)


def fit_cell(job):
    folder, obj, method, loss, seed, steps, out = job
    run = folder / f"{method}-{loss}-s{seed}"
    ck = run / "checkpoint.pt"
    if (run / "training_summary.json").exists():
        cfg = read(run / "config.json")
        assert (cfg["distance_loss"], cfg["model"], cfg["seed"], cfg["steps"], cfg["samples_sha256"]) == (
            loss, MODELS[method][1], seed, steps, read(folder / "data/metadata.json")["samples_sha256"])
        rec = {"category":obj["category"], "model_id":obj["model_id"], "method":method,
               "seed":seed, "checkpoint":str(ck.relative_to(out)), "sha256":sha256(ck)}
    else:
        rec = train_fit(folder, obj, method, seed, steps, out, distance_loss=loss)
    return {**rec, "distance_loss":loss}


def train(inputs, out, workers):
    torch.set_num_threads(1)
    plan = read(PLAN)
    objs, receipts = check_inputs(inputs, plan, PLAN)
    freeze(inputs / "manifest.json", objs)
    out.mkdir(parents=True, exist_ok=True)
    protocol = {"plan_sha256":sha256(PLAN), "input_manifest_sha256":sha256(inputs / "manifest.json"),
                "objects":objs, "fits":plan["fits"], "model_args":MODELS, "counts":plan["data_counts"],
                "data_seed_base":plan["data_seed_base"], "geometry_checks":receipts,
                "train_source_sha256":sha256(ROOT / "sdf_project/train.py"),
                "model_source_sha256":sha256(ROOT / "sdf_project/models.py")}
    freeze(out / "protocol.json", protocol)
    if (out / "selected.json").exists():
        frozen = read(out / "selected.json")
        assert len(frozen) == plan["fits"]["expected_cells"] and all(sha256(out / v["checkpoint"]) == v["sha256"] for v in frozen)
        return
    jobs = []
    counts = plan["data_counts"]
    for index, obj in enumerate(objs):
        folder = out / f"object-{index+1}"
        folder.mkdir(exist_ok=True)
        seed_base = plan["data_seed_base"] + 100*index
        data = folder / "data"
        if not data.exists():
            with TemporaryDirectory(dir=folder) as tmp:
                staging = Path(tmp) / "data"
                prepare(obj, inputs / obj["path"], staging, seed_base,
                        {"train":counts["train"], "eval":counts["validation"], "surface":counts["train_surface"]})
                staging.rename(data)
        prepared = PreparedMesh(data, mode="train")
        assert prepared.metadata["source_sha256"] == obj["sha256"]
        assert prepared.metadata["seeds"] == {"train":seed_base,"validation":seed_base+1,"train_surface":seed_base+2}
        assert (len(prepared.arrays["train_x"]),len(prepared.arrays["validation_x"]),len(prepared.arrays["train_p"])) == (
            counts["train"], counts["validation"], counts["train_surface"])
        for seed, loss, method in product(plan["fits"]["seeds"],plan["fits"]["distance_losses"],plan["fits"]["methods"]):
            jobs.append((folder,obj,method,loss,seed,plan["fits"]["steps"],out))
    assert len(jobs) == plan["fits"]["expected_cells"]
    record("New objects and paired training inputs frozen",
           f"Selected six previously unfitted objects. All {len(jobs)} fits share the predeclared data and arm budgets. "
           "Selected weights will be frozen before fresh evaluation queries are created.",
           {"protocol_sha256":sha256(out/"protocol.json"), "workers":workers,
            "sample_hashes":[read(out/f"object-{i}/data/metadata.json")["samples_sha256"] for i in range(1,len(objs)+1)]},out)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        frozen = list(pool.map(fit_cell, jobs))
    freeze(out / "selected.json", frozen)
    print(f"Froze {len(frozen)} selected checkpoints", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    train(args.inputs.resolve(), args.out.resolve(), args.workers)
