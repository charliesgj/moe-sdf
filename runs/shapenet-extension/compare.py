"""Run the two-method comparison on locally supplied ShapeNet meshes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import runpy
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sdf_project.journal import sha256
from sdf_project.mesh_data import check_signs, normalized_mesh, sample_queries, sample_surface, signed_distance
from sdf_project.mesh_evaluation import extract_surface
from sdf_project.models import load_model

fine_queries = runpy.run_path(str(ROOT / "runs/topology-recovery-pilot/prepare_and_train.py"))["queries"]
MODELS = {"mlp": ["--model", "baseline", "--width", "99", "--depth", "3"],
          "learned": ["--model", "attention", "--width", "32", "--depth", "2",
                      "--experts", "16", "--anchors", "fps", "--attention-mode", "learned"]}


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def prepare(entry, source, dest, seed, counts):
    dest.mkdir(parents=True)
    mesh, meta = normalized_mesh(source)
    meta.update(source=entry, sign_checks=check_signs(mesh))
    train_x, train_sdf, _ = fine_queries(mesh, counts["train"], seed)
    val_x, val_sdf, _ = fine_queries(mesh, counts["eval"], seed + 1)
    p, n = sample_surface(mesh, counts["surface"], np.random.default_rng(seed + 2))
    np.savez_compressed(dest / "samples.npz", train_x=train_x, train_sdf=train_sdf,
                        validation_x=val_x, validation_sdf=val_sdf, train_p=p, train_n=n)
    np.savez_compressed(dest / "mesh.npz", vertices=mesh.vertices, faces=mesh.faces)
    meta.update(samples_sha256=sha256(dest / "samples.npz"), mesh_sha256=sha256(dest / "mesh.npz"),
                seeds={"train": seed, "validation": seed + 1, "train_surface": seed + 2})
    save(dest / "metadata.json", meta)
    return mesh


def train_fit(directory, entry, name, seed, steps, out, distance_loss=None, *, model_args=None):
    label = name if distance_loss is None else f"{name}-{distance_loss}"
    run = directory / f"{label}-s{seed}"
    architecture = MODELS[name] if model_args is None else model_args
    argv = [sys.executable, "-u", "-m", "sdf_project.train", *architecture, "--data", str(directory / "data"),
            "--out", str(run), "--seed", str(seed), "--steps", str(steps),
            "--device", "cpu", "--threads", "1", "--log-every", "2000"]
    if distance_loss is not None:
        argv.extend(["--distance-loss", distance_loss])
    with run.with_suffix(".log").open("w") as log:
        subprocess.run(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    checkpoint = run / "checkpoint.pt"
    print(f"Trained {entry['category']} {label}, seed {seed}", flush=True)
    return {"category": entry["category"], "model_id": entry["model_id"], "method": name,
            "seed": seed, "checkpoint": str(checkpoint.relative_to(out)), "sha256": sha256(checkpoint)}


def compare(manifest, out, *, dataset="ShapeNetCore v2", seeds=(0, 1, 2),
            steps=12000, resolution=128, counts=None, workers=1, data_seed_base=261001):
    counts = counts or {"train": 32768, "eval": 4096, "surface": 8192}
    entries = json.loads(manifest.read_text())
    files = [(manifest.parent / entry["path"]).resolve() for entry in entries]
    if not entries or any(not p.is_file() for p in files):
        raise ValueError("The manifest must point to accessible local OBJ files")
    if len({(e["category"], e["model_id"]) for e in entries}) != len(entries):
        raise ValueError("Each category/model pair must be unique")
    source_hashes = [sha256(p) for p in files]
    for entry, digest in zip(entries, source_hashes, strict=True):
        if "sha256" in entry and entry["sha256"] != digest:
            raise ValueError(f"Source hash differs from the selection manifest for {entry['model_id']}")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    protocol = {"dataset": dataset, "seeds": seeds, "steps": steps, "resolution": resolution,
                "counts": counts, "models": MODELS, "objects": entries, "source_sha256": source_hashes,
                "training_workers": workers, "data_seed_base": data_seed_base}
    save(out / "protocol.json", protocol)
    accepted, failures, registry = [], [], []
    for index, (entry, path) in enumerate(zip(entries, files, strict=True)):
        directory = out / f"object-{index + 1}"
        seed = data_seed_base + 100 * index
        try:
            mesh = prepare(entry, path, directory / "data", seed, counts)
        except ValueError as error:
            failures.append({"category": entry["category"], "model_id": entry["model_id"], "reason": str(error)})
            save(out / "geometry-failures.json", failures)
            continue
        print(f"Prepared {entry['category']} ({len(mesh.faces)} faces)", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(train_fit, directory, entry, name, training_seed, steps, out)
                       for training_seed in seeds for name in MODELS]
            records = [future.result() for future in futures]
        registry.extend(records)
        accepted.append((directory, mesh, seed, records))
    save(out / "selected.json", registry)
    print(f"Froze {len(registry)} checkpoint hashes before drawing test queries", flush=True)
    rows = []
    for directory, mesh, seed, records in accepted:
        x, y, group = fine_queries(mesh, counts["eval"], seed + 3)
        near = sample_queries(mesh, counts["eval"], np.random.default_rng(seed + 4), "near", .05)
        near_sdf = signed_distance(mesh, near)
        np.savez_compressed(directory / "fresh-queries.npz", x=x, sdf=y, group=group, near=near, near_sdf=near_sdf)
        for rec in records:
            path = out / rec["checkpoint"]
            if sha256(path) != rec["sha256"]:
                raise ValueError("Selected checkpoint changed")
            field = load_model(torch.load(path, map_location="cpu", weights_only=True)).eval()
            with torch.inference_mode():
                def predict(points):
                    return torch.cat([field(q) for q in torch.from_numpy(points).split(1024)]).numpy()
                error = np.abs(predict(x) - y)
                broad = float(np.abs(predict(near) - near_sdf).mean())
                batch = torch.from_numpy(x[:1024])
                for _ in range(3):
                    field(batch)
                times = []
                for _ in range(7):
                    start = perf_counter()
                    for _ in range(20):
                        field(batch)
                    times.append((perf_counter() - start) * 1000 / 20)
            surface, info = extract_surface(field, resolution)
            if surface is not None:
                surface.export(path.parent / "selected.ply")
            matched = bool(surface is not None and surface.is_watertight and surface.body_count == 1
                           and surface.euler_number == mesh.euler_number)
            rows.append({**rec, "mae": float(error.mean()), "broad_near_mae": broad, "topology_match": matched,
                         "geometry": info, "timing_queries": len(batch), "median_cpu_ms": float(np.median(times))})
        print(f"Evaluated {records[0]['category']} on fresh queries and the {resolution}³ grid", flush=True)
    summary = {"dataset": dataset, "planned": len(entries) * len(seeds) * len(MODELS), "completed": len(rows),
               "geometry_failures": failures, "results": rows}
    if len(rows) == summary["planned"]:
        summary["macro"] = {name: {metric: float(np.mean([r[metric] for r in rows if r["method"] == name]))
                                   for metric in ("mae", "broad_near_mae", "median_cpu_ms", "topology_match")}
                            for name in MODELS}
    save(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1, help="Concurrent training processes. Evaluation is serial.")
    args = parser.parse_args()
    result = compare(args.manifest.resolve(), args.out.resolve(), workers=args.workers)
    print(f"Completed {result['completed']}/{result['planned']} cells")
    if result["completed"] != result["planned"]:
        raise SystemExit(1)
