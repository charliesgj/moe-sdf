"""Prepare one local watertight mesh, independent train/validation/test samples."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import time
import numpy as np
from .mesh_data import normalized_mesh, sample_surface, sample_queries, signed_distance, check_signs
from .journal import record, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source-json", type=Path, help="Dataset ID, revision, original license and URL")
    parser.add_argument("--train-samples", type=int, default=32768)
    parser.add_argument("--eval-samples", type=int, default=4096)
    parser.add_argument("--surface-samples", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--near-std", type=float, default=0.05)
    args = parser.parse_args()
    if min(args.train_samples, args.eval_samples, args.surface_samples) < 16 or args.near_std <= 0:
        parser.error("Require sample counts >= 16 and near_std > 0")
    if args.out.exists():
        parser.error("Output already exists; use a new directory to preserve provenance")
    args.out.mkdir(parents=True)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    record("Mesh preparation started", f"Input: {args.input}. Fixed seeds and independent query splits.", settings, args.out)
    started = time.perf_counter()
    try:
        mesh, metadata = normalized_mesh(args.input)
        source = json.loads(args.source_json.read_text()) if args.source_json else {
            "dataset": "local file", "dataset_id": None, "license": "unspecified"}
        metadata["source"] = source
        metadata["sign_checks"] = check_signs(mesh)
        metadata["settings"] = settings
        metadata["signed_distance_convention"] = "negative inside, positive outside"
        metadata["query_distribution"] = "train/validation half uniform cube [-1,1]^3 and half isotropic Gaussian surface noise"
        metadata["normal_source"] = "outward triangle-face unit normals at area-weighted surface samples"
        arrays = {}
        # Seeds are explicit and independent. Anchor candidates come only from train_p.
        seed_offsets = {"train": 0, "validation": 1, "test_uniform": 2,
                        "test_near": 3, "train_surface": 4, "test_surface": 5}
        metadata["seeds"] = {key: args.seed + offset for key, offset in seed_offsets.items()}
        for prefix, count, distribution, offset in [
            ("train", args.train_samples, "mixed", 0),
            ("validation", args.eval_samples, "mixed", 1),
            ("test_uniform", args.eval_samples, "uniform", 2),
            ("test_near", args.eval_samples, "near", 3),
        ]:
            x = sample_queries(mesh, count, np.random.default_rng(args.seed + offset), distribution, args.near_std)
            print(f"Labeling {prefix}: {len(x)} nearest-triangle signed distances", flush=True)
            sdf = signed_distance(mesh, x)
            if not np.isfinite(sdf).all():
                raise ValueError(f"Nonfinite labels in {prefix}")
            arrays[prefix + "_x"], arrays[prefix + "_sdf"] = x, sdf
        arrays["train_p"], arrays["train_n"] = sample_surface(mesh, args.surface_samples,
            np.random.default_rng(args.seed + 4))
        arrays["test_p"], arrays["test_n"] = sample_surface(mesh, args.eval_samples,
            np.random.default_rng(args.seed + 5))
        np.savez_compressed(args.out / "samples.npz", **arrays)
        np.savez_compressed(args.out / "mesh.npz", vertices=mesh.vertices, faces=mesh.faces)
        mesh.export(args.out / "ground_truth_normalized.ply")
        metadata["samples_sha256"] = sha256(args.out / "samples.npz")
        metadata["mesh_sha256"] = sha256(args.out / "mesh.npz")
        metadata["dependencies"] = {name: importlib.metadata.version(name)
            for name in ["numpy", "trimesh", "scipy", "rtree"]}
        metadata["preparation_seconds"] = time.perf_counter() - started
        (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        record("Mesh preparation completed", f"Prepared {len(mesh.faces)} faces; "
               f"{args.train_samples} training queries; {args.eval_samples} queries per held-out split. "
               f"Sign checks: {metadata['sign_checks']}. No model has used the test queries.", metadata, args.out)
        print(json.dumps(metadata, indent=2), flush=True)
    except Exception as exc:
        record("Mesh preparation failed", f"{type(exc).__name__}: {exc}", {"error": repr(exc)}, args.out)
        raise


if __name__ == "__main__":
    main()
