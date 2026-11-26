"""Three predeclared development trials; original test queries are never loaded."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from sdf_project.journal import record, sha256
from sdf_project.mesh_data import PreparedMesh, sample_surface, signed_distance

GROUPS = ["uniform", "gaussian_0.003", "gaussian_0.01", "paired_normal_0.003"]


def queries(mesh, count, seed):
    assert count % 8 == 0
    rng = np.random.default_rng(seed)
    quota = count // 4
    parts = [rng.uniform(-1, 1, (quota, 3)).astype(np.float32)]
    for std in [.003, .01]:
        p, _ = sample_surface(mesh, quota, rng)
        parts.append((p + rng.normal(0, std, p.shape)).astype(np.float32))
    p, n = sample_surface(mesh, quota // 2, rng)
    # Adjacent entries share a surface point, with +delta then -delta.
    parts.append(np.stack([p + .003*n, p - .003*n], axis=1).reshape(-1, 3))
    x = np.concatenate(parts).astype(np.float32)
    y = signed_distance(mesh, x)
    groups = np.repeat(np.arange(4, dtype=np.int8), quota)
    return x, y, groups


def main():
    plan = json.loads((OUT / "plan.json").read_text())
    source = PreparedMesh(ROOT / "data/prepared/subset-step5/1536353", mode="train")
    assert not any(k.startswith("test_") for k in source.arrays)
    mesh = source.mesh()
    data_root = ROOT / "data/prepared/topology-recovery-pilot"
    if data_root.exists():
        raise ValueError("Preserve existing pilot datasets; do not overwrite")
    data_root.mkdir(parents=True)
    record("Pilot data preparation started", "Training-only archives omit historical test arrays; "
           "PreparedMesh mode=train needs none. This clarifies loader compatibility in the frozen plan, "
           "without changing sampling or selection. Additional surface diagnostic seed8002, 4096 points, "
           "declared before training; validation only, no model-selection changes.",
           {"plan_sha256": sha256(OUT / "plan.json"), "surface_diagnostic_seed": 8002}, OUT)
    vx, vy, vg = queries(mesh, 4096, plan["common_validation_seed"])
    fx, fy, fg = queries(mesh, 32768, plan["fine_training_seed"])
    assert np.array_equal(vx, queries(mesh, 4096, plan["common_validation_seed"])[0])
    assert not set(map(tuple, vx)).intersection(map(tuple, fx))
    assert not set(map(tuple, vx)).intersection(map(tuple, source.arrays["train_x"]))
    vp, vn = sample_surface(mesh, 4096, np.random.default_rng(8002))
    np.savez_compressed(OUT / "validation_diagnostics.npz", x=vx, sdf=vy, group=vg, p=vp, n=vn)
    summary = {"groups": GROUPS, "object_id": "1536353", "profiles": {},
               "historical_test_queries_loaded": False,
               "validation_diagnostics_sha256": sha256(OUT / "validation_diagnostics.npz")}
    for profile in ["original", "fine"]:
        target = data_root / profile
        target.mkdir()
        arrays = dict(source.arrays)
        arrays.update(validation_x=vx, validation_sdf=vy)
        if profile == "fine":
            arrays.update(train_x=fx, train_sdf=fy)
        np.savez_compressed(target / "samples.npz", **arrays)
        for name in ["mesh.npz", "ground_truth_normalized.ply"]:
            shutil.copy2(source.directory / name, target / name)
        metadata = json.loads(json.dumps(source.metadata))
        metadata["parent_samples_sha256"] = source.samples_sha256
        metadata["samples_sha256"] = sha256(target / "samples.npz")
        metadata["pilot"] = {"profile": profile, "test_arrays_present": False,
             "train_query_seed": 1142 if profile == "original" else 7001,
             "common_validation_seed": 8001, "common_validation_groups": GROUPS,
             "train_surface_samples_unchanged": True}
        metadata["seeds"] = {"train": 1142 if profile == "original" else 7001,
                             "validation": 8001, "train_surface": 1146}
        metadata["settings"].update(out=str(target.relative_to(ROOT)), seed=None)
        metadata["query_distribution"] = ("original half-uniform/half-Gaussian0.05 training; "
              if profile == "original" else "equal uniform/Gaussian0.003/Gaussian0.01/paired-normal0.003 training; ") + "common equal-group validation"
        (target / "metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
        prepared = PreparedMesh(target, mode="train")
        assert np.array_equal(prepared.arrays["train_p"], source.arrays["train_p"])
        assert np.array_equal(prepared.arrays["train_n"], source.arrays["train_n"])
        inside = prepared.arrays["train_sdf"] < 0
        summary["profiles"][profile] = {"samples_sha256": prepared.samples_sha256,
            "training_inside_fraction": float(inside.mean()),
            "validation_inside_fraction": float((vy < 0).mean()),
            "validation_group_inside_fraction": {g: float((vy[vg == i] < 0).mean())
                                                  for i, g in enumerate(GROUPS)}}
    a = PreparedMesh(data_root / "original", mode="train")
    b = PreparedMesh(data_root / "fine", mode="train")
    for key in ["validation_x", "validation_sdf", "train_p", "train_n"]:
        assert np.array_equal(a.arrays[key], b.arrays[key]), key
    for key in ["train_x", "train_sdf"]:
        assert np.array_equal(a.arrays[key], source.arrays[key]), key
    (OUT / "data_audit.json").write_text(json.dumps(summary, indent=2)+"\n")
    record("Pilot data preparation verified", "Two independent-profile training archives share exactly "
           "the same fresh validation and original surface/normal samples; original training queries "
           "are unchanged. Fine labels use triangle SDF, not assumed normal-offset signs.", summary, OUT)
    for trial in plan["trials"]:
        command = [sys.executable, "-u", "-m", "sdf_project.train", "--model", "baseline",
           "--width", "99", "--depth", "3", "--seed", "0", "--steps", str(trial["steps"]),
           "--log-every", "1000", "--data", str((data_root / trial["profile"]).relative_to(ROOT)),
           "--out", str((OUT / trial["name"]).relative_to(ROOT))]
        print("Starting", trial["name"], flush=True)
        with (OUT / (trial["name"]+".stdout.log")).open("w") as handle:
            subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)
        print("Completed", trial["name"], flush=True)


if __name__ == "__main__":
    main()
