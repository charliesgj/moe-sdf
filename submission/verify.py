"""Verify the packaged report, checkpoints and examples inside a relocated copy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import trimesh

ROOT = Path(__file__).resolve().parents[1]
VERIFICATION = ROOT / "runs/shapenet-kernel-comparison/submission-verification.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify_comparison(folder, inputs, expected):
    protocol, selected, measured, replayed = (read(folder / f"{key}.json")
            for key in ("protocol", "selected", "summary", "audit"))
    assert read(inputs / "manifest.json") == protocol["objects"]
    assert replayed["summary_sha256"] == sha(folder / "summary.json")
    assert replayed["selection_registry_sha256"] == sha(folder / "selected.json")
    matrix = {(o["model_id"], s, m) for o in protocol["objects"] for s in protocol["seeds"] for m in protocol["models"]}
    cells = measured["results"]
    assert matrix == {(c["model_id"], c["seed"], c["method"]) for c in cells}
    assert len(matrix) == len(cells) == len(selected) == replayed["replayed_checkpoints"] == expected
    for frozen, cell in zip(selected, cells, strict=True):
        assert frozen.items() <= cell.items()
    for method, metrics in measured["macro"].items():
        scores = [r for r in cells if r["method"] == method]
        assert all(abs(sum(r[name] for r in scores)/len(scores) - value) < 1e-10 for name, value in metrics.items())
    return replayed


def verify_distance_round(project, run):
    folder = project / "runs/distance-fit-comparison"
    inputs = project / "data/raw/distance-fit-round"
    study = project / "runs/distance-fit-round"
    assert {p.name for p in folder.iterdir()} == {
        "protocol.json", "selected.json", "measurements.json", "comparison.json", "audit.json",
        "magnitude-sensitivity.json", "paired-errors.png",
    }
    assert {p.relative_to(inputs).as_posix() for p in inputs.rglob("*") if p.is_file()} == {
        "manifest.json", "thingi/manifest.json", "thingi/selection-audit.json",
        "shape/manifest.json", "shape/selection-audit-v2.json",
    }
    protocol = read(folder / "protocol.json")
    plan = read(study / "plan.json")
    assert protocol["fits"] == plan["fits"]
    assert protocol["objects"] == read(inputs / "manifest.json")
    assert protocol["input_manifest_sha256"] == sha(inputs / "manifest.json")
    assert protocol["train_source_sha256"] == sha(project / "sdf_project/train.py")
    assert protocol["model_source_sha256"] == sha(project / "sdf_project/models.py")

    audit = read(folder / "audit.json")
    measured = read(folder / "measurements.json")
    selected = read(folder / "selected.json")
    assert protocol["plan_sha256"] == audit["plan_sha256"] == measured["plan_sha256"] == sha(study / "plan.json")
    assert audit["selected_sha256"] == measured["registry_sha256"] == sha(folder / "selected.json")
    assert audit["measurements_sha256"] == sha(folder / "measurements.json")
    matrix = {(o["model_id"], m, loss, seed) for o in protocol["objects"] for m in plan["fits"]["methods"]
              for loss in plan["fits"]["distance_losses"] for seed in plan["fits"]["seeds"]}
    def cell_key(row):
        return row["model_id"], row["method"], row["distance_loss"], row["seed"]

    by_key = {cell_key(row): row for row in measured["results"]}
    assert matrix == set(by_key) == {cell_key(row) for row in selected}
    count = len(matrix)
    assert count == len(selected) == len(measured["results"]) == measured["completed"] == plan["fits"]["expected_cells"]
    assert count == audit["replayed_weights"] == audit["reloaded_meshes"]
    assert all(row.items() <= by_key[cell_key(row)].items() for row in selected)
    assert audit["disjoint_training_validation_and_test_coordinates"]
    assert audit["exhaustive_test_distances"] == len(protocol["objects"]) * 2 * protocol["counts"]["each_test_profile"]

    for script in ("evaluate_round", "verify_round"):
        run([f"runs/distance-fit-round/{script}.py", "--help"])
    original = read(folder / "comparison.json")
    run(["runs/distance-fit-round/summarize_round.py", "--run", "runs/distance-fit-comparison",
         "--report", "runs/distance-fit-round/REPORT-replay.md"])
    assert read(folder / "comparison.json") == original
    assert (study / "REPORT-replay.md").read_bytes() == (study / "REPORT.md").read_bytes()
    return {"distance_fit_recorded_cells_checked": count,
            "distance_fit_object_summaries_recomputed": len(original["objects"]),
            "distance_fit_exhaustive_distances_checked_locally": audit["exhaustive_test_distances"],
            "distance_fit_report_reproduced": True}


def verify_kernel_study(project, run):
    folder = project / "runs/shapenet-kernel-comparison"
    inputs = project / "data/raw/shapenet-kernel-round"
    study = project / "runs/shapenet-kernel-round"
    plan = read(study / "plan.json")
    protocol, selected, measured, audit, original = (read(folder / f"{name}.json")
            for name in ("protocol", "selected", "measurements", "audit", "comparison"))
    assert {p.name for p in folder.iterdir()} == {"protocol.json", "selected.json", "measurements.json",
                                                   "audit.json", "comparison.json", "quality-by-object.png"}
    assert {p.name for p in inputs.iterdir()} == {"manifest.json", "selection-audit-v2.json"}
    assert plan["fits"] == protocol["fits"] and protocol["objects"] == read(inputs / "manifest.json")
    assert all(sha(project / p) == digest for p, digest in {**plan["prior_manifests"], **protocol["source_sha256"]}.items())
    assert sha(inputs / "manifest.json") == protocol["input_manifest_sha256"]
    selection = read(inputs / "selection-audit-v2.json")
    assert sha(study / "plan.json") == selection["policy_sha256"] == protocol["plan_sha256"] == audit["plan_sha256"]
    assert sha(folder / "selected.json") == measured["registry_sha256"] == audit["registry_sha256"]
    assert sha(folder / "measurements.json") == audit["measurements_sha256"] == original["measurements_sha256"]
    seen = set(plan["excluded_shape_ids"]) | set(plan["excluded_shape_hashes"])
    for obj in protocol["objects"]:
        keys = {obj["model_id"], obj["raw_sha256"], obj["sha256"]}
        assert keys.isdisjoint(seen)
        seen.update(keys)
        checked = selection["categories"][obj["synset"]]["checked"]
        ids = [r["model_id"] for r in checked]
        assert ids == sorted(ids, key=lambda i: hashlib.sha256(f"{plan['order_salt']}/{obj['synset']}/{i}".encode()).hexdigest())
        assert [r["model_id"] for r in checked if r["eligible"]] == [checked[-1]["model_id"]] == [obj["model_id"]]
    matrix = {(o["model_id"], m, s) for o in protocol["objects"] for m in plan["fits"]["methods"] for s in plan["fits"]["seeds"]}
    def key(row):
        return row["model_id"], row["method"], row["seed"]

    cells = {key(r): r for r in measured["results"]}
    assert matrix == set(cells) == {key(r) for r in selected} == {key(r) for r in audit["exhaustive_scores"]}
    assert all(r.items() <= cells[key(r)].items() for r in selected)
    assert len(matrix) == len(selected) == len(measured["results"]) == measured["completed"] == audit["replayed_weights"] == plan["fits"]["expected_cells"]
    for script in ("evaluate_study", "verify_study"):
        run([f"runs/shapenet-kernel-round/{script}.py", "--help"])
    run(["runs/shapenet-kernel-round/summarize_study.py", "--run", "runs/shapenet-kernel-comparison",
         "--report", "runs/shapenet-kernel-round/REPORT-replay.md"])
    assert original == read(folder / "comparison.json")
    assert (study / "REPORT-replay.md").read_bytes() == (study / "REPORT.md").read_bytes()
    return {"shapenet_kernel_recorded_fits_checked": len(matrix), "shapenet_kernel_object_summaries_recomputed": len(original["objects"]),
            "shapenet_kernel_weights_with_dense_replay_locally": audit["kernel_weights_verified"],
            "shapenet_kernel_exhaustive_distances_checked_locally": audit["exhaustive_test_distances"],
            "shapenet_kernel_report_reproduced": True}


def main(archive_path=ROOT / "outputs/moe-sdf-submission.zip",
         verification=VERIFICATION):
    result = {}
    with tempfile.TemporaryDirectory(prefix="unpacked sdf project ") as tmp:
        there = Path(tmp).resolve()
        with ZipFile(archive_path) as archive:
            assert archive.testzip() is None
            result["archive_files"] = len(archive.namelist())
            archive.extractall(there)
        project = there / "moe-sdf"
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(there / "matplotlib"))
        env.pop("PYTHONPATH", None)

        def run(args):
            proc = subprocess.run([sys.executable, *args], cwd=project, env=env, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if proc.returncode:
                raise RuntimeError(proc.stdout[-3000:])
            return proc.stdout

        location = run(["-c", "from pathlib import Path; import sdf_project; print(Path(sdf_project.__file__).resolve())"])
        assert Path(location.strip()).is_relative_to(project), location
        entries = 0
        distance_report = project / "runs/distance-fit-round/REPORT.md"
        kernel_report = project / "runs/shapenet-kernel-round/REPORT.md"
        docs = sorted(project.glob("*.md"))
        docs.extend(path for path in (distance_report, kernel_report) if path.exists())
        for doc in docs:
            for _, dest in re.findall(r"\[([^\]]*)\]\(([^)]+)\)", doc.read_text()):
                path = dest.strip("<>")
                if "://" in path or path.startswith("#"):
                    continue
                assert not Path(path).is_absolute() and (doc.parent / path).is_file(), (doc.name, path)
                entries += 1
        result["portable_markdown_links"] = entries
        records = read(project / "runs/multiseed-step8/selected_frozen.json")
        for cell in records:
            assert sha(project / cell["checkpoint"]) == cell["sha256"]
        result["frozen_method_checkpoints"] = len(records)
        shape = project / "runs/shapenet-comparison"
        inputs = project / "data/raw/shapenetcore-v2"
        assert set(p.name for p in inputs.iterdir()) == {"manifest.json", "selection-audit.json", "selection-audit-v2.json"}
        assert set(p.name for p in shape.iterdir()) == {"protocol.json", "selected.json", "summary.json", "audit.json", "paired-errors.png"}
        replayed = verify_comparison(shape, inputs, 18)
        result.update(shapenet_objects=len(replayed["objects"]), shapenet_verified_cells=replayed["replayed_checkpoints"],
                      shapenet_triangle_labels_recomputed_locally=replayed["recomputed_triangle_labels"])
        replication = project / "runs/object-replication"
        inputs = project / "data/raw/object-extension"
        assert {p.relative_to(inputs).as_posix() for p in inputs.rglob("*") if p.is_file()} == {
            "manifest.json", "thingi/manifest.json", "shape/manifest.json", "shape/selection-audit-v2.json", "thingi/selection-audit.json"}
        assert {p.name for p in replication.iterdir()} == {"protocol.json", "selected.json", "summary.json", "audit.json",
                                                            "cohorts.json", "cohort-gains.png", "mug-sign-sensitivity.json"}
        replayed = verify_comparison(replication, inputs, 36)
        assert replayed["plan_sha256"] == sha(project / "runs/object-extension/plan.json")
        run(["runs/object-extension/summarize.py", "--run", "runs/object-replication", "--out", "cohorts-replayed.json"])
        cohorts = read(project/"cohorts-replayed.json")
        assert cohorts == read(replication/"cohorts.json")
        sensitivity = read(replication/"mug-sign-sensitivity.json")
        mug = replayed["objects"]["mug"]
        assert sensitivity["model_id"] == mug["model_id"] and sensitivity["fresh_queries_sha256"] == mug["fresh_queries_sha256"]
        assert sensitivity["primary_summary_sha256"] == replayed["summary_sha256"]
        shape_cohort = cohorts["datasets"]["ShapeNetCore v2"]["replication"]
        for metric, entry in sensitivity["profiles"].items():
            original = entry["conventions"]["primary"]
            assert abs(original["new_shapenet_moe_change_pct"] - shape_cohort["change_pct"][metric]) < 1e-8
            assert sum(entry["winding_histogram"].values()) == entry["queries"]
        profiles = list(sensitivity["profiles"].values())
        assert sum(e["probe_ray_vs_primary_disagreements"] for e in profiles) == mug["sign_disagreements_on_128_probes"]
        result["mug_sensitivity_queries_checked_locally"] = sum(e["queries"] for e in profiles)
        result["mug_winding_sign_changes"] = sum(e["conventions"]["nonzero_winding"]["changed_signs_vs_primary"] for e in profiles)
        run(["runs/object-extension/check_formula.py", "--out", "formula-replayed.json"])
        formula = read(project/"formula-replayed.json")
        assert formula["trained_kernel_checkpoints"] == 9 and formula["max_abs_input_gradient_error"] < 1e-10
        result.update(replication_fits_verified=replayed["replayed_checkpoints"],
                      replication_labels_checked_locally=replayed["recomputed_triangle_labels"],
                      original_and_new_object_summaries_recomputed=12, kernel_formula_verified_checkpoints=9)
        if distance_report.exists():
            result.update(verify_distance_round(project, run))
        if kernel_report.exists():
            result.update(verify_kernel_study(project, run))
        reference = next(c for c in records if (c["object_id"], c["seed"], c["family"]) == ("1536353", 0, "learned"))
        run(["-m", "sdf_project.reconstruct", "--checkpoint", reference["checkpoint"], "--out", "examples/fitting.ply"])
        output = project / "examples/fitting.ply"
        assert sha(output) == reference["mesh_sha256"], "Example mesh differs from frozen result"
        mesh = trimesh.load_mesh(output, process=False)
        assert mesh.is_watertight and mesh.body_count == 1 and mesh.euler_number == -2
        result.update(example_mesh_sha256=sha(output), example_vertices=len(mesh.vertices),
                      example_faces=len(mesh.faces), example_euler=mesh.euler_number)
        tests = run(["-m", "unittest", "discover", "-s", "tests", "-q"])
        assert "Ran 62 tests" in tests and tests.rstrip().endswith("OK")
        result["unpacked_unit_tests"] = 62
        step = project / "runs/anchors-step10"
        replay = project / "runs/anchor-replay"
        for pair in read(step / "pairs.json")["pairs"]:
            src = (project / pair["random"]).parent
            dest = replay / pair["object_id"] / src.name
            dest.mkdir(parents=True)
            for name in ["checkpoint.pt", "history.csv", "training_summary.json"]:
                shutil.copy2(src / name, dest / name)
        run(["runs/anchors-step10/train_pairs.py", "--out", "runs/anchor-replay"])
        run(["runs/anchors-step10/evaluate_pairs.py", "--out", "runs/anchor-replay"])
        old, new = read(step / "summary.json"), read(replay / "summary.json")
        for key in ("cells", "by_object", "macro", "paired_fps_minus_random", "fps_lower_mae", "fps_lower_coverage_p95"):
            assert old[key] == new[key], key
        result["paired_cells_re_evaluated_from_saved_weights"] = new["cells"]
        result["step8_image_links"] = len(re.findall(r"^!\[", (project / "MULTISEED_STEP8_REPORT.md").read_text(), re.M))
        result.update(archive_sha256=sha(archive_path), pdf_sha256=sha(project / "outputs/moe-sdf-report.pdf"),
                      archive_bytes=archive_path.stat().st_size)
    verification.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "outputs/moe-sdf-submission.zip")
    parser.add_argument("--out", type=Path, default=VERIFICATION)
    args = parser.parse_args()
    main(args.archive.resolve(), args.out)
