"""Verify the packaged report, checkpoints and examples inside a relocated copy."""
import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import platform
import time
import traceback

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


ROOT = Path(__file__).resolve().parents[1]
VERIFICATION = ROOT / "outputs/local-verification.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare_summary(expected, actual):
    if __package__:
        from .portable import compare_summary as compare
    else:
        from portable import compare_summary as compare
    compare(expected,actual)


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
    compare_summary(original,read(folder / "comparison.json"))
    assert (study / "REPORT-replay.md").read_text(encoding="utf-8") == (study / "REPORT.md").read_text(encoding="utf-8")
    return {"distance_fit_recorded_cells_checked": count,
            "distance_fit_object_summaries_recomputed": len(original["objects"]),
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
    compare_summary(original,read(folder / "comparison.json"))
    assert (study / "REPORT-replay.md").read_text(encoding="utf-8") == (study / "REPORT.md").read_text(encoding="utf-8")
    return {"shapenet_kernel_recorded_fits_checked": len(matrix), "shapenet_kernel_object_summaries_recomputed": len(original["objects"]),
            "shapenet_kernel_report_reproduced": True}


def verify_archive(archive_path, receipt, save_progress):
    import numpy as np
    import trimesh
    if __package__:
        from .portable import compare_mesh
    else:
        from portable import compare_mesh

    result = receipt["checks_run_here"]
    historical = receipt["historical_audit_records"]
    def stage(name):
        receipt["stage"] = name
        save_progress()

    stage("archive and manifest")
    result["archive_sha256"] = sha(archive_path)
    with tempfile.TemporaryDirectory(prefix="unpacked sdf project ") as tmp:
        there = Path(tmp).resolve()
        with ZipFile(archive_path) as archive:
            assert archive.testzip() is None
            result["archive_files"] = len(archive.namelist())
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError("Duplicate archive member")
            # The manifest identifies the exact shipped bytes, including the
            # portable copies of historical metadata written by the packager.
            manifest_name = "moe-sdf/MANIFEST.sha256.json"
            revised = manifest_name in names
            if not revised and ("moe-sdf/submission/verify.py" in names or "moe-sdf/runs/expert-budget/plan.json" in names):
                raise ValueError("Revised archive is missing its integrity manifest")
            receipt["scope"] = "budget study and prior studies" if revised else "legacy handoff"
            if revised:
                manifest = json.loads(archive.read(manifest_name))
                assert set(manifest) == set(names) - {manifest_name}, "Archive manifest inventory mismatch"
                for name, expected in manifest.items():
                    assert hashlib.sha256(archive.read(name)).hexdigest() == expected, f"Artifact checksum mismatch: {name}"
                result["manifest_files_verified"] = len(manifest)
                weights = [name for name in manifest if name.endswith("/checkpoint.pt")]
                assert len(weights) == 117, f"Expected 117 distinct checkpoint files; found {len(weights)}"
                result["shipped_checkpoint_files"] = len(weights)
            else:
                result["manifest_files_verified"] = None  # legacy archives predate this manifest
            archive.extractall(there)
        project = there / "moe-sdf"
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", MPLCONFIGDIR=str(there / "matplotlib"))
        env.pop("PYTHONPATH", None)
        for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
            env[variable] = "1"

        def run(args):
            started = time.monotonic()
            proc = subprocess.run([sys.executable, *args], cwd=project, env=env, encoding="utf-8", errors="replace",
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            receipt["commands"].append(dict(stage=receipt["stage"], args=args, exit_code=proc.returncode,
                                            seconds=round(time.monotonic()-started, 3)))
            if proc.returncode:
                raise RuntimeError(f"{args[0]} failed with exit {proc.returncode}\n{proc.stdout[-3000:]}")
            return proc.stdout

        stage("packaged documents and original checkpoints")
        location = run(["-c", "from pathlib import Path; import sdf_project; print(Path(sdf_project.__file__).resolve())"])
        assert Path(location.strip()).is_relative_to(project), location
        entries = 0
        distance_report = project / "runs/distance-fit-round/REPORT.md"
        kernel_report = project / "runs/shapenet-kernel-round/REPORT.md"
        docs = sorted(project.glob("*.md"))
        docs.extend(path for path in (distance_report, kernel_report, project/"runs/expert-budget/README.md") if path.exists())
        for doc in docs:
            for _, dest in re.findall(r"\[([^\]]*)\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
                path = dest.strip("<>")
                if "://" in path or path.startswith("#"):
                    continue
                assert not Path(path).is_absolute() and (doc.parent / path).is_file(), (doc.name, path)
                entries += 1
        result["portable_markdown_links"] = entries
        records = read(project / "runs/multiseed-step8/selected_frozen.json")
        assert len(records) == 45 and len({(r["object_id"],r["family"],r["seed"]) for r in records}) == 45
        for cell in records:
            assert sha(project / cell["checkpoint"]) == cell["sha256"]
        result["frozen_method_checkpoints"] = len(records)
        if revised:
            run(["submission/render_report.py","--check"])
            result["pdf_build_inputs_verified"] = len(read(project/"submission/sources/report-build.json")["source_sha256"])
            stage("original 45 field fits on frozen test queries")
            run(["submission/original_fields.py", "--out", "original-fields.json"])
            original = read(project/"original-fields.json")
            assert original["status"] == "passed" and original["weights_replayed"] == 45
            result["original_fields"] = {k:original[k] for k in ("weights_replayed","prediction_queries","max_absolute_difference","inputs","family_means")}
        stage("historical study records and regenerated summaries")
        shape = project / "runs/shapenet-comparison"
        inputs = project / "data/raw/shapenetcore-v2"
        assert set(p.name for p in inputs.iterdir()) == {"manifest.json", "selection-audit.json", "selection-audit-v2.json"}
        assert set(p.name for p in shape.iterdir()) == {"protocol.json", "selected.json", "summary.json", "audit.json", "paired-errors.png"}
        replayed = verify_comparison(shape, inputs, 18)
        result["shapenet_measurement_rows_checked"] = len(read(shape/"summary.json")["results"])
        historical["shapenet"] = {"source":"runs/shapenet-comparison/audit.json",
            "reported_weight_replays":replayed["replayed_checkpoints"], "reported_triangle_labels":replayed["recomputed_triangle_labels"]}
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
        compare_summary(read(replication/"cohorts.json"),cohorts)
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
        historical["mug_sensitivity"] = {"source":"runs/object-replication/mug-sign-sensitivity.json"}
        historical["mug_sensitivity"]["recorded_queries"] = sum(e["queries"] for e in profiles)
        historical["mug_sensitivity"]["recorded_sign_changes"] = sum(e["conventions"]["nonzero_winding"]["changed_signs_vs_primary"] for e in profiles)
        run(["runs/object-extension/check_formula.py", "--out", "formula-replayed.json"])
        formula = read(project/"formula-replayed.json")
        assert formula["trained_kernel_checkpoints"] == 9 and formula["max_abs_input_gradient_error"] < 1e-10
        historical["replication"] = {"source":"runs/object-replication/audit.json",
            "reported_weight_replays":replayed["replayed_checkpoints"],"reported_triangle_labels":replayed["recomputed_triangle_labels"]}
        result.update(replication_rows_checked=len(read(replication/"summary.json")["results"]),
                      original_and_new_object_summaries_recomputed=12, kernel_formula_verified_checkpoints=9)
        for key, folder, verify in [("distance_loss","distance-fit-comparison",verify_distance_round),
                                    ("shapenet_kernel","shapenet-kernel-comparison",verify_kernel_study)]:
            result.update(verify(project, run))
            audit_file = Path("runs") / folder / "audit.json"
            audit = read(project/audit_file)
            historical[key] = {"source":audit_file.as_posix(), "reported_weight_replays":audit["replayed_weights"],
                               "reported_exhaustive_distances":audit["exhaustive_test_distances"]}
        if revised:
            run(["submission/cohort_sensitivity.py","--out","cohort-sensitivity.json"])
            sensitivity = read(project/"cohort-sensitivity.json")
            compare_summary(read(project/"submission/evidence/cohort-sensitivity.json"),sensitivity)
            result["leave_one_object_out"] = {
                "source":sensitivity["source"],"recorded_fit_rows_reaggregated":sensitivity["fit_rows"],
                "objects":sum(len(d["objects"]) for d in sensitivity["datasets"].values())}
        stage("numerical reconstruction")
        reference = next(c for c in records if (c["object_id"], c["seed"], c["family"]) == ("1536353", 0, "learned"))
        run(["-m", "sdf_project.reconstruct", "--checkpoint", reference["checkpoint"], "--out", "examples/fitting.ply"])
        output = project / "examples/fitting.ply"
        original_mesh = project / reference["geometry_out"] / "selected-r128.ply"
        assert sha(original_mesh) == reference["mesh_sha256"], "Shipped reference mesh changed"
        mesh = compare_mesh(trimesh.load_mesh(original_mesh,process=False),trimesh.load_mesh(output,process=False))
        result["example_mesh"] = {**mesh,"reference_sha256":reference["mesh_sha256"],
                                  "generated_sha256":sha(output),"exact_bytes":sha(output)==reference["mesh_sha256"]}
        stage("unit tests in relocated archive")
        tests = run(["-m", "unittest", "discover", "-s", "tests", "-q"])
        count = re.search(r"Ran (\d+) tests?", tests)
        assert count and int(count[1]) > 0 and re.search(r"^OK(?: \(.*\))?$", tests, re.M), tests[-1000:]
        result["unpacked_unit_tests"] = int(count[1])
        stage("18 saved anchor fits")
        step = project / "runs/anchors-step10"
        replay = project / "runs/anchor-replay"
        registry = read(step / "pairs.json")
        replay.mkdir()
        shutil.copy2(step/"plan.json",replay/"plan.json")
        for pair in registry["pairs"]:
            src = (project / pair["random"]).parent
            dest = replay / pair["object_id"] / src.name
            dest.mkdir(parents=True)
            for name in ["checkpoint.pt", "history.csv", "training_summary.json"]:
                shutil.copy2(src / name, dest / name)
            pair["random"] = (dest/"checkpoint.pt").relative_to(project).as_posix()
        (replay/"pairs.json").write_text(json.dumps(registry))
        # Direct evaluation of the provided weights needs no training or symlinks.
        run(["runs/anchors-step10/evaluate_pairs.py", "--out", "runs/anchor-replay"])
        old, new = read(step / "summary.json"), read(replay / "summary.json")
        with (step/"cells.csv").open() as handle:
            old_rows = list(csv.DictReader(handle))
        with (replay/"cells.csv").open() as handle:
            new_rows = list(csv.DictReader(handle))
        assert len(old_rows) == len(new_rows) == new["cells"] == old["cells"] == 18
        for expected, measured in zip(old_rows,new_rows,strict=True):
            for key in ("object","seed","method","selected_step","checkpoint_sha256","topology_match"):
                assert expected[key] == measured[key], (key,expected,measured)
            # Allow float32 evaluation drift. One balanced-sign decision at the
            # near-surface sign boundary is tested separately from field MAE.
            for key in ("mae","coverage_p95","coverage_mean","paired_sign"):
                atol = .0011 if key == "paired_sign" else 1e-6
                assert np.isclose(float(expected[key]),float(measured[key]),atol=atol,rtol=1e-5), (key,expected,measured)
        for key in ("fps_lower_mae","fps_lower_coverage_p95"):
            assert old[key] == new[key], key
        result["paired_cells_re_evaluated_from_saved_weights"] = len(new_rows)
        if revised:
            stage("expert-budget validation, predictions and topology")
            study = "runs/expert-budget"
            run([f"{study}/evaluate.py", "--work", f"{study}/checkpoints", "--verify", f"{study}/measurements.json",
                 "--geometry-workers", str(min(2,os.cpu_count() or 1)), "--receipt", "budget-replay.json"])
            budget = read(project/"budget-replay.json")
            assert budget["cells_replayed"] == 63 and budget["meshes_re_extracted"] == 63
            result["expert_budget"] = budget
            stage("expert-budget paired analysis and report tables")
            run([f"{study}/summarize.py", "--out", "budget-summary.json"])
            compare_summary(read(project/study/"summary.json"),read(project/"budget-summary.json"))
            run([f"{study}/report_tables.py", "--summary", "budget-summary.json", "--check"])
            result["expert_budget"].update(paired_results_regenerated=True, report_tables_checked=2)
            stage("independent float64 fields and source-triangle labels")
            run([f"{study}/independent.py","--out","independent-replay.json"])
            alternate = read(project/"independent-replay.json")
            saved = read(project/study/"independent-check.json")
            assert alternate["status"] == "passed" and alternate["weights"] == 63
            assert alternate["digests"] == saved["digests"] and alternate["fps_wins"] == saved["fps_wins"]
            result["independent_budget_replay"] = {k:alternate[k] for k in
                ("weights","prediction_queries","unique_labeled_queries","maximum_replay_discrepancies","fps_wins")}
        result["step8_image_links"] = len(re.findall(r"^!\[", (project / "MULTISEED_STEP8_REPORT.md").read_text(encoding="utf-8"), re.M))
        if sha(archive_path) != result["archive_sha256"]:
            raise ValueError("Archive was replaced while verification was in progress")
        result.update(pdf_sha256=sha(project / "outputs/moe-sdf-report.pdf"),
                      archive_bytes=archive_path.stat().st_size)

def main(archive_path=ROOT / "outputs/moe-sdf-submission.zip", verification=VERIFICATION):
    archive_path, verification = Path(archive_path).resolve(), Path(verification).resolve()
    if verification.suffix.lower() != ".json" or verification == archive_path:
        raise ValueError("Choose a separate JSON receipt path")
    receipt = {"schema_version":2,"started_utc":datetime.now(timezone.utc).isoformat(),
        "status":"running","stage":"environment","archive":archive_path.name,
        "environment":{"python":platform.python_version(),"platform":platform.platform(),
                       "machine":platform.machine(),"packages":{}},
        "checks_run_here":{}, "historical_audit_records":{}, "commands":[]}
    start = time.monotonic()

    def save_progress():
        receipt["elapsed_seconds"] = time.monotonic() - start
        verification.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=verification.parent, delete=False) as handle:
            json.dump(receipt,handle,indent=2,allow_nan=False)
            handle.write("\n")
        Path(handle.name).replace(verification)

    save_progress()
    try:
        if not __debug__ or os.environ.get("PYTHONOPTIMIZE","") not in ("","0"):
            raise ValueError("Verification requires Python assertions enabled in parent and child processes")
        for package in ("numpy","torch","trimesh","rtree","scipy","scikit-image","matplotlib"):
            receipt["environment"]["packages"][package] = importlib.metadata.version(package)
        verify_archive(archive_path,receipt,save_progress)
        receipt.update(status="passed",stage="complete")
    except KeyboardInterrupt:
        receipt.update(status="interrupted",error="Verification was interrupted")
        raise
    except Exception as exc:
        receipt.update(status="failed", error=str(exc) or type(exc).__name__,
                       traceback=traceback.format_exc())
        raise
    finally:
        save_progress()
        print(f"{receipt['status']}: {verification}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "outputs/moe-sdf-submission.zip")
    parser.add_argument("--out", type=Path, default=VERIFICATION)
    args = parser.parse_args()
    main(args.archive.resolve(), args.out)
