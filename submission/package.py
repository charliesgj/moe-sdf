"""Assemble the portable research submission from named, verified project artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "outputs/moe-sdf-submission.zip"


def write_archive(files, package):
    """Pin ZIP metadata so identical inputs rebuild identically with the same zlib."""
    package.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=package.parent, suffix=".zip", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with ZipFile(temporary, "w") as archive:
            def member(name, payload):
                info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                archive.writestr(info, payload, compress_type=ZIP_DEFLATED, compresslevel=5)

            manifest = {}
            for name, source in sorted(files.items()):
                payload = source.read_bytes()
                if source.name in {"run_manifest.json", "pairs.json", "metadata.json"}:
                    # Rewrite only local workspace prefixes. Read as bytes first
                    # to leave unrelated line endings and the source files intact.
                    payload = payload.replace((str(ROOT) + "/").encode(), b"./").replace(str(ROOT).encode(), b".")
                key = "moe-sdf/" + name
                member(key, payload)
                manifest[key] = hashlib.sha256(payload).hexdigest()
            member("moe-sdf/MANIFEST.sha256.json", (json.dumps(manifest, indent=2) + "\n").encode())
        temporary.replace(package)
    finally:
        temporary.unlink(missing_ok=True)


def main(package=PACKAGE, pdf=ROOT / "outputs/moe-sdf-report.pdf"):
    if __package__:
        from .render_report import check_build
    else:
        from render_report import check_build
    check_build(pdf)
    files = {}

    def add(path, name=None):
        path = ROOT / path
        if not path.is_file():
            raise FileNotFoundError(path)
        files[name or path.relative_to(ROOT).as_posix()] = path

    def add_contents(folder, *names):
        for name in names:
            add(Path(folder) / name)

    for file in ["SUBMISSION_REPORT.md", "MULTISEED_STEP8_REPORT.md", "SHAPENET_ACCESS.md",
                 "requirements.txt", "requirements-tested.txt"]:
        add(file)
    add(pdf.resolve(), "outputs/moe-sdf-report.pdf")
    add("submission/README.md", "README.md")
    add_contents("submission", "README.md", "verify.py", "portable.py", "original_fields.py", "cohort_sensitivity.py", "render_report.py", "package.py")
    add_contents("submission/evidence", "cohort-sensitivity.json")
    add_contents("submission/sources", "report.tex", "template.tex", "report-build.json")
    budget = Path("runs/expert-budget")
    add_contents(budget, "train.py", "freeze.py", "evaluate.py", "summarize.py", "report_tables.py", "plan.json",
                 "measurements.json", "summary.json", "tradeoffs.png", "README.md",
                 "independent.py", "independent-check.json")
    snapshot = budget / "checkpoints"
    add_contents(snapshot, "selected.json", "training-identity.json", "validation.json")
    selected = json.loads((ROOT/snapshot/"selected.json").read_text(encoding="utf-8"))
    if len(selected) != 63 or len({r["path"] for r in selected}) != 63:
        raise ValueError("Incomplete expert-budget registry")
    for row in selected:
        checkpoint = snapshot/row["path"]
        if hashlib.sha256((ROOT/checkpoint).read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Changed expert-budget checkpoint: {checkpoint}")
        add(checkpoint)
    for folder in ["sdf_project", "tests"]:
        for path in (ROOT / folder).glob("*.py"):
            add(path)
    add_contents("runs/topology-recovery-pilot", "prepare_and_train.py", "diagnose.py")
    add_contents("runs/shapenet-extension", "compare.py", "fetch_models.py", "geometry_obj.py",
                 "audit_results.py", "paired_figure.py", "selection-policy.json", "selection-policy-v1.json")
    add_contents("data/raw/shapenetcore-v2", "manifest.json", "selection-audit.json", "selection-audit-v2.json")
    add_contents("runs/shapenet-comparison", "protocol.json", "selected.json", "summary.json", "audit.json", "paired-errors.png")
    add_contents("runs/subset-step5-audit", "protocol.json", "candidate_order.json")
    add("data/raw/thingi10k-example-network/source.json")
    add_contents("runs/object-extension", "plan.json", "fetch_thingi.py", "study.py", "summarize.py",
                 "check_formula.py", "formula-check.json", "check_mug_signs.py")
    add_contents("data/raw/object-extension", "manifest.json", "thingi/manifest.json", "thingi/selection-audit.json",
                 "shape/manifest.json", "shape/selection-audit-v2.json")
    add_contents("runs/object-replication", "protocol.json", "selected.json", "summary.json", "audit.json",
                 "cohorts.json", "cohort-gains.png", "mug-sign-sensitivity.json")
    add_contents("runs/query-cache-pilot", "probe.py", "mesh_reference.py", "results.json", "mesh-reference.json")
    add_contents("runs/distance-fit-round", "plan.json", "REPORT.md", "train_round.py", "evaluate_round.py",
                 "verify_round.py", "summarize_round.py")
    add_contents("runs/distance-fit-comparison", "protocol.json", "selected.json", "measurements.json",
                 "comparison.json", "audit.json", "magnitude-sensitivity.json", "paired-errors.png")
    add_contents("data/raw/distance-fit-round", "manifest.json", "thingi/manifest.json", "thingi/selection-audit.json",
                 "shape/manifest.json", "shape/selection-audit-v2.json")
    add_contents("data/raw/shapenet-kernel-round", "manifest.json", "selection-audit-v2.json")
    add_contents("runs/shapenet-kernel-round", "plan.json", "REPORT.md", "train_study.py", "evaluate_study.py",
                 "verify_study.py", "summarize_study.py")
    add_contents("runs/shapenet-kernel-comparison", "protocol.json", "selected.json", "measurements.json",
                 "comparison.json", "audit.json", "quality-by-object.png")
    add_contents("runs/kernel-step4-scaling", "benchmark.json")
    add_contents("runs/thin-gate-step9", "run.py", "plan.json", "summary.json")
    add_contents("runs/curvature-step11", "compare.py", "plan.json", "results.json", "summary.json")
    step8 = Path("runs/multiseed-step8")
    add_contents(step8, "selected_frozen.json", "summary.json", "test_macro.csv", "test_runs.csv", "plan.json")
    for path in (ROOT / step8).glob("*.png"):
        add(path)
    records = json.loads((ROOT / step8 / "selected_frozen.json").read_text())
    if len(records) != 45:
        raise ValueError("Incomplete five-family checkpoint registry")
    for rec in records:
        ck = Path(rec["checkpoint"])
        if hashlib.sha256((ROOT/ck).read_bytes()).hexdigest() != rec["sha256"]:
            raise ValueError(f"Checkpoint changed: {ck}")
        add(ck)
        if rec["family"] == "learned":
            add_contents(ck.parent, "config.json", "history.csv", "run_manifest.json")
            add(Path(rec["geometry_out"]) / "selected-r128.ply")
        if rec["family"] == "mlp" and rec["seed"] == 1 and rec["object_id"] in {"40311", "1536353"}:
            add(Path(rec["geometry_out"]) / "selected-r128.ply")
    step10 = Path("runs/anchors-step10")
    add_contents(step10, "train_pairs.py", "evaluate_pairs.py", "reference-source.zip", "figures.py", "plan.json", "pairs.json",
                 "audit.json", "cells.csv", "summary.json", "anchor-pairs.png", "reconstruction-pair.png")
    pairs = json.loads((ROOT / step10 / "pairs.json").read_text())["pairs"]
    for pair in pairs:
        oid = pair["object_id"]
        add_contents(pair["data"], "samples.npz", "metadata.json", "mesh.npz", "ground_truth_normalized.ply")
        add(Path("data/raw/subset-step5") / oid / "source.json")
        add_contents(step10 / oid, "development.npz", f"fps-s{pair['seed']}-prediction.npy")
        add_contents(Path(pair["random"]).parent, "checkpoint.pt", "training_summary.json", "config.json",
                     "history.csv", "development_prediction.npy", "selected-r128.ply")
    write_archive(files, package)
    print(f"{len(files)+1} files, {package.stat().st_size:,} bytes: {package.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PACKAGE)
    parser.add_argument("--pdf", type=Path, default=ROOT / "outputs/moe-sdf-report.pdf")
    args = parser.parse_args()
    main(args.out, args.pdf)
