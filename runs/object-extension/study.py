"""Fit and independently replay the preregistered six-object replication."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "runs/shapenet-extension"))
sys.path.insert(0, str(ROOT))
from audit_results import audit_inputs, read, replay_measurements
from compare import compare
from fetch_models import geometry, save
from sdf_project.journal import record, sha256


def check_inputs(inputs, plan, policy_path=HERE / "plan.json"):
    receipts = audit_inputs(inputs / "shape/manifest.json", policy_path)
    entries = []
    historical = read(ROOT / "data/raw/shapenetcore-v2/manifest.json")
    old_ids = {row["model_id"] for row in historical}
    old_hashes = {row["raw_sha256"] for row in historical}
    old_ids.update(plan.get("excluded_shape_ids", []))
    old_hashes.update(plan.get("excluded_shape_hashes", []))
    old_hashes.update(plan["thingi"].get("excluded_raw_sha256", []))
    old_things = set(plan["thingi"]["excluded_thing_ids"])
    source_files = [ROOT / "data/raw/thingi10k-example-network/source.json",
                    *(ROOT / "data/raw/subset-step5").glob("*/source.json")]
    old_hashes.update(read(p)["mesh_sha256"] for p in source_files)
    order_path = ROOT / "runs/subset-step5-audit/candidate_order.json"
    assert sha256(order_path) == plan["thingi"]["candidate_order_sha256"]
    order = read(order_path)["strata"]
    screened = read(inputs / "thingi/selection-audit.json")
    for stratum, attempt in zip(order, screened, strict=True):
        checked = attempt["checked"]
        ids = [str(c["file_id"]) for c in stratum["candidate_order"][:len(checked)]]
        assert ids == [r["model_id"] for r in checked]
        assert [r["eligible"] for r in checked] == [False] * (len(checked)-1) + [True]
    assert [s["checked"][-1]["model_id"] for s in screened] == [r["model_id"] for r in read(inputs/"thingi/manifest.json")]
    for folder in ("thingi", "shape"):
        batch = read(inputs / folder / "manifest.json")
        assert len(batch) == 3
        for obj in batch:
            entry = dict(obj)
            for key in ("raw_path", "path"):
                entry[key] = f"{folder}/{obj[key]}"
            assert entry["model_id"] not in old_ids and not {entry["raw_sha256"], entry["sha256"]} & old_hashes
            old_ids.add(entry["model_id"])
            old_hashes.update((entry["raw_sha256"], entry["sha256"]))
            if folder == "thingi":
                assert entry["thing_id"] not in old_things and entry["revision"] == plan["thingi"]["revision"]
                old_things.add(entry["thing_id"])
                g = geometry(inputs / entry["path"])
                assert g["eligible"] and g["sha256"] == entry["sha256"] == entry["raw_sha256"]
                receipts[entry["category"]] = {"model_id": entry["model_id"], "geometry_sha256": g["sha256"],
                    "raw_sha256": entry["raw_sha256"], "distinct_source_triangles": g["faces"]}
            entries.append(entry)
    assert [o["synset"] for o in entries[3:]] == [c["synset"] for c in plan["categories"]]
    assert [o["face_range"] for o in entries[:3]] == [[200,499],[500,1499],[1500,3000]]
    return entries, receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "audit"])
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    inputs, out = args.inputs.resolve(), args.out.resolve()
    manifest = inputs / "manifest.json"
    plan = read(HERE / "plan.json")
    entries, receipts = check_inputs(inputs, plan)
    fits = plan["fits"]
    if args.action == "train":
        if manifest.exists() and read(manifest) != entries:
            raise ValueError("Existing input manifest differs from these sources")
        save(manifest, entries)
        record("Six replication objects selected before fitting",
               "Three new Thingi10K Things and three new ShapeNet categories passed the original geometry and sign checks. "
               "Source hashes and all six selections were frozen before any fit. The two methods use identical data per object, "
               "three optimizer seeds, 12,000 steps and validation-only selection.",
               {"plan_sha256":sha256(HERE/"plan.json"),"input_manifest_sha256":sha256(manifest),
                "input_receipts":receipts,"workers":args.workers},HERE)
        result = compare(manifest, out, dataset="Thingi10K and ShapeNetCore v2 replication",
                         seeds=fits["seeds"], steps=fits["steps"], resolution=fits["grid_resolution"],
                         data_seed_base=plan["data_seed_base"], workers=args.workers)
        print(f"Completed {result['completed']}/{result['planned']} fits", flush=True)
        if result["completed"] != result["planned"]:
            raise SystemExit(1)
    else:
        assert read(manifest) == entries and read(out/"protocol.json")["data_seed_base"] == plan["data_seed_base"]
        result = replay_measurements(manifest, out, receipts, fits)
        for i, obj in enumerate(entries):
            folder = out / f"object-{i+1}"
            seeds = read(folder / "data/metadata.json")["seeds"]
            base = plan["data_seed_base"] + 100*i
            assert seeds == {"train": base, "validation": base+1, "train_surface": base+2}
        registry_time = (out / "selected.json").stat().st_mtime_ns
        assert all(registry_time <= p.stat().st_mtime_ns for p in out.glob("object-*/fresh-queries.npz"))
        result["all_checkpoints_frozen_before_test_queries"] = True
        result["plan_sha256"] = sha256(HERE/"plan.json")
        result["input_manifest_sha256"] = sha256(manifest)
        save(out / "audit.json", result)
        print(f"Replayed {result['replayed_checkpoints']} fits and {result['recomputed_triangle_labels']} signed labels.")


if __name__ == "__main__":
    main()
