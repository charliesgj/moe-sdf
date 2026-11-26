"""Read normalized OBJ members from the approved ShapeNetCore v2 release."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
from zipfile import ZipFile
from zlib import crc32

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def geometry(path, geometry_path=None):
    sys.path.insert(0, str(ROOT))
    from sdf_project.mesh_data import check_signs, normalized_mesh
    evidence = {}
    try:
        if geometry_path is not None:
            from geometry_obj import geometry_obj
            evidence = geometry_obj(path, geometry_path)
        mesh, metadata = normalized_mesh(geometry_path or path)
        signs = check_signs(mesh)
    except ValueError as exc:
        return {"eligible": False, "reason": str(exc), **evidence}
    return {"eligible": True, **evidence, "faces": len(mesh.faces), "vertices": len(mesh.vertices),
            "euler_number": int(mesh.euler_number), "sha256": metadata["source_sha256"], "sign_checks": signs}


def fetch(destination, mesh_python, policy_path=HERE / "selection-policy.json"):
    from huggingface_hub import HfFileSystem
    policy = json.loads(policy_path.read_text())
    order_salt = policy.get("order_salt", "moe-sdf-shapenet-20261124")
    dataset, revision = policy["dataset"], policy["revision"]
    destination.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem(token=True)
    selected = []
    excluded_ids = set(policy.get("excluded_shape_ids", []))
    excluded_hashes = set(policy.get("excluded_shape_hashes", []))
    audit = {"dataset": dataset, "revision": revision,
             "policy_sha256": hashlib.sha256(policy_path.read_bytes()).hexdigest(), "categories": {}}
    for category in policy["categories"]:
        synset = category["synset"]
        zip_name = f"{synset}.zip"
        remote = f"datasets/{dataset}@{revision}/{zip_name}"
        with fs.open(remote, "rb", block_size=512*1024, cache_type="readahead") as handle, ZipFile(handle) as archive:
            members = {p.parents[1].name: str(p) for p in map(PurePosixPath, archive.namelist())
                       if p.name == "model_normalized.obj" and p.parent.name == "models"}
            def ordering(model_id):
                return hashlib.sha256(f"{order_salt}/{synset}/{model_id}".encode()).hexdigest(), model_id
            checked = []
            audit["categories"][synset] = {"name": category["name"], "models_in_archive": len(members),
                                            "checked": checked}
            for model_id in sorted(members, key=ordering):
                if model_id in excluded_ids:
                    checked.append({"model_id": model_id, "eligible": False, "reason": "Previously fitted model ID"})
                    continue
                member = members[model_id]
                folder = destination / synset / model_id
                folder.mkdir(parents=True, exist_ok=True)
                obj = folder / "model_normalized.obj"
                info = archive.getinfo(member)
                if not obj.exists() or obj.stat().st_size != info.file_size or crc32(obj.read_bytes()) != info.CRC:
                    obj.write_bytes(archive.read(member))
                derived = folder / "geometry.obj"
                proc = subprocess.run([str(mesh_python), str(Path(__file__).resolve()), "--inspect", str(obj),
                                       "--geometry-out", str(derived)],
                                      cwd=ROOT, text=True, capture_output=True, check=True)
                result = json.loads(proc.stdout)
                raw_hash = hashlib.sha256(obj.read_bytes()).hexdigest()
                if raw_hash in excluded_hashes or result.get("sha256") in excluded_hashes:
                    result.update(eligible=False, reason="Previously fitted source or geometry")
                checked.append({"model_id": model_id, "raw_sha256": raw_hash, **result})
                save(destination / "selection-audit-v2.json", audit)
                if result["eligible"]:
                    selected.append({"dataset": dataset, "revision": revision, "category": category["name"],
                                     "synset": synset, "model_id": model_id, "archive": zip_name, "member": member,
                                     "raw_sha256": raw_hash, "raw_path": obj.relative_to(destination).as_posix(),
                                     "sha256": result["sha256"], "path": derived.relative_to(destination).as_posix()})
                    print(f"Selected {category['name']} {model_id}, {result['faces']} faces "
                          f"(candidate {len(checked)}/{len(members)})", flush=True)
                    if "excluded_shape_hashes" in policy:
                        excluded_hashes.update((raw_hash, result["sha256"]))
                    break
            else:
                raise ValueError(f"No eligible OBJ in {zip_name}. Checked {len(checked)} candidates")
    save(destination / "manifest.json", selected)
    print(destination / "manifest.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mesh-python", type=Path)
    parser.add_argument("--policy", type=Path, default=HERE / "selection-policy.json")
    parser.add_argument("--inspect", type=Path)
    parser.add_argument("--geometry-out", type=Path)
    args = parser.parse_args()
    if args.inspect:
        print(json.dumps(geometry(args.inspect, args.geometry_out)))
    elif args.out and args.mesh_python:
        # Keep the virtual environment's interpreter path: resolving its symlink would bypass its packages.
        fetch(args.out.resolve(), args.mesh_python.absolute(), args.policy)
    else:
        parser.error("Supply --out and --mesh-python")
