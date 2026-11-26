"""Fetch one metadata-selected Thingi10K mesh, without downloading the archive.

This command needs network access. It pins the remote revision to a commit and
records the original model's license/author. Selection is independent of training.
"""
import argparse
import csv
import io
import json
import shlex
import sys
from pathlib import Path
from urllib.request import Request, urlopen
from .journal import record, sha256

REPO = "https://huggingface.co/datasets/Thingi10K/Thingi10K"


def download(url, destination, max_bytes=20_000_000):
    request = Request(url, headers={"User-Agent": "course-sdf-project/1.0"})
    received = 0
    with urlopen(request, timeout=60) as response, Path(destination).open("wb") as handle:
        while block := response.read(65536):
            received += len(block)
            if received > max_bytes:
                raise ValueError("Unexpectedly large download; stopped")
            handle.write(block)
    return received


def eligible(row):
    """Strict metadata screening; actual geometry is checked by prepare_mesh."""
    try:
        if not 200 <= int(row["num_faces"]) <= 3000:
            return False
        zero_fields = ["num_boundary_edges", "num_self_intersections",
            "num_coplanar_intersecting_faces", "num_geometrical_degenerated_faces",
            "num_combinatorial_degenerated_faces", "num_duplicated_faces"]
        one_fields = ["num_connected_components", "vertex_manifold", "edge_manifold", "oriented", "solid"]
        return all(int(row[key]) == 0 for key in zero_fields) and all(int(row[key]) == 1 for key in one_fields)
    except (ValueError, KeyError, TypeError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/raw/thingi10k-example"))
    parser.add_argument("--revision", default="v1.5.0")
    parser.add_argument("--candidate-index", type=int, default=0)
    args = parser.parse_args()
    if args.candidate_index < 0 or args.out.exists():
        parser.error("Use a nonnegative candidate index and a fresh output directory")
    args.out.mkdir(parents=True)
    record("Example mesh retrieval started", "Retrieve official metadata and one mesh only; "
           "no training results enter selection.", vars(args), args.out)
    try:
        api = f"https://huggingface.co/api/datasets/Thingi10K/Thingi10K/revision/{args.revision}"
        download(api, args.out / "revision.json")
        revision = json.loads((args.out / "revision.json").read_text())["sha"]
        rows = {}
        for name in ["geometry_data", "input_summary", "contextual_data"]:
            path = args.out / f"{name}.csv"
            download(f"{REPO}/resolve/{revision}/metadata/{name}.csv", path)
            rows[name] = list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8-sig"))))
        summaries = {int(row["ID"]): row for row in rows["input_summary"]}
        context = {int(row["Thing ID"]): row for row in rows["contextual_data"]}
        candidates = []
        for row in rows["geometry_data"]:
            if not eligible(row):
                continue
            file_id = int(row["file_id"])
            summary = summaries.get(file_id, {})
            extension = summary.get("Link", "").split("?")[0].split(".")[-1].lower()
            if extension not in {"stl", "obj", "off", "ply"}:
                continue
            candidates.append((int(row["num_faces"]), file_id, extension, row, summary))
        candidates.sort(key=lambda item: (item[0], item[1]))
        if args.candidate_index >= len(candidates):
            raise ValueError("No candidate exists at the requested index under the declared filters")
        _, file_id, extension, geometry, summary = candidates[args.candidate_index]
        thing_id = int(summary["Thing ID"])
        original = context.get(thing_id, {})
        url = f"{REPO}/resolve/{revision}/raw_meshes/{file_id}.{extension}"
        mesh_path = args.out / f"{file_id}.{extension}"
        download(url, mesh_path)
        source = {"dataset": "Thingi10K", "dataset_id": file_id, "thing_id": thing_id,
            "name": original.get("Name", "unknown"), "author": original.get("Author", "unknown"),
            "license": original.get("License", "unknown"), "input_summary_link": summary.get("Link"),
            "dataset_url": REPO, "revision_requested": args.revision, "revision_commit": revision,
            "mesh_url": url, "mesh_sha256": sha256(mesh_path), "geometry_metadata": geometry,
            "candidate_index": args.candidate_index, "eligible_candidates": len(candidates),
            "selection_rule": "200-3000 faces; single component; closed; oriented; solid; vertex/edge manifold; no reported intersections/degeneracies/duplicates; then ascending face count and file ID",
            "metadata_sha256": {name: sha256(args.out / f"{name}.csv") for name in rows}}
        (args.out / "source.json").write_text(json.dumps(source, indent=2) + "\n")
        record("Example mesh retrieved", f"Thingi10K file {file_id}; {geometry['num_faces']} faces; "
               f"author={source['author']}; license={source['license']}. "
               "Actual geometry and sign checks are still required before training.", source, args.out)
        print(f"Mesh: {mesh_path}\nProvenance: {args.out / 'source.json'}", flush=True)
        command = [sys.executable, "-m", "sdf_project.prepare_mesh", "--input", str(mesh_path),
                   "--source-json", str(args.out / "source.json"), "--out", "data/prepared/thingi10k-example"]
        print("Next command:\n" + shlex.join(command), flush=True)
    except Exception as exc:
        record("Example mesh retrieval failed", f"{type(exc).__name__}: {exc}", {"error": repr(exc)}, args.out)
        raise


if __name__ == "__main__":
    main()
