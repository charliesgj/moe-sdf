"""Select the next distinct Thingi10K object in each frozen face-count stratum."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runs/shapenet-extension"))
from fetch_models import geometry, save
from sdf_project.fetch_example import REPO, download
from sdf_project.journal import sha256


def fetch(dest, policy_path=HERE / "plan.json"):
    plan = json.loads(policy_path.read_text())["thingi"]
    order_path = ROOT / "runs/subset-step5-audit/candidate_order.json"
    assert sha256(order_path) == plan["candidate_order_sha256"]
    order = json.loads(order_path.read_text())
    assert order["revision_commit"] == plan["revision"]
    prior = list((ROOT / "data/raw/subset-step5").glob("*/source.json"))
    prior.append(ROOT / "data/raw/thingi10k-example-network/source.json")
    used_hashes = {json.loads(p.read_text())["mesh_sha256"] for p in prior}
    used_hashes.update(plan.get("excluded_raw_sha256", []))
    used_things = set(plan["excluded_thing_ids"])
    dest.mkdir(parents=True, exist_ok=True)
    audit, selected = [], []
    for stratum in order["strata"]:
        checked = []
        audit.append({"face_range": stratum["faces"], "checked": checked})
        for rank, candidate in enumerate(stratum["candidate_order"], 1):
            file_id, thing = str(candidate["file_id"]), candidate["thing_id"]
            attempt = {"model_id": file_id, "thing_id": thing, "rank": rank, "eligible": False}
            checked.append(attempt)
            if thing in used_things:
                attempt["reason"] = "Previously studied or already selected Thing"
                continue
            name = f"{file_id}.{candidate['extension']}"
            url = f"{REPO}/resolve/{plan['revision']}/raw_meshes/{name}"
            path = dest / name
            partial = path.with_suffix(".partial")
            download(url, partial)
            partial.replace(path)
            digest = sha256(path)
            attempt["raw_sha256"] = digest
            if digest in used_hashes:
                attempt["reason"] = "Previously studied or already selected mesh content"
                continue
            result = geometry(path)
            attempt.update(result)
            save(dest / "selection-audit.json", audit)
            if not result["eligible"]:
                continue
            assert result["faces"] == candidate["faces"]
            selected.append({"dataset": plan["dataset"], "revision": plan["revision"], "model_id": file_id,
                "category": f"Thingi10K #{file_id}", "thing_id": thing, "name": candidate["name"].strip(),
                "author": candidate["author"], "license": candidate["license"], "file_url": url,
                "face_range": stratum["faces"], "raw_sha256": digest, "sha256": digest,
                "raw_path": name, "path": name})
            used_hashes.add(digest)
            used_things.add(thing)
            print(f"Selected {file_id}, {result['faces']} faces, Euler {result['euler_number']}, rank {rank}", flush=True)
            break
        else:
            save(dest / "selection-audit.json", audit)
            raise ValueError(f"No eligible object in {stratum['faces']}")
    save(dest / "manifest.json", selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--policy", type=Path, default=HERE / "plan.json")
    args = parser.parse_args()
    fetch(args.out, args.policy)
