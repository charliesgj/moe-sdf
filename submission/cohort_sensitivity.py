"""Leave one object out of the historical matched, scaled-Huber comparisons."""

import argparse
from collections import Counter
import hashlib
import json
from itertools import product
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def summarize(objects, rows):
    methods, seeds = ("mlp", "learned"), (0, 1, 2)
    if Counter((r["model_id"], r["method"], r["seed"]) for r in rows) != Counter(
        product(objects, methods, seeds)
    ):
        raise ValueError("Expected a single matched MLP and MoE for every object and seed")
    outputs = {}
    for dataset in sorted({r["dataset"] for r in objects.values()}):
        ids = [oid for oid, obj in objects.items() if obj["dataset"] == dataset]
        results = {}
        for metric in ("mae", "broad_mae"):
            arms = {
                oid: {
                    m: mean(r[metric] for r in rows if r["model_id"] == oid and r["method"] == m)
                    for m in methods
                }
                for oid in ids
            }

            def change(keep):
                return 100 * (
                    mean(arms[i]["learned"] for i in keep) / mean(arms[i]["mlp"] for i in keep) - 1
                )

            omitted = {i: change([j for j in ids if j != i]) for i in ids}
            results[metric] = dict(
                change_pct=change(ids),
                drop_one_change_pct=omitted,
                drop_one_range_pct=[min(omitted.values()), max(omitted.values())],
                lower_error_objects=sum(arms[i]["learned"] < arms[i]["mlp"] for i in ids),
                means_by_object=arms,
            )
        outputs[dataset] = dict(
            objects={oid: objects[oid]["category"] for oid in ids}, profiles=results
        )
    return dict(source="Historical per-fit measurement tables", fit_rows=len(rows), datasets=outputs)


def from_records():
    objects, rows, digests = {}, [], {}
    for folder in ("distance-fit-comparison", "shapenet-kernel-comparison"):
        source = ROOT / "runs" / folder
        plan = json.loads((source / "protocol.json").read_text(encoding="utf-8"))
        path = source / "measurements.json"
        digests[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        for obj in plan["objects"]:
            if obj["model_id"] in objects:
                raise ValueError("An object occurs in multiple cohorts")
            objects[obj["model_id"]] = obj
        for r in json.loads(path.read_text(encoding="utf-8"))["results"]:
            loss = r.get("distance_loss", plan["fits"].get("distance_loss"))
            if r["method"] in ("mlp", "learned") and loss == "scaled-huber":
                rows.append(r)
    result = summarize(objects, rows)
    result["input_sha256"] = digests
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(from_records(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
