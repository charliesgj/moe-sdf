"""Evaluate the three deployed fields and time the finite-kernel snapshot separately."""
import argparse
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import numpy as np
import torch

from train_study import PLAN, RUN, read, freeze
from evaluate_round import predictions, prepare_test, time_queries
from fetch_models import save
from sdf_project.journal import sha256
from sdf_project.mesh_data import PreparedMesh
from sdf_project.mesh_evaluation import extract_surface
from sdf_project.models import load_model


def deployment(model, method):
    if method == "kernel":
        model.freeze()
        samples = []
        for _ in range(7):
            start = perf_counter()
            field = model.freeze()
            samples.append(1000 * (perf_counter() - start))
    else:
        field, samples = model, []
    size = sum(v.numel() * v.element_size() for v in field.state_dict().values())
    return field, {"build_ms": median(samples) if samples else 0.0, "build_ms_repeats": samples,
                   "deployed_tensor_bytes": size}


def measure_group(run, records, data, mesh, batches, resolution):
    fields, results = {}, []
    common, broad = (torch.from_numpy(data[p]) for p in ("common", "broad"))
    for row in records:
        checkpoint = run / row["checkpoint"]
        model = load_model(torch.load(checkpoint, map_location="cpu", weights_only=True)).eval()
        method = row["method"]
        field, build = deployment(model, method)
        fields[method] = field
        if method == "kernel":
            fields["explicit_kernel_reference"] = model.forward_dense
        direct, wider = predictions(field, common), predictions(field, broad)
        np.savez_compressed(checkpoint.with_name("predictions.npz"), common=direct, broad=wider)
        surface, geometry = extract_surface(field, resolution)
        matched = False
        if surface is not None:
            surface.export(checkpoint.with_name("selected.ply"))
            matched = ((surface.is_watertight, surface.body_count, surface.euler_number) ==
                       (mesh.is_watertight, mesh.body_count, mesh.euler_number))
        offsets = data["group"] == 3
        inside, outside = offsets & (data["sdf"] < 0), offsets & (data["sdf"] > 0)
        outcome = {**row, **build, "parameters": sum(v.numel() for v in model.parameters()),
                   "mae": float(np.abs(direct - data["sdf"]).mean()),
                   "broad_mae": float(np.abs(wider - data["broad_sdf"]).mean()),
                   "offset_sign": float(((direct[inside] < 0).mean() + (direct[outside] > 0).mean()) / 2),
                   "topology_match": bool(matched), "geometry": geometry}
        for key, pred in (("common", direct), ("broad", wider)):
            signed = key + "_winding_sdf"
            if signed in data:
                outcome[key + "_winding_mae"] = float(np.abs(pred - data[signed]).mean())
        results.append(outcome)
    timings = time_queries(fields, batches)
    for row in results:
        samples = timings[row["method"]]
        row.update(query_ms=median(samples), query_ms_repeats=samples)
        if row["method"] == "kernel":
            dense = timings["explicit_kernel_reference"]
            row.update(dense_ms=median(dense), dense_ms_repeats=dense)
    return results


@torch.inference_mode()
def evaluate(run):
    torch.set_num_threads(1)
    plan, protocol, registry = read(PLAN), read(run / "protocol.json"), read(run / "selected.json")
    fits = plan["fits"]
    assert protocol["plan_sha256"] == sha256(PLAN)
    expected = {(o["model_id"], m, s) for o in protocol["objects"] for m in fits["methods"] for s in fits["seeds"]}
    assert expected == {(r["model_id"], r["method"], r["seed"]) for r in registry}
    assert len(registry) == fits["expected_cells"] and all(sha256(run / r["checkpoint"]) == r["sha256"] for r in registry)
    frozen = sha256(run / "selected.json")
    results, audits = [], {}
    for index, obj in enumerate(protocol["objects"]):
        directory = run / f"object-{index + 1}"
        mesh = PreparedMesh(directory / "data", mode="train").mesh()
        base = plan["data_seed_base"] + 100 * index
        audit = prepare_test(directory, mesh, base, plan["counts"]["eval"], frozen)
        audits[obj["model_id"]] = audit
        with np.load(directory / "fresh-queries.npz") as archive:
            data = dict(archive)
        order = np.random.default_rng(base + 5).permutation(len(data["common"]))
        batches = torch.from_numpy(data["common"][order]).split(1024)
        for seed in fits["seeds"]:
            group = [r for r in registry if r["model_id"] == obj["model_id"] and r["seed"] == seed]
            path = directory / f"evaluation-s{seed}.json"
            identity = {"queries_sha256": audit["queries_sha256"], "registry_sha256": frozen}
            if not path.exists():
                rows = measure_group(run, group, data, mesh, batches, fits["grid_resolution"])
                save(path, {**identity, "results": rows})
            measured = read(path)
            assert identity.items() <= measured.items()
            results.extend(measured["results"])
            print(f"Measured {obj['category']} seed {seed} across three fields", flush=True)
    assert len(results) == fits["expected_cells"]
    freeze(run / "measurements.json", {"plan_sha256": sha256(PLAN), "registry_sha256": frozen, "query_audits": audits,
           "completed": len(results), "torch": torch.__version__, "platform": platform.platform(),
           "cpu_threads": torch.get_num_threads(), "results": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    evaluate(parser.parse_args().run.resolve())
