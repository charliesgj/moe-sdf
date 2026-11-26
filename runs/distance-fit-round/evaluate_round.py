"""Evaluate the frozen four arms on fresh, paired queries and their 128³ deployment grids."""
import argparse
from pathlib import Path
import runpy
import statistics
import sys
from time import perf_counter

import numpy as np
import torch
import trimesh

from train_round import DEFAULT_RUN, PLAN, ROOT, freeze, read
from compare import fine_queries
from fetch_models import save
from check_mug_signs import winding_number
from sdf_project.journal import sha256
from sdf_project.mesh_data import PreparedMesh, sample_queries, signed_distance
from sdf_project.mesh_evaluation import surface_from_grid
from sdf_project.models import load_model
sys.path.insert(0, str(ROOT / "runs/query-cache-pilot"))
from probe import RESOLUTION, build_grid, lookup, time_queries
from mesh_reference import interpolate_mesh

scores = runpy.run_path(str(ROOT / "runs/topology-recovery-pilot/diagnose.py"))["scores"]


def prepare_test(folder, mesh, base, count, frozen_hash):
    archive, receipt = folder / "fresh-queries.npz", folder / "query-audit.json"
    if receipt.exists():
        audit = read(receipt)
        assert audit["registry_sha256"] == frozen_hash and audit["queries_sha256"] == sha256(archive)
        return audit
    common, y, group = fine_queries(mesh, count, base + 3)
    broad = sample_queries(mesh, count, np.random.default_rng(base + 4), "near", .05)
    near_y = signed_distance(mesh, broad)
    assert np.abs(common).max() <= 1
    probe = np.random.default_rng(base + 6).choice(count, 64, replace=False)
    np.random.seed(base + 7)
    reference, n_nodes = interpolate_mesh(mesh, common, RESOLUTION)
    audit = {"registry_sha256":frozen_hash, "common_seed":base+3, "broad_seed":base+4, "profiles":{},
             "mesh_grid_common_mae":float(np.mean(np.abs(reference-y))),"reference_vertices":n_nodes}
    arrays = dict(common=common, sdf=y, group=group, broad=broad, broad_sdf=near_y)
    for name, pts, labels in (("common",common,y),("broad",broad,near_y)):
        _, unsigned, _ = trimesh.proximity.closest_point_naive(mesh, pts[probe])
        near_misses = ~np.isclose(unsigned, np.abs(labels[probe]), atol=1e-6, rtol=1e-5)
        disagree = int(np.count_nonzero(mesh.contains(pts[probe]) != (labels[probe] < 0)))
        audit["profiles"][name] = {"unsigned_probes":len(probe),"ray_sign_disagreements":disagree,
                                  "unsigned_probe_disagreements":int(near_misses.sum()),
                                  "max_probe_magnitude_delta":float(np.max(np.abs(unsigned-np.abs(labels[probe]))))}
    if any(p["ray_sign_disagreements"] for p in audit["profiles"].values()):
        for name, pts, labels in (("common",common,y),("broad",broad,near_y)):
            w = winding_number(mesh, pts)
            assert np.max(np.abs(w-np.rint(w))) < 1e-5
            inside = np.abs(w) > .5
            arrays[name + "_winding_sdf"] = np.where(inside, -np.abs(labels), np.abs(labels))
            audit["profiles"][name].update(winding_changed=int(np.sum(inside != (labels<0))),
                winding_vs_ray=int(np.sum(inside != mesh.contains(pts))))
    np.savez_compressed(archive, **arrays)
    audit["queries_sha256"] = sha256(archive)
    save(receipt, audit)
    return audit


def predictions(field, points):
    return torch.cat([field(batch) for batch in points.split(1024)]).numpy()


def measure(row, run, obj, mesh, data, common, broad):
    ck = run / row["checkpoint"]
    model = load_model(torch.load(ck, map_location="cpu", weights_only=True)).eval()
    direct = predictions(model, common)
    broad_pred = predictions(model, broad)
    start = perf_counter()
    grid = build_grid(model)
    build_seconds = perf_counter()-start
    def cached(x):
        return lookup(grid, x)
    grid_pred = predictions(cached, common)
    surface, geom = surface_from_grid(grid[0, 0].permute(2, 1, 0).numpy())
    if surface is not None:
        surface.export(ck.with_name("selected.ply"))
    matched = bool(surface is not None and (surface.is_watertight,surface.body_count,surface.euler_number)
                   == (mesh.is_watertight,mesh.body_count,mesh.euler_number))
    np.savez_compressed(ck.with_name("predictions.npz"), direct=direct, broad=broad_pred, grid=grid_pred)
    error = np.abs(direct - data["sdf"])
    offsets = data["group"] == 3
    outcome = {**row, "dataset":obj["dataset"].split("/")[0], "parameters":sum(p.numel() for p in model.parameters()),
        "mae":float(error.mean()), "group_mae":[float(error[data["group"]==i].mean()) for i in range(4)],
        "offset_sign":scores(direct[offsets],data["sdf"][offsets])["balanced_sign_accuracy"],
        "sign_accuracy":float(((direct<0)==(data["sdf"]<0)).mean()), "broad_mae":float(np.abs(broad_pred-data["broad_sdf"]).mean()),
        "grid_mae":float(np.abs(grid_pred-data["sdf"]).mean()), "build_seconds":build_seconds,
        "grid_bytes":grid.numel()*grid.element_size(), "geometry":geom, "topology_match":matched}
    if "common_winding_sdf" in data:
        outcome["winding_mae"] = float(np.abs(direct-data["common_winding_sdf"]).mean())
        outcome["winding_grid_mae"] = float(np.abs(grid_pred-data["common_winding_sdf"]).mean())
        outcome["winding_broad_mae"] = float(np.abs(broad_pred-data["broad_winding_sdf"]).mean())
    return outcome, model, cached


@torch.inference_mode()
def evaluate(run):
    torch.set_num_threads(1)
    protocol, registry = read(run/"protocol.json"), read(run/"selected.json")
    fits = protocol["fits"]
    assert protocol["plan_sha256"] == sha256(PLAN) and fits["grid_resolution"] == RESOLUTION
    assert len(registry) == fits["expected_cells"] and all(sha256(run/r["checkpoint"])==r["sha256"] for r in registry)
    frozen_hash = sha256(run/"selected.json")
    matrix = {(o["model_id"],m,l,s) for o in protocol["objects"] for m in fits["methods"]
              for l in fits["distance_losses"] for s in fits["seeds"]}
    assert matrix == {(r["model_id"],r["method"],r["distance_loss"],r["seed"]) for r in registry}
    results, audits = [], {}
    for i, obj in enumerate(protocol["objects"]):
        folder = run / f"object-{i+1}"
        mesh = PreparedMesh(folder/"data", mode="train").mesh()
        base = protocol["data_seed_base"] + 100*i
        audit = prepare_test(folder, mesh, base, protocol["counts"]["each_test_profile"], frozen_hash)
        audits[obj["model_id"]] = audit
        with np.load(folder/"fresh-queries.npz") as archive:
            data = {k:archive[k] for k in archive.files}
        common, broad = torch.from_numpy(data["common"]), torch.from_numpy(data["broad"])
        order = np.random.default_rng(base+5).permutation(len(common))
        batches = common[order].split(1024)
        for seed in fits["seeds"]:
            output = folder / f"evaluation-s{seed}.json"
            if output.exists():
                previous = read(output)
                assert previous["queries_sha256"] == audit["queries_sha256"] and previous["registry_sha256"] == frozen_hash
                results.extend(previous["results"])
                continue
            cells, forward = [], {}
            for row in (r for r in registry if r["model_id"]==obj["model_id"] and r["seed"]==seed):
                rec, model, cached = measure(row,run,obj,mesh,data,common,broad)
                key = (row["method"],row["distance_loss"])
                forward[key,"direct"],forward[key,"grid"] = model,cached
                cells.append(rec)
            times = time_queries(forward, batches)
            for cell in cells:
                key = (cell["method"],cell["distance_loss"])
                for path in ("direct","grid"):
                    cell[path+"_ms_repeats"] = times[key,path]
                    cell[path+"_ms"] = statistics.median(times[key,path])
            save(output, {"registry_sha256":frozen_hash,"queries_sha256":audit["queries_sha256"],"results":cells})
            results.extend(cells)
            print(f"Measured {obj['category']} seed {seed}, four arms", flush=True)
    assert len(results) == fits["expected_cells"]
    freeze(run/"measurements.json", {"plan_sha256":protocol["plan_sha256"],"registry_sha256":frozen_hash,
           "planned":fits["expected_cells"],"completed":len(results),"query_audits":audits,"results":results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    evaluate(parser.parse_args().run.resolve())
