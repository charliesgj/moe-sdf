"""Independently replay weights, checkpoint selection, point splits and grid interpolation."""
import argparse
import csv
from itertools import combinations, product
from pathlib import Path

import numpy as np
import torch
import trimesh

from train_round import DEFAULT_RUN, PLAN, ROOT, read
from check_mug_signs import winding_number
from fetch_models import save
from sdf_project.journal import sha256
from sdf_project.mesh_data import PreparedMesh, signed_distance
from sdf_project.models import load_model
from sdf_project.train import distance_data_loss


def check_loss():
    e = torch.tensor([-.2,-.05,-.003,-.001,0.,.001,.003,.05,.2], dtype=torch.float64,requires_grad=True)
    target = torch.zeros_like(e)
    candidate = distance_data_loss(e,target,"scaled-huber")
    expected = torch.where(e.abs()<.003,.1*e.square()/.006,.1*(e.abs()-.0015))
    torch.testing.assert_close(candidate,expected.mean())
    gradient = torch.autograd.grad(candidate,e)[0] * len(e)
    torch.testing.assert_close(gradient,.1*(e.detach()/.003).clamp(-1,1))
    assert torch.equal(distance_data_loss(e,target,"mse"),e.square().mean())


def predict(field, points):
    with torch.inference_mode():
        return torch.cat([field(b) for b in torch.from_numpy(points).split(512)]).numpy()


def stencil(points, resolution):
    fractional_index = (points.astype(np.float64)+1)*((resolution-1)/2)
    lower = np.floor(fractional_index).astype(int).clip(0,resolution-2)
    offset = np.array(list(product((0,1),repeat=3)))
    sorted_nodes, inverse = np.unique((lower[:,None,:]+offset).reshape(-1,3),axis=0,return_inverse=True)
    fraction = (fractional_index-lower)[:,None,:]
    weights = np.where(offset,fraction,1-fraction).prod(axis=2)
    return torch.linspace(-1,1,resolution).numpy()[sorted_nodes], inverse.reshape(-1,8), weights


def exhaustive_distances(mesh, points, labels):
    unsigned = np.concatenate([trimesh.proximity.closest_point_naive(mesh,points[i:i+64])[1]
                               for i in range(0,len(points),64)])
    original = np.abs(labels).astype(np.float64)
    flagged = ~np.isclose(unsigned,original,atol=1e-6,rtol=1e-5)
    receipt = {"queries":len(points), "outside_original_tolerance":int(flagged.sum()),
               "max_absolute_change":float(np.abs(unsigned-original).max()),
               "mean_absolute_change":float(np.abs(unsigned-original).mean()), "outside_library_tie_rule":0}
    if flagged.any():
        # The accelerated routine uses face normals to resolve near-ties in squared distance.
        fast = trimesh.proximity.closest_point(mesh,points[flagged])[1]
        squared_delta = fast**2 - unsigned[flagged]**2
        tied = (squared_delta >= -1e-12) & (squared_delta <= trimesh.constants.tol.merge + 1e-12)
        receipt["outside_library_tie_rule"] = int(np.sum(~(tied & np.isclose(fast,original[flagged],rtol=2e-7,atol=1e-9))))
    return np.copysign(unsigned,labels), receipt


def verify(run):
    torch.set_num_threads(1)
    check_loss()
    protocol, frozen, measured = (read(run/f"{key}.json") for key in ("protocol","selected","measurements"))
    fits = protocol["fits"]
    assert protocol["plan_sha256"] == measured["plan_sha256"] == sha256(PLAN)
    assert protocol["train_source_sha256"] == sha256(ROOT/"sdf_project/train.py")
    assert protocol["model_source_sha256"] == sha256(ROOT/"sdf_project/models.py")
    assert len(frozen) == measured["completed"] == measured["planned"] == fits["expected_cells"]
    assert measured["registry_sha256"] == sha256(run/"selected.json")
    keys = ("model_id","method","distance_loss","seed")
    identity = lambda row: tuple(row[k] for k in keys)
    registry = {identity(row):row for row in frozen}
    expected = set(product([o["model_id"] for o in protocol["objects"]],fits["methods"],fits["distance_losses"],fits["seeds"]))
    assert expected == set(registry) == {identity(r) for r in measured["results"]}
    objects, max_grid_diff, ck_count, meshes = {}, 0., 0, 0
    magnitude_receipts, rescored = {}, []
    for i,obj in enumerate(protocol["objects"]):
        folder = run/f"object-{i+1}"
        prepared = PreparedMesh(folder/"data",mode="train")
        mesh = prepared.mesh()
        with np.load(folder/"fresh-queries.npz") as ar:
            data = {k:ar[k] for k in ar.files}
        qa = measured["query_audits"][obj["model_id"]]
        assert qa == read(folder/"query-audit.json") and qa["queries_sha256"] == sha256(folder/"fresh-queries.npz")
        assert (run/"selected.json").stat().st_mtime_ns <= (folder/"fresh-queries.npz").stat().st_mtime_ns
        splits = [set(map(tuple,a)) for a in (prepared.arrays["train_x"],prepared.arrays["validation_x"],data["common"],data["broad"])]
        assert all(a.isdisjoint(b) for a,b in combinations(splits,2))
        count = protocol["counts"]["each_test_profile"]
        assert len(data["common"]) == len(data["broad"]) == count and np.bincount(data["group"]).tolist()==[count//4]*4
        probes = np.random.default_rng(protocol["data_seed_base"] + 100*i + 6).choice(count,64,replace=False)
        exact, magnitude_receipts[obj["model_id"]] = {}, {}
        for profile,truth_key in (("common","sdf"),("broad","broad_sdf")):
            coords,truth = data[profile],data[truth_key]
            exact[profile], magnitude_receipts[obj["model_id"]][profile] = exhaustive_distances(mesh,coords,truth)
            np.testing.assert_allclose(signed_distance(mesh,coords[probes]),truth[probes],atol=1e-6,rtol=1e-5)
            if profile+"_winding_sdf" in data:
                alternative = data[profile+"_winding_sdf"]
                np.testing.assert_array_equal(np.abs(alternative),np.abs(truth))
                inside = np.abs(winding_number(mesh,coords[probes])) > .5
                np.testing.assert_array_equal(inside,alternative[probes]<0)
                assert int(np.sum((alternative<0)!=(truth<0))) == qa["profiles"][profile]["winding_changed"]
        nodes, indices, weights = stencil(data["common"],fits["grid_resolution"])
        assert len(nodes) == qa["reference_vertices"]
        reference = (signed_distance(mesh,nodes)[indices]*weights).sum(axis=1)
        np.testing.assert_allclose(np.abs(reference-data["sdf"]).mean(),qa["mesh_grid_common_mae"],atol=1e-7,rtol=1e-5)
        anchor_indices = {}
        for r in (row for row in measured["results"] if row["model_id"] == obj["model_id"]):
            ck = run/r["checkpoint"]
            assert registry[identity(r)].items() <= r.items() and sha256(ck) == r["sha256"]
            saved = torch.load(ck,map_location="cpu",weights_only=True)
            cfg = saved["config"]
            assert cfg["samples_sha256"] == prepared.samples_sha256 and (cfg["seed"],cfg["distance_loss"]) == (r["seed"],r["distance_loss"])
            assert (cfg["steps"],cfg["batch_size"],cfg["grad_batch_size"],cfg["lr"],cfg["lambda_eik"],
                    cfg["lambda_surface"],cfg["lambda_normal"],cfg["validation_every"]) == (12000,256,64,.001,.05,.1,.01,100)
            reference_model = ("baseline",99,3,20296) if r["method"]=="mlp" else ("attention",32,2,20385)
            assert (cfg["model"],cfg["width"],cfg["depth"],r["parameters"]) == reference_model
            if r["method"]=="learned":
                assert (cfg["anchors"],cfg["experts"],cfg["attention_mode"]) == ("fps",16,"learned")
                assert anchor_indices.setdefault(r["seed"],cfg["anchor_indices"]) == cfg["anchor_indices"]
            with ck.with_name("history.csv").open() as handle:
                history = list(csv.DictReader(handle))
            best = min((float(v["validation_sdf_mse"]),int(v["step"])) for v in history if v["validation_sdf_mse"])
            assert len(history) == int(history[-1]["step"]) == fits["steps"] and best[1] == saved["selected_step"]
            field = load_model(saved).eval()
            direct,broad = (predict(field,data[k]) for k in ("common","broad"))
            grid = (predict(field,nodes)[indices]*weights).sum(axis=1)
            rescored.append({**{k:r[k] for k in (*keys,"dataset")}, "mae":float(np.abs(direct-exact["common"]).mean()),
                "grid_mae":float(np.abs(grid-exact["common"]).mean()), "broad_mae":float(np.abs(broad-exact["broad"]).mean())})
            with np.load(ck.with_name("predictions.npz")) as predictions:
                for k,arr in (("direct",direct),("broad",broad),("grid",grid)):
                    np.testing.assert_allclose(arr,predictions[k],rtol=1e-4,atol=2e-6)
                max_grid_diff = max(max_grid_diff,float(np.max(np.abs(grid-predictions["grid"]))))
            for key,arr,target in (("mae",direct,"sdf"),("broad_mae",broad,"broad_sdf"),("grid_mae",grid,"sdf"),
                      ("winding_mae",direct,"common_winding_sdf"),("winding_grid_mae",grid,"common_winding_sdf"),
                      ("winding_broad_mae",broad,"broad_winding_sdf")):
                if target in data:
                    np.testing.assert_allclose(np.mean(np.abs(arr-data[target])),r[key],rtol=1e-5,atol=2e-7)
            errors = np.abs(direct-data["sdf"])
            np.testing.assert_allclose([errors[data["group"]==g].mean() for g in range(4)],r["group_mae"],rtol=1e-5,atol=2e-7)
            offsets = data["group"]==3
            inside,outside = offsets & (data["sdf"]<0),offsets & (data["sdf"]>0)
            assert np.isclose(.5*((direct[inside]<0).mean()+(direct[outside]>0).mean()),r["offset_sign"],atol=.001)
            for p in ("direct","grid"):
                assert len(r[p+"_ms_repeats"]) == 7 and r[p+"_ms"] == np.median(r[p+"_ms_repeats"]) > 0
            assert r["grid_bytes"] == 4*fits["grid_resolution"]**3
            geom = r["geometry"]
            if geom["reconstruction_status"] == "extracted":
                s = trimesh.load_mesh(ck.with_name("selected.ply"),process=False)
                indicators = s.is_watertight,s.body_count,s.euler_number
                assert indicators == (geom["reconstruction_watertight"],geom["reconstruction_components"],geom["reconstruction_euler_number"])
                assert (indicators == (mesh.is_watertight,mesh.body_count,mesh.euler_number)) == r["topology_match"]
                meshes += 1
            else:
                assert not ck.with_name("selected.ply").exists() and not r["topology_match"]
            ck_count += 1
        objects[obj["model_id"]] = {"mesh_sha256":prepared.metadata["mesh_sha256"],"sample_sha256":prepared.samples_sha256,
            "queries_sha256":qa["queries_sha256"],"probe_count":2*len(probes),"common_grid_vertices_checked":len(nodes)}
        print(f"Replayed {obj['category']}, including exhaustive test distances.",flush=True)
    magnitude_file = run/"magnitude-sensitivity.json"
    save(magnitude_file, {"measurements_sha256":sha256(run/"measurements.json"),
        "comparison":"Minimum over every source triangle, with the original signs. Flags use the original absolute 1e-6 and relative 1e-5 tolerance.",
        "objects":magnitude_receipts, "results":rescored})
    result = {"plan_sha256":sha256(PLAN), "measurements_sha256":sha256(run/"measurements.json"),
          "selected_sha256":sha256(run/"selected.json"), "replayed_weights":ck_count, "reloaded_meshes":meshes,
          "distance_labels_checked":sum(x["probe_count"] for x in objects.values()),
          "exhaustive_test_distances":sum(p["queries"] for o in magnitude_receipts.values() for p in o.values()),
          "magnitude_sensitivity_sha256":sha256(magnitude_file),
          "disjoint_training_validation_and_test_coordinates":True,"max_abs_grid_replay_error":max_grid_diff,
          "independent_interpolation":"Neural distances at unique query-cell corners, weighted explicitly in float64.",
          "objects":objects}
    save(run/"audit.json",result)
    print(f"Independently replayed {ck_count} weights and checked {meshes} meshes.",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=DEFAULT_RUN)
    verify(parser.parse_args().run.resolve())
