"""Validation-only field diagnostics and unmodified mesh extractions."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from sdf_project.journal import record, sha256
from sdf_project.mesh_evaluation import extract_surface
from sdf_project.models import load_model, spatial_gradient

GROUPS = ["uniform", "gaussian_0.003", "gaussian_0.01", "paired_normal_0.003"]


def scores(prediction, target):
    error = prediction-target
    inside, outside = target < 0, target > 0
    inside_recall = float((prediction[inside] < 0).mean()) if inside.any() else None
    outside_recall = float((prediction[outside] > 0).mean()) if outside.any() else None
    return {"count": len(target), "mse": float(np.mean(error.astype(np.float64)**2)),
            "mae": float(np.abs(error).mean()), "inside_recall": inside_recall,
            "outside_recall": outside_recall,
            "balanced_sign_accuracy": .5*(inside_recall+outside_recall)
               if inside_recall is not None and outside_recall is not None else None}


def main():
    torch.set_num_threads(1)
    if (OUT / "summary.json").exists():
        raise ValueError("Preserve existing diagnostic results")
    plan = json.loads((OUT / "plan.json").read_text())
    with np.load(OUT / "validation_diagnostics.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    record("Pilot validation diagnostics started", "All three trials, selected and last checkpoints, "
           "64/128 grids; no mesh cleanup and no historical test data. Sign diagnostics use actual "
           "triangle labels and strict zero threshold, without distance filtering.", {}, OUT)
    rows = []
    for trial in plan["trials"]:
        directory = OUT / trial["name"]
        with (directory / "history.csv").open() as handle:
            history = list(csv.DictReader(handle))
        assert len(history) == trial["steps"]
        validation = [(int(row["step"]), float(row["validation_sdf_mse"]))
                      for row in history if row["validation_sdf_mse"]]
        selected_step, minimum = min(validation, key=lambda row: row[1])
        for kind, name in [("selected", "checkpoint.pt"), ("last", "last.pt")]:
            checkpoint = torch.load(directory / name, map_location="cpu", weights_only=True)
            assert checkpoint["selected_step"] == (selected_step if kind == "selected" else trial["steps"])
            model = load_model(checkpoint).eval()
            def predict(x):
                with torch.inference_mode():
                    return torch.cat([model(chunk) for chunk in torch.from_numpy(x).split(1024)]).numpy()
            predicted = predict(arrays["x"])
            overall = scores(predicted, arrays["sdf"])
            if kind == "selected":
                assert np.isclose(overall["mse"], minimum, rtol=1e-5)
            surface_prediction = predict(arrays["p"])
            gradients = []
            for part in torch.from_numpy(arrays["p"]).split(1024):
                x = part.clone().requires_grad_(True)
                gradients.append(spatial_gradient(model(x), x).detach().numpy())
            grad = np.concatenate(gradients)
            surface = {"mean_abs_sdf": float(np.abs(surface_prediction).mean()),
                       "p95_abs_sdf": float(np.quantile(np.abs(surface_prediction), .95)),
                       "mean_squared_gradient_normal_error": float(np.mean(np.sum((grad-arrays["n"])**2, axis=1)))}
            row = {"trial": trial["name"], "checkpoint_kind": kind,
                   "checkpoint_sha256": sha256(directory / name),
                   "selected_step": checkpoint["selected_step"], "validation": overall,
                   "groups": {group: scores(predicted[arrays["group"] == i], arrays["sdf"][arrays["group"] == i])
                              for i, group in enumerate(GROUPS)},
                   "validation_surface": surface, "meshes": {}}
            for resolution in plan["geometry_diagnostics_resolutions"]:
                mesh, metrics = extract_surface(model, resolution)
                metrics["topology_indicators_match"] = bool(metrics.get("reconstruction_watertight")) and metrics.get("reconstruction_components") == 1 and metrics.get("reconstruction_euler_number") == -2
                if mesh is not None:
                    mesh.export(directory / f"{kind}-r{resolution}.ply")
                row["meshes"][str(resolution)] = metrics
            (directory / f"{kind}-diagnostics.json").write_text(json.dumps(row, indent=2)+"\n")
            rows.append(row)
            print(json.dumps({"trial": row["trial"], "checkpoint": kind,
               "step": row["selected_step"], "validation_mae": overall["mae"],
               "paired_sign": row["groups"][GROUPS[-1]]["balanced_sign_accuracy"],
               "mesh128": row["meshes"]["128"]}), flush=True)
    with (OUT / "fine-4000/history.csv").open() as a, (OUT / "fine-12000/history.csv").open() as b:
        a_rows, b_rows = list(csv.DictReader(a)), list(csv.DictReader(b))
    assert a_rows == b_rows[:4000], "Longer run must reproduce the exact first4000 updates"
    # The original profile must also reproduce the historical baseline updates;
    # only checkpoint-selection validation differs, not optimization.
    with (ROOT / "runs/subset-step5/1536353/mlp-s0/history.csv").open() as f:
        old_rows = list(csv.DictReader(f))
    with (OUT / "original-4000/history.csv").open() as f:
        new_rows = list(csv.DictReader(f))
    loss_fields = ["step", "total", "sdf", "eikonal", "surface", "normal"]
    assert [{k: r[k] for k in loss_fields} for r in old_rows] == [{k: r[k] for k in loss_fields} for r in new_rows]
    result = {"status": "complete", "trials": 3, "checkpoint_diagnostics": 6,
              "historical_test_queries_accessed": False,
              "original_training_matches_historical": True,
              "fine_training_4000_step_prefix_identical": True, "results": rows}
    (OUT / "summary.json").write_text(json.dumps(result, indent=2)+"\n")
    record("Pilot validation diagnostics completed", "Three trials and six checkpoints reported at "
           "both grid sizes. Original training exactly reproduces historical losses; fine12000 "
           "exactly reproduces the fine4000 prefix. No test-data claim or parameter retuning.",
           {"summary_sha256": sha256(OUT / "summary.json")}, OUT)


if __name__ == "__main__":
    main()
