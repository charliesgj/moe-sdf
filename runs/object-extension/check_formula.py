"""Verify the report's cache formula and spatial gradient against the dense finite kernel."""
import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sdf_project.models import load_model


def check():
    registry = json.loads((ROOT / "runs/multiseed-step8/selected_frozen.json").read_text())
    records = [r for r in registry if r["family"] == "kernel"]
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(20261125)
    max_value = max_gradient = 0.0
    for row in records:
        checkpoint = torch.load(ROOT / row["checkpoint"], map_location="cpu", weights_only=True)
        model = load_model(checkpoint).double().eval()
        x = (torch.rand((97, 3), dtype=torch.float64, generator=rng) * 2 - 1).requires_grad_()
        u, v, h = model.query_features(x), model.key_features(), model.basis_net(x)
        A = v.T @ model.normals
        b = v.T @ (model.normals * model.points).sum(-1)
        C = v.T @ model.coefficients
        z = v.sum(0)
        regrouped = (((u @ A) * x).sum(-1) - u @ b + ((u @ C) * h).sum(-1)) / (u @ z)
        dense = model.forward_dense(x)
        max_value = max(max_value, float((regrouped-dense).abs().max().detach()))
        g1 = torch.autograd.grad(regrouped.sum(), x)[0]
        g2 = torch.autograd.grad(dense.sum(), x)[0]
        max_gradient = max(max_gradient, float((g1-g2).abs().max()))
    assert len(records) == 9 and max(max_value, max_gradient) < 1e-10
    return {"trained_kernel_checkpoints": len(records), "queries_per_checkpoint": 97, "rng_seed": 20261125,
            "dtype": "float64", "max_abs_field_error": max_value, "max_abs_input_gradient_error": max_gradient}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.parse_args().out.write_text(json.dumps(check(), indent=2) + "\n")
