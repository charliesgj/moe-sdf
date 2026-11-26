"""Interpolate source-mesh distances at the very same query locations as the pilot."""
from itertools import product
import json

import numpy as np
import torch

from probe import HERE, RUN, queries
from sdf_project.journal import sha256
from sdf_project.mesh_data import PreparedMesh, signed_distance


def interpolate_mesh(mesh, xyz, resolution):
    axis = torch.linspace(-1, 1, resolution).numpy()
    grid_xyz = (xyz.astype(np.float64) + 1) * ((resolution - 1) / 2)
    lower = np.floor(grid_xyz).astype(int).clip(0, resolution - 2)
    fraction = (grid_xyz - lower)[:, None, :]
    offsets = np.array(list(product((0, 1), repeat=3)))
    vertices = lower[:, None, :] + offsets
    nodes, inverse = np.unique(vertices.reshape(-1, 3), axis=0, return_inverse=True)
    corners = inverse.reshape(len(xyz), 8)
    weights = np.where(offsets, fraction, 1 - fraction).prod(axis=2)
    coordinates = axis[nodes]
    # Trilinear interpolation reproduces any affine field, including each coordinate.
    np.testing.assert_allclose((weights[:, :, None] * coordinates[corners]).sum(axis=1), xyz, atol=2e-7, rtol=0)
    distances = signed_distance(mesh, coordinates)
    return (weights * distances[corners]).sum(axis=1), len(nodes)


def main():
    torch.set_num_threads(1)
    inputs = HERE / "results.json"
    pilot = json.loads(inputs.read_text())
    models = {row["object"]: row for row in pilot["results"] if row["method"] == "learned"}
    protocol = json.loads((RUN / "protocol.json").read_text())
    rows = []
    for i, obj in enumerate(protocol["objects"], 1):
        rec = models[obj["category"]]
        mesh = PreparedMesh(RUN / f"object-{i}" / "data", mode="train").mesh()
        xyz, target, _ = queries(mesh, pilot["queries_per_object"], rec["probe_seed"])
        approximation, n_nodes = interpolate_mesh(mesh, xyz, pilot["resolution"])
        rows.append({"object": obj["category"], "dataset": rec["dataset"], "probe_seed": rec["probe_seed"],
                     "unique_grid_vertices": n_nodes, "queries": len(xyz),
                     "mesh_grid_mae": float(np.mean(np.abs(approximation-target)))})
        print(f"Checked {obj['category']}: {n_nodes} distinct lattice vertices.", flush=True)
    result = {"pilot_sha256": sha256(inputs), "resolution": pilot["resolution"],
              "label_convention": "Project triangle signed distance, evaluated at source grid vertices and fresh queries.",
              "results": rows}
    (HERE / "mesh-reference.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
