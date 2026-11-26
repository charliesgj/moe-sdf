"""Extract the learned zero surface and measure sampled geometric error."""
from pathlib import Path
import os
import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
from .mesh_data import sample_surface


def extract_surface(model, resolution=64):
    """Evaluate a regular grid in [-1,1]^3; preserve every extracted component."""
    axis = torch.linspace(-1, 1, resolution)
    x, y, z = torch.meshgrid(axis, axis, axis, indexing="ij")
    points = torch.stack([x.flatten(), y.flatten(), z.flatten()], dim=-1)
    with torch.inference_mode():
        field = torch.cat([model(chunk) for chunk in points.split(4096)])
    return surface_from_grid(field.reshape(resolution, resolution, resolution).numpy())


def surface_from_grid(field):
    """Extract the zero surface of a cubic x,y,z-ordered grid on [-1,1]^3."""
    resolution = field.shape[0]
    boundary = np.concatenate([field[0].ravel(), field[-1].ravel(), field[:, 0].ravel(),
                               field[:, -1].ravel(), field[:, :, 0].ravel(), field[:, :, -1].ravel()])
    result = {"grid_resolution": resolution, "grid_domain": [-1, 1],
              "negative_grid_boundary_fraction": float((boundary < 0).mean())}
    if not field.min() < 0 < field.max():
        return None, {**result, "reconstruction_status": "no_zero_crossing"}
    vertices, faces, _, _ = marching_cubes(field, level=0, spacing=(2/(resolution-1),)*3,
                                          gradient_direction="ascent", allow_degenerate=False)
    mesh = trimesh.Trimesh(vertices=vertices-1, faces=faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    return mesh, {**result, "reconstruction_status": "extracted",
                  "reconstruction_vertices": len(mesh.vertices),
                  "reconstruction_faces": len(mesh.faces),
                  "reconstruction_watertight": bool(mesh.is_watertight),
                  "reconstruction_components": int(mesh.body_count),
                  "reconstruction_euler_number": int(mesh.euler_number)}


def evaluate_reconstruction(model, data, out, resolution=64, count=4096, seed=2026):
    mesh, result = extract_surface(model, resolution)
    out = Path(out)
    result["surface_sampling_seed"] = seed + 700
    result["sampled_surface_chamfer_definition"] = "0.5*(mean pred-to-true + mean true-to-pred); unsquared Euclidean sample distances"
    if mesh is not None:
        mesh.export(out / "reconstruction_normalized.ply")
        world = mesh.copy()
        transform = data.metadata["normalization"]
        world.vertices = world.vertices / transform["world_to_normalized_scale"] + np.array(transform["world_center"])
        world.export(out / "reconstruction_world.ply")
        pred, _ = sample_surface(mesh, count, np.random.default_rng(seed + 700))
        true = data.arrays["test_p"][:count]
        pred_to_true = cKDTree(true).query(pred)[0]
        true_to_pred = cKDTree(pred).query(true)[0]
        result["sampled_surface_chamfer_l1_mean"] = float(.5*(pred_to_true.mean()+true_to_pred.mean()))
        result["sampled_surface_distance_p95_max_direction"] = float(max(
            np.quantile(pred_to_true, .95), np.quantile(true_to_pred, .95)))
    else:
        result["sampled_surface_chamfer_l1_mean"] = None
        result["sampled_surface_distance_p95_max_direction"] = None

    os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig = plt.figure(figsize=(13.5, 4.5), constrained_layout=True)
    fig.suptitle(f"Mesh reconstruction | {type(model).__name__} | normalized coordinates")
    axes = [fig.add_subplot(1, 3, i+1, projection="3d") for i in range(3)]
    for ax, surface, title in zip(axes[:2], [data.mesh(), mesh], ["True mesh", "Predicted zero surface"]):
        if surface is not None:
            # Only the display is subsampled on large meshes; metrics use the full mesh.
            ids = np.linspace(0, len(surface.faces)-1, min(16000, len(surface.faces))).astype(int)
            collection = Poly3DCollection(surface.triangles[ids], facecolor="lightsteelblue", edgecolors="none")
            ax.add_collection3d(collection)
        else:
            ax.text(0, 0, 0, "No zero crossing")
        ax.set_title(title)
    true = data.tensor("test_p")[:count]
    with torch.inference_mode():
        error = torch.cat([model(chunk) for chunk in true.split(1024)]).abs().numpy()
    picture = axes[2].scatter(*true.numpy().T, c=error, s=3, cmap="magma", vmin=0)
    axes[2].set_title("Absolute SDF on true surface")
    fig.colorbar(picture, ax=axes[2], shrink=.6)
    for ax in axes:
        ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1), xlabel="x", ylabel="y", zlabel="z")
        ax.set_xticks([-1, 0, 1])
        ax.set_yticks([-1, 0, 1])
        ax.set_zticks([-1, 0, 1])
        ax.set_box_aspect((1, 1, 1), zoom=.85)
        ax.view_init(elev=25, azim=-55)
    fig.savefig(out / "surface_comparison.png", dpi=160)
    plt.close(fig)
    return result
