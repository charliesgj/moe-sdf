"""Evaluate fresh sphere queries; write metrics.json and an xy cross section."""
import argparse
import csv
import json
import math
import os
import platform
import time
from pathlib import Path
import torch
from .geometry import query_points, sphere_sdf, surface_points
from .models import load_model, spatial_gradient
from .journal import record, sha256
from .diagnostics import gate_statistics
from .anchor_metrics import anchor_coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--checkpoint", type=Path)
    choice.add_argument("--analytic", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--radius", type=float, default=0.6,
                        help="Used only with --analytic; checkpoint stores its radius")
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--data", type=Path, help="Override the prepared data directory stored in a mesh checkpoint")
    parser.add_argument("--grid-resolution", type=int, default=64, help="Mesh zero-surface extraction resolution")
    parser.add_argument("--kernel-inference", choices=["dense", "cached"], default="cached",
                        help="Full finite-kernel model only; cached uses an independent frozen snapshot")
    args = parser.parse_args()
    if args.samples < 1 or args.threads < 1 or not 0 < args.radius < 0.9 or args.grid_resolution < 16:
        parser.error("Require samples/threads > 0 and 0 < radius < .9")
    torch.set_num_threads(args.threads)
    data = None
    if args.analytic:
        radius = args.radius
        model = lambda x: sphere_sdf(x, radius)
        name, parameters = "analytic sphere", 0
        out = args.out or Path("runs/analytic")
    else:
        # Only load your own project checkpoints.
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        radius = config["radius"]
        model = load_model(checkpoint)
        model.eval()
        name = config["model"]
        parameters = sum(p.numel() for p in model.parameters())
        out = args.out or args.checkpoint.parent
        if config.get("data"):
            from .mesh_data import PreparedMesh
            data = PreparedMesh(args.data or config["data"], config.get("samples_sha256"), mode="evaluation")
            args.samples = min(args.samples, len(data.arrays["test_uniform_x"]), len(data.arrays["test_p"]))
    out.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(args.seed)
    metrics = {"model": name, "radius": radius, "samples_per_distribution": args.samples,
               "evaluation_seed": args.seed, "device": "cpu", "threads": args.threads,
               "trainable_parameters": parameters, "torch": str(torch.__version__),
               "python": platform.python_version()}
    if data is not None:
        metrics.pop("radius")
        metrics["shape_type"] = "triangle_mesh"
        metrics["auxiliary_sampling_seed"] = metrics.pop("evaluation_seed")
        metrics["prepared_samples_sha256"] = data.samples_sha256
        metrics["prepared_query_seeds"] = data.metadata["seeds"]
        metrics["data_directory"] = str(data.directory)
        metrics["selected_training_step"] = checkpoint.get("selected_step")
        if hasattr(model, "points"):
            metrics["anchor_strategy"] = config["anchors"]
            metrics["anchor_coverage_test"] = anchor_coverage(
                data.tensor("test_p")[:args.samples], data.tensor("test_n")[:args.samples],
                model.points, model.normals, config.get("anchor_normal_weight", .2))
    if hasattr(model, "gates"):
        metrics["gate_diagnostics"] = {}
    diagnostic_model = model
    if not args.analytic and config["model"] == "kernel":
        metrics["kernel_inference"] = args.kernel_inference
        metrics["kernel_features"] = config["kernel_features"]
        metrics["residual_features"] = config["residual_features"]
        metrics["kernel_definition"] = "dot(softplus(query)+floor, softplus(key)+floor); not softmax"
        metrics["residual_family"] = "expert coefficients dot shared global basis h(x)"
        if args.kernel_inference == "cached":
            started = time.perf_counter()
            model = model.freeze()
            metrics["frozen_snapshot_build_seconds"] = time.perf_counter() - started
            metrics["frozen_tensor_bytes"] = model.tensor_bytes()
            payload = model.payload()
            payload["source_checkpoint_sha256"] = sha256(args.checkpoint)
            torch.save(payload, out / "kernel_cached.pt")
        else:
            model = model.dense_field()
    record("Evaluation started", f"{name}; {args.samples} queries per distribution; "
           f"checkpoint={args.checkpoint or 'analytic'}.", vars(args), out)
    for distribution in ["uniform", "near"]:
        if data is None:
            x = query_points(args.samples, radius, generator, distribution)
            target = sphere_sdf(x, radius)
        else:
            x = data.tensor(f"test_{distribution}_x")[:args.samples]
            target = data.tensor(f"test_{distribution}_sdf")[:args.samples]
        with torch.no_grad():
            pred = model(x)
        error = pred - target
        metrics[f"{distribution}_sdf_mae"] = error.abs().mean().item()
        metrics[f"{distribution}_sdf_rmse"] = error.square().mean().sqrt().item()
        metrics[f"{distribution}_sdf_abs_error_p95"] = error.abs().quantile(.95).item()
        metrics[f"{distribution}_sign_accuracy"] = ((pred < 0) == (target < 0)).float().mean().item()
        if hasattr(diagnostic_model, "gates"):
            metrics["gate_diagnostics"][distribution] = gate_statistics(diagnostic_model, x)
    xe = (query_points(args.samples, radius, generator, "uniform") if data is None
          else data.tensor("test_uniform_x")[:args.samples]).requires_grad_(True)
    gradient = spatial_gradient(model(xe), xe)
    metrics["eikonal_abs_error_uniform"] = (gradient.norm(dim=-1) - 1).abs().mean().item()
    if data is None:
        p, n = surface_points(args.samples, radius, generator)
    else:
        p, n = data.tensor("test_p")[:args.samples], data.tensor("test_n")[:args.samples]
    p.requires_grad_(True)
    surface_prediction = model(p)
    grad_surface = spatial_gradient(surface_prediction, p)
    unit_gradient = torch.nn.functional.normalize(grad_surface, dim=-1)
    cosine = (unit_gradient * n).sum(-1).clamp(-1, 1)
    metrics["surface_abs_sdf_mean"] = surface_prediction.detach().abs().mean().item()
    metrics["surface_normal_angle_degrees_mean"] = (cosine.acos() * 180 / math.pi).mean().item()
    metrics["surface_near_zero_gradient_fraction"] = (grad_surface.norm(dim=-1) < 1e-8).float().mean().item()
    # CPU throughput of pure forward only; excludes loading, gradients and meshing.
    timing_x = query_points(1024, radius, generator, "uniform")
    with torch.inference_mode():
        for _ in range(3):
            model(timing_x)
        start = time.perf_counter()
        for _ in range(20):
            model(timing_x)
        seconds = time.perf_counter() - start
    metrics["forward_cpu_seconds_per_1024_queries"] = seconds / 20
    if data is not None:
        from .mesh_evaluation import evaluate_reconstruction
        metrics.update(evaluate_reconstruction(model, data, out, args.grid_resolution, args.samples, args.seed))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)
    # Plot lazily so numerical evaluation code is easy to read separately.
    # Keep the plotting cache local, including under a restricted desktop sandbox.
    os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    axis = torch.linspace(-1, 1, 161)
    xx, yy = torch.meshgrid(axis, axis, indexing="ij")
    grid = torch.stack([xx.flatten(), yy.flatten(), torch.zeros(xx.numel())], dim=-1)
    with torch.inference_mode():
        pred = torch.cat([model(chunk) for chunk in grid.split(1024)]).reshape(161, 161).numpy()
    if data is None:
        target = sphere_sdf(grid, radius).reshape(161, 161).numpy()
    else:
        from .mesh_data import signed_distance
        target = signed_distance(data.mesh(), grid.numpy()).reshape(161, 161)
    fields = [target, pred, abs(pred - target)]
    titles = ["Exact sphere SDF" if data is None else "Triangle-mesh SDF",
              f"{name}: predicted SDF", "Absolute SDF error"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    for index, (ax, values, title) in enumerate(zip(axes, fields, titles)):
        options = dict(vmin=-radius if data is None else -0.8, vmax=1, cmap="coolwarm") if index < 2 else dict(vmin=0, cmap="magma")
        picture = ax.imshow(values.T, extent=[-1, 1, -1, 1], origin="lower", **options)
        if index < 2 and values.min() < 0 < values.max():
            ax.contour(axis.numpy(), axis.numpy(), values.T, levels=[0], colors="black", linewidths=1)
        ax.set(title=title, xlabel="x", ylabel="y", aspect="equal")
        fig.colorbar(picture, ax=ax, shrink=0.8)
    subject = f"Sphere of radius {radius:.2f}" if data is None else "Normalized triangle mesh"
    fig.suptitle(subject + " | slice z = 0 | black line: zero level set")
    fig.savefig(out / "slice.png", dpi=160)
    plt.close(fig)
    history = out / "history.csv"
    if history.exists():
        with history.open() as handle:
            rows = list(csv.DictReader(handle))
        fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
        for key in ["total", "sdf", "eikonal", "surface", "normal"]:
            ax.semilogy([int(row["step"]) for row in rows],
                        [max(float(row[key]), 1e-12) for row in rows], label=key)
        ax.set(xlabel="Training step", ylabel="Loss (individual terms unweighted)", title=name)
        ax.legend()
        fig.savefig(out / "losses.png", dpi=160)
        plt.close(fig)
    print(f"Saved {out / 'metrics.json'} and {out / 'slice.png'}", flush=True)
    record("Evaluation completed", f"{name}; uniform SDF MAE={metrics['uniform_sdf_mae']:.7f}; "
           f"near-surface SDF MAE={metrics['near_sdf_mae']:.7f}; "
           f"CPU forward seconds/1024={metrics['forward_cpu_seconds_per_1024_queries']:.7f}. "
           f"Reconstruction status={metrics.get('reconstruction_status', 'sphere slice only')}.", metrics, out)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        record("Evaluation failed", f"{type(exc).__name__}: {exc}", {"error": repr(exc)})
        raise
