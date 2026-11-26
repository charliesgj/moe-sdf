"""Run from the project directory: python -m sdf_project.train --model baseline"""
import argparse
import csv
import json
import math
import platform
import time
from pathlib import Path
import torch
from .geometry import query_points, sphere_sdf, surface_points
from .models import build_model, spatial_gradient
from .journal import record
from .diagnostics import gate_statistics
from .anchor_metrics import anchor_coverage


def choose_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable; use --device cpu")
    return torch.device(name)


def distance_data_loss(prediction, target, kind):
    if kind == "scaled-huber":
        # Match the MSE slope at 0.05 while strengthening small signed-distance residuals.
        return 0.1 * torch.nn.functional.smooth_l1_loss(prediction, target, beta=0.003)
    return (prediction - target).square().mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["baseline", "moe", "attention", "kernel"], required=True)
    parser.add_argument("--data", type=Path, help="Prepared mesh directory; omit for analytic sphere")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--grad-batch-size", type=int, default=64)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--experts", type=int, default=16)
    parser.add_argument("--anchors", choices=["fps", "random", "geometry-fps"], default="fps")
    parser.add_argument("--anchor-candidates", type=int, default=4096)
    parser.add_argument("--anchor-normal-weight", type=float, default=.2,
                        help="Normal feature weight for geometry-fps, in normalized position units")
    parser.add_argument("--sigma", type=float, default=0.35)
    parser.add_argument("--attention-mode", choices=["content", "fixed", "learned"], default="learned")
    parser.add_argument("--attention-dim", type=int, default=16)
    parser.add_argument("--query-width", type=int, default=32)
    parser.add_argument("--kernel-features", type=int, default=16)
    parser.add_argument("--residual-features", type=int, default=32)
    parser.add_argument("--feature-floor", type=float, default=1e-4)
    parser.add_argument("--attention-temperature", type=float, default=None,
                        help="Fixed positive temperature; defaults to sqrt(attention-dim)")
    parser.add_argument("--radius", type=float, default=0.6)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--distance-loss", choices=["mse", "scaled-huber"], default="mse",
                        help="Pointwise SDF loss. Scaled Huber uses 0.1 * SmoothL1(beta=0.003).")
    parser.add_argument("--lambda-eik", type=float, default=0.05)
    parser.add_argument("--lambda-surface", type=float, default=0.1)
    parser.add_argument("--lambda-normal", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--validation-every", type=int, default=100)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.grad_batch_size, args.experts,
           args.threads, args.log_every, args.validation_every,
           args.attention_dim, args.query_width, args.anchor_candidates,
           args.kernel_features, args.residual_features) < 1:
        parser.error("Counts must be positive")
    if not math.isfinite(args.feature_floor) or args.feature_floor <= 0:
        parser.error("Feature floor must be finite and positive")
    if not math.isfinite(args.anchor_normal_weight) or args.anchor_normal_weight < 0:
        parser.error("Anchor normal weight must be finite and nonnegative")
    if args.model == "attention":
        if args.attention_temperature is None:
            args.attention_temperature = math.sqrt(args.attention_dim)
        if not math.isfinite(args.attention_temperature) or args.attention_temperature <= 0:
            parser.error("Attention temperature must be finite and positive")
        if not math.isfinite(args.sigma) or (args.attention_mode == "learned" and args.sigma <= 1e-4):
            parser.error("Initial learned sigma must exceed 0.0001 and sigma must be finite")
    if not 0 < args.radius < 0.9 or args.sigma <= 0 or args.lr <= 0:
        parser.error("Require 0 < radius < .9, sigma > 0, and lr > 0")
    if min(args.lambda_eik, args.lambda_surface, args.lambda_normal) < 0:
        parser.error("Loss weights must be nonnegative")
    baseline_width = 96 if args.data else 64
    default_width = baseline_width if args.model == "baseline" else (120 if args.model == "kernel" else 32)
    args.width = args.width if args.width is not None else default_width
    args.depth = args.depth if args.depth is not None else (3 if args.model == "baseline" else 2)
    if args.width < 1 or args.depth < 1:
        parser.error("width and depth must be positive")
    out = args.out or Path("runs") / args.model
    out.mkdir(parents=True, exist_ok=True)
    if (out / "checkpoint.pt").exists() or (out / "history.csv").exists():
        parser.error(f"{out} already contains a run; choose a new --out directory")
    config = vars(args).copy()
    config["out"] = str(out)
    config["data"] = str(args.data) if args.data else None
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    data, anchors, anchor_summary = None, None, None
    if args.data:
        from .mesh_data import PreparedMesh
        data = PreparedMesh(args.data, mode="train")
        config["samples_sha256"] = data.samples_sha256
        if args.model in {"moe", "attention", "kernel"}:
            anchor_started = time.perf_counter()
            indices = data.anchor_indices(args.experts, args.seed + 100, args.anchors,
                                          args.anchor_candidates, args.anchor_normal_weight)
            selection_seconds = time.perf_counter() - anchor_started
            anchors = (data.tensor("train_p")[indices], data.tensor("train_n")[indices])
            config["anchor_indices"] = indices.tolist()
            anchor_summary = {"method": args.anchors, "experts": args.experts,
                "candidate_seed": args.seed + 100, "candidate_limit": args.anchor_candidates,
                "candidate_count": min(args.anchor_candidates, len(data.arrays["train_p"])),
                "normal_weight": args.anchor_normal_weight, "selection_seconds": selection_seconds,
                "training_surface_indices": indices.tolist(),
                "training_surface_coverage": anchor_coverage(data.tensor("train_p"), data.tensor("train_n"),
                                                             *anchors, args.anchor_normal_weight)}
        config["checkpoint_selection"] = "minimum validation SDF MSE; no test-query access"
    else:
        config["checkpoint_selection"] = "last step (analytic sphere starter protocol)"
    model = build_model(config, anchors=anchors).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    # Sampling is independent of model initialization and anchor generation.
    generator = torch.Generator().manual_seed(args.seed + 1)
    environment = {"python": platform.python_version(), "torch": str(torch.__version__),
                   "platform": platform.platform(), "device": str(device),
                   "threads": args.threads,
                   "trainable_parameters": sum(p.numel() for p in model.parameters())}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (out / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    if anchor_summary is not None:
        (out / "anchor_summary.json").write_text(json.dumps(anchor_summary, indent=2) + "\n")
    record("Training started", f"{args.model}; data={args.data or 'analytic sphere'}; "
           f"seed={args.seed}; steps={args.steps}; parameters={environment['trainable_parameters']}; "
           f"batch={args.batch_size}; gradient batch={args.grad_batch_size}; lr={args.lr}.",
           {"config": config, "environment": environment, "anchor_summary": anchor_summary}, out)
    print(json.dumps(environment), flush=True)
    started = time.perf_counter()
    best_validation, best_step, best_state = float("inf"), None, None
    with (out / "history.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["step", "total", "sdf", "eikonal", "surface", "normal",
            "validation_sdf_mse", "validation_gate_entropy", "validation_gate_effective_experts",
            "validation_gate_max_weight", "distance_sigma"])
        writer.writeheader()
        for step in range(1, args.steps + 1):
            optimizer.zero_grad(set_to_none=True)
            if data is None:
                x = query_points(args.batch_size, args.radius, generator)
                target = sphere_sdf(x, args.radius)
            else:
                x, target = data.queries(args.batch_size, generator)
            x, target = x.to(device), target.to(device)
            data_loss = distance_data_loss(model(x), target, args.distance_loss)
            zero = data_loss.new_zeros(())
            eikonal_loss = zero
            if args.lambda_eik:
                if data is None:
                    xe = query_points(args.grad_batch_size, args.radius, generator)
                else:
                    xe = 2 * torch.rand(args.grad_batch_size, 3, generator=generator) - 1
                xe = xe.to(device).requires_grad_(True)
                grad = spatial_gradient(model(xe), xe, create_graph=True)
                eikonal_loss = (grad.norm(dim=-1) - 1).square().mean()
            surface_loss, normal_loss = zero, zero
            if args.lambda_surface or args.lambda_normal:
                if data is None:
                    p, n = surface_points(args.grad_batch_size, args.radius, generator)
                else:
                    p, n = data.surface(args.grad_batch_size, generator)
                p, n = p.to(device).requires_grad_(bool(args.lambda_normal)), n.to(device)
                pred_surface = model(p)
                surface_loss = pred_surface.square().mean()
                if args.lambda_normal:
                    grad = spatial_gradient(pred_surface, p, create_graph=True)
                    normal_loss = (grad - n).square().sum(-1).mean()
            total = (data_loss + args.lambda_eik * eikonal_loss
                     + args.lambda_surface * surface_loss + args.lambda_normal * normal_loss)
            if not torch.isfinite(total):
                raise RuntimeError(f"Non-finite loss at step {step}")
            total.backward()
            optimizer.step()
            values = [total, data_loss, eikonal_loss, surface_loss, normal_loss]
            row = dict(zip(["total", "sdf", "eikonal", "surface", "normal"],
                           [v.detach().item() for v in values]))
            row["step"] = step
            if data is not None and (step % args.validation_every == 0 or step == args.steps):
                with torch.no_grad():
                    prediction = torch.cat([model(chunk.to(device)).cpu()
                        for chunk in data.tensor("validation_x").split(1024)])
                    score = (prediction - data.tensor("validation_sdf")).square().mean().item()
                    diagnostic = gate_statistics(model, data.tensor("validation_x").to(device))
                row["validation_sdf_mse"] = score
                if diagnostic is not None:
                    row["validation_gate_entropy"] = diagnostic["mean_entropy_nats"]
                    row["validation_gate_effective_experts"] = diagnostic["effective_experts_per_query"]
                    row["validation_gate_max_weight"] = diagnostic["mean_max_weight"]
                    row["distance_sigma"] = diagnostic.get("distance_sigma")
                if score < best_validation:
                    best_validation, best_step = score, step
                    best_state = {key: value.detach().cpu().clone()
                                  for key, value in model.state_dict().items()}
            writer.writerow(row)
            if step == 1 or step % args.log_every == 0 or step == args.steps:
                print(f"step={step:5d} total={row['total']:.6f} sdf={row['sdf']:.6f} "
                      f"eik={row['eikonal']:.6f} normal={row['normal']:.6f}", flush=True)
                handle.flush()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - started
    # CPU weights allow evaluation without needing the training accelerator.
    last_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    state = best_state if data is not None else last_state
    torch.save({"config": config, "state_dict": state, "selected_step": best_step or args.steps}, out / "checkpoint.pt")
    if data is not None:
        torch.save({"config": config, "state_dict": last_state, "selected_step": args.steps}, out / "last.pt")
    summary = {"seconds": elapsed, "steps": args.steps, "last_losses": row,
               "selected_step": best_step or args.steps,
               "best_validation_sdf_mse": best_validation if data is not None else None}
    (out / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    record("Training completed", f"{args.model}; selected step={summary['selected_step']}; "
           f"training seconds={elapsed:.2f}; validation SDF MSE={summary['best_validation_sdf_mse']}. "
           "Test metrics have not been used for checkpoint selection.", summary, out)
    print(f"Saved {out / 'checkpoint.pt'}; training_seconds={elapsed:.2f}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        record("Training failed", f"{type(exc).__name__}: {exc}", {"error": repr(exc)})
        raise
