"""Measure full dense/cache scaling on seeded, untrained finite-kernel models.

Shared networks and nested expert prefixes are identical across K. These are
timing/identity checks, not independently trained reconstruction experiments.
"""
import argparse
import json
from pathlib import Path
import statistics
import time

import torch

from .journal import record
from .kernel_model import KernelMoE
from .mesh_data import PreparedMesh


def summarize(samples):
    values = torch.tensor(samples, dtype=torch.float64)
    return {"median_seconds": statistics.median(samples), "min_seconds": min(samples),
            "p25_seconds": values.quantile(.25).item(), "p75_seconds": values.quantile(.75).item(),
            "max_seconds": max(samples), "samples_seconds": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--experts", type=int, nargs="+", default=[16, 64, 256, 1024, 4096])
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if min(*args.experts, args.batch_size, args.repeats, args.batches, args.threads) < 1:
        parser.error("All counts must be positive")
    if args.out.exists():
        parser.error("Use a fresh output directory to preserve earlier measurements")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    data = PreparedMesh(args.data, mode="train")
    maximum = max(args.experts)
    if maximum > min(4096, len(data.arrays["train_p"])):
        parser.error("Expert count exceeds the shared training candidate pool")
    args.out.mkdir(parents=True)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    record("Finite-kernel scaling started", "Seeded untrained nested-expert models; fixed m=16/H=32 "
           "and shared 3-32-16 query / 3-120-120-32 basis. CPU forward timing; cache aggregation "
           "and snapshot setup are measured separately. No reconstruction ranking across K.", settings, args.out)
    try:
        anchor_started = time.perf_counter()
        indices = data.anchor_indices(maximum, 100, "fps", 4096)
        anchor_seconds = time.perf_counter() - anchor_started
        points, normals = data.tensor("train_p")[indices], data.tensor("train_n")[indices]
        source = KernelMoE(points, normals).eval()
        with torch.no_grad():
            source.coefficients.normal_(std=.1)
        source_state = source.state_dict()
        generator = torch.Generator().manual_seed(args.seed + 1)
        queries = 2*torch.rand(args.batch_size, 3, generator=generator)-1
        report = {"settings": settings, "architecture": source.inference_config,
                  "trained": False, "prepared_samples_sha256": data.samples_sha256,
                  "nested_fps_selection_seconds": anchor_seconds,
                  "anchor_indices": indices.tolist(), "results": []}
        for count in args.experts:
            model = KernelMoE(points[:count], normals[:count]).eval()
            state = {name: value[:count] if name in {"points", "normals", "keys.weight", "coefficients"}
                     else value for name, value in source_state.items()}
            model.load_state_dict(state)
            frozen = model.freeze()
            with torch.no_grad():
                dense_value, cached_value = model.forward_dense(queries), frozen(queries)
            torch.testing.assert_close(dense_value, cached_value, rtol=1e-4, atol=1e-5)
            error = (dense_value-cached_value).abs().max().item()
            samples = {"dense": [], "cached": []}
            paths = {"dense": model.forward_dense, "cached": frozen}
            with torch.inference_mode():
                for forward in paths.values():
                    for _ in range(3):
                        forward(queries)
                for repeat in range(args.repeats):
                    order = ("dense", "cached") if repeat % 2 == 0 else ("cached", "dense")
                    for name in order:
                        started = time.perf_counter()
                        for _ in range(args.batches):
                            paths[name](queries)
                        samples[name].append((time.perf_counter()-started)/args.batches)
            aggregate_samples, snapshot_samples = [], []
            with torch.no_grad():
                for _ in range(3):
                    model.cache_terms()
                for _ in range(args.repeats):
                    started = time.perf_counter()
                    for _ in range(args.batches):
                        model.cache_terms()
                    aggregate_samples.append((time.perf_counter()-started)/args.batches)
                    started = time.perf_counter()
                    model.freeze()
                    snapshot_samples.append(time.perf_counter()-started)
            dense, cached = summarize(samples["dense"]), summarize(samples["cached"])
            result = {"experts": count, "parameters": sum(value.numel() for value in model.parameters()),
                      "max_abs_dense_cached_error": error, "dense": dense, "cached": cached,
                      "aggregate_build": summarize(aggregate_samples),
                      "full_snapshot_build": summarize(snapshot_samples),
                      "median_forward_speedup": dense["median_seconds"]/cached["median_seconds"],
                      "frozen_tensor_bytes": frozen.tensor_bytes(),
                      "live_tensor_bytes": sum(value.numel()*value.element_size() for value in model.state_dict().values())}
            report["results"].append(result)
            (args.out/"benchmark.json").write_text(json.dumps(report, indent=2)+"\n")
            print(json.dumps({"K": count, "dense_ms": 1000*dense["median_seconds"],
                "cached_ms": 1000*cached["median_seconds"], "speedup": result["median_forward_speedup"],
                "error": error, "snapshot_tensor_bytes": frozen.tensor_bytes()}), flush=True)
        assert len({result["frozen_tensor_bytes"] for result in report["results"]}) == 1
        report["passed"] = True
        (args.out/"benchmark.json").write_text(json.dumps(report, indent=2)+"\n")
        record("Finite-kernel scaling completed", "All dense/frozen identities passed; frozen tensor "
               "payload size is independent of K. Timings are local CPU forward medians with "
               "interquartile ranges, excluding construction and geometry preprocessing.",
               {"results": report["results"]}, args.out)
    except Exception as exc:
        record("Finite-kernel scaling failed", f"{type(exc).__name__}: {exc}", {"error": repr(exc)}, args.out)
        raise


if __name__ == "__main__":
    main()
