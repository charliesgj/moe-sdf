"""Rebuild the ShapeNet quality and query-cost comparison from the per-fit measurements."""
import argparse
import os
from pathlib import Path
from statistics import fmean

from train_study import HERE, PLAN, ROOT, RUN, read
from fetch_models import save
from sdf_project.journal import sha256

LABELS = {"mlp": "Global MLP", "learned": "Distance-modulated MoE", "kernel": "Finite-kernel MoE"}
METRICS = ("mae", "broad_mae", "query_ms", "build_ms", "offset_sign", "deployed_tensor_bytes")
PAIRS = (("kernel", "mlp"), ("kernel", "learned"), ("learned", "mlp"))


def percent(value, reference):
    return 100 * (value / reference - 1)


def summarize(run):
    plan = read(PLAN)
    measured, audit = (read(run / f"{k}.json") for k in ("measurements", "audit"))
    assert measured["plan_sha256"] == sha256(PLAN) == audit["plan_sha256"]
    assert sha256(run / "measurements.json") == audit["measurements_sha256"]
    exact = {(r["model_id"], r["method"], r["seed"]): r for r in audit["exhaustive_scores"]}
    cells = measured["results"]
    assert len(cells) == len(exact) == audit["replayed_weights"] == plan["fits"]["expected_cells"]
    obj_rows = []
    for obj in read(run / "protocol.json")["objects"]:
        arms = {}
        for method in plan["fits"]["methods"]:
            rows = sorted((r for r in cells if r["model_id"] == obj["model_id"] and r["method"] == method),
                          key=lambda r: r["seed"])
            assert [r["seed"] for r in rows] == plan["fits"]["seeds"]
            arms[method] = {m: fmean(r[m] for r in rows) for m in METRICS}
            for profile, metric in (("common", "mae"), ("broad", "broad_mae")):
                arms[method]["winding_" + metric] = fmean(r.get(profile + "_winding_mae", r[metric]) for r in rows)
                arms[method]["exhaustive_" + metric] = fmean(exact[obj["model_id"], method, r["seed"]][metric] for r in rows)
            arms[method]["topology_matches"] = sum(r["topology_match"] for r in rows)
            if method == "kernel":
                arms[method]["explicit_dense_ms"] = fmean(r["dense_ms"] for r in rows)
        obj_rows.append({"category": obj["category"], "model_id": obj["model_id"], "methods": arms})
    means = {}
    for method in plan["fits"]["methods"]:
        rows = [o["methods"][method] for o in obj_rows]
        means[method] = {m: fmean(r[m] for r in rows) for m in rows[0]}
        means[method]["topology_matches"] = sum(r["topology_matches"] for r in rows)
    cells_by_key = {(r["model_id"], r["method"], r["seed"]): r for r in cells}
    contrasts = {}
    for candidate, baseline in PAIRS:
        a, b = means[candidate], means[baseline]
        comparison = {m + "_change_pct": percent(a[m], b[m]) for m in
                      ("mae", "broad_mae", "exhaustive_mae", "exhaustive_broad_mae", "winding_mae", "winding_broad_mae")}
        comparison["query_speedup"] = b["query_ms"] / a["query_ms"]
        comparison["lower_error_objects"] = sum(o["methods"][candidate]["mae"] < o["methods"][baseline]["mae"] for o in obj_rows)
        comparison["lower_error_seed_pairs"] = sum(cells_by_key[o["model_id"], candidate, s]["mae"] <
                cells_by_key[o["model_id"], baseline, s]["mae"] for o in obj_rows for s in plan["fits"]["seeds"])
        contrasts[candidate + "_vs_" + baseline] = comparison
    previous_file = ROOT / "runs/distance-fit-comparison/comparison.json"
    earlier = [o for o in read(previous_file)["objects"] if o["dataset"] == "ShapeNet"]
    assert len(earlier) == 3 and {o["model_id"] for o in earlier}.isdisjoint(o["model_id"] for o in obj_rows)
    pooled = {}
    for metric in ("mae", "broad_mae"):
        combined = {m: fmean([o["arms"][old][metric] for o in earlier] +
                             [o["methods"][m][metric] for o in obj_rows])
                    for m, old in (("learned", "moe_huber"), ("mlp", "mlp_huber"))}
        pooled[metric + "_change_pct"] = percent(combined["learned"], combined["mlp"])
    return {"completed": len(cells), "objects": obj_rows, "methods": means, "comparisons": contrasts,
            "two_revised_loss_shapenet_cohorts": {"distinct_objects": len(earlier) + len(obj_rows),
                "previous_summary_sha256": sha256(previous_file), "learned_vs_mlp": pooled},
            "kernel_lower_mae_than_mlp_and_faster_than_softmax":
                means["kernel"]["mae"] < means["mlp"]["mae"] and means["kernel"]["query_ms"] < means["learned"]["query_ms"],
            "plan_sha256": sha256(PLAN), "measurements_sha256": audit["measurements_sha256"], "audit_sha256": sha256(run / "audit.json")}


def figure(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    objs = summary["objects"]
    methods = list(LABELS)
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.0), sharey=True, layout="constrained")
    colors = ["#42788c", "#257367", "#b7532b"]
    markers = ["o", "s", "D"]
    for ax, metric, title in zip(axes, ("mae", "broad_mae"), ("Common queries", "Broader near-surface queries")):
        for j, obj in enumerate(objs):
            for i, m in enumerate(methods):
                ax.scatter(1000 * obj["methods"][m][metric], j + (i - 1) * .16, s=40, marker=markers[i],
                           color=colors[i], zorder=3)
        ax.set_title(title, fontsize=10, loc="left", weight="bold")
        ax.set_xlabel("Mean absolute error × 1,000", fontsize=9)
        ax.set_xlim(left=0)
        ax.set_ylim(len(objs)-.55, -.45)
        ax.set_yticks(range(len(objs)), [o["category"].capitalize() for o in objs])
        ax.tick_params(labelsize=9, length=0)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.grid(axis="x", color="#dfe8e7", linewidth=.7)
    handles = [Line2D([], [], linestyle="none", marker=marker, color=color, label=LABELS[m])
               for m, color, marker in zip(methods, colors, markers)]
    fig.legend(handles=handles, loc="outside lower center", frameon=False, ncols=3, fontsize=8.5)
    fig.savefig(path, dpi=185)
    plt.close(fig)


def write_report(summary, run, output, path):
    rel = lambda p: Path(os.path.relpath(p, path.parent)).as_posix()
    audit = read(run / "audit.json")
    protocol = read(run / "protocol.json")
    rows = summary["methods"]
    lines = ["# Fast SDF queries on three new ShapeNet objects", "",
        "We selected a new bowl, mug and bathtub by a fixed source ordering and fitted one network per object, method and seed. All 27 fits used scaled Huber distance loss. The MLP, distance-modulated softmax MoE and finite-kernel MoE used identical samples and training budgets. Common queries come from the four-part training mixture. Broader near-surface queries use Gaussian noise at scale 0.05.", "",
        "| Deployed field | Common MAE | Broad MAE | CPU ms / 1,024 | Build ms | Offset sign accuracy | Topology / 9 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for m, x in rows.items():
        lines.append(f"| {LABELS[m]} | {x['mae']:.6f} | {x['broad_mae']:.6f} | {x['query_ms']:.3f} | {x['build_ms']:.3f} | {100*x['offset_sign']:.2f}% | {x['topology_matches']} |")
    lines += ["", "Seeds are averaged within each object, and each object receives equal weight. Topology requires the source watertightness, component count and Euler characteristic at 128³. The sign score is balanced accuracy at the ±0.003 surface offsets.", "",
              "| Candidate against baseline | Common MAE change | Broad MAE change | Query speedup | Lower object means | Lower seed pairs |",
              "|---|---:|---:|---:|---:|---:|"]
    for a, b in PAIRS:
        c = summary["comparisons"][a + "_vs_" + b]
        lines.append(f"| {LABELS[a]} vs {LABELS[b]} | {c['mae_change_pct']:+.2f}% | {c['broad_mae_change_pct']:+.2f}% | {c['query_speedup']:.2f}× | {c['lower_error_objects']}/3 | {c['lower_error_seed_pairs']}/9 |")
    result = "met" if summary["kernel_lower_mae_than_mlp_and_faster_than_softmax"] else "did not meet"
    lines += ["", f"The finite-kernel field {result} the prespecified joint criterion of lower common MAE than the MLP and lower query latency than softmax. Positive changes in the table mean higher error. A speedup above one means the candidate takes less time.", "",
        f"![Errors for each object and method under both query profiles]({rel(output/'quality-by-object.png')})", "",
        "| Object and source ID | Eligible rank | Method | Common MAE | Broad MAE | CPU ms / 1,024 | Topology / 3 |",
        "|---|---:|---|---:|---:|---:|---:|"]
    for obj in summary["objects"]:
        for m, x in obj["methods"].items():
            label, oid = obj["category"], obj["model_id"]
            lines.append(f"| {label} ({oid}) | {protocol['geometry'][label]['selection_rank']} | {LABELS[m]} | {x['mae']:.6f} | {x['broad_mae']:.6f} | {x['query_ms']:.3f} | {x['topology_matches']} |")
    k = rows["kernel"]
    pooled = summary["two_revised_loss_shapenet_cohorts"]["learned_vs_mlp"]
    lines += ["", f"For context, pooling these objects and the previous three ShapeNet objects fitted under the same scaled Huber loss gives six distinct objects, each weighted equally. The distance-modulated MoE changes MAE by {pooled['mae_change_pct']:+.2f}% on common queries and {pooled['broad_mae_change_pct']:+.2f}% on broad queries against the MLP. The finite-kernel model was tested under the revised loss in the present cohort.", "",
        "## Timing and verification", "",
        f"Measurements use a single CPU thread, batches of 1,024 shared shuffled points, seven interleaved timing rounds and 20 calls per round after warmup. Each fit contributes its median. The finite-kernel field uses its exact algebraic snapshot at arbitrary coordinates. Its explicit dense reference took {k['explicit_dense_ms']:.3f} ms per batch. Building the full snapshot took {k['build_ms']:.3f} ms and the deployed tensors occupied {int(k['deployed_tensor_bytes']):,} bytes, including the shared networks. Query timing excludes model loading and surface extraction. The two other fields run directly after loading.", "",
        f"Independent replay checked {audit['replayed_weights']} validation-selected checkpoints and {audit['reloaded_meshes']} extracted surfaces. All {audit['kernel_weights_verified']} kernel checkpoints were checked on both complete test profiles. Maximum absolute differences were {audit['max_abs_dense_vs_deployed_error']:.2g} in float32 field values and {audit['max_abs_float64_gradient_error']:.2g} in float64 spatial gradients on fixed probes. Test coordinates were disjoint from training and validation coordinates.", ""]
    kernel_soft = summary["comparisons"]["kernel_vs_learned"]
    kernel_mlp = summary["comparisons"]["kernel_vs_mlp"]
    q = read(run / "measurements.json")["query_audits"]
    sign_count = sum(p["ray_sign_disagreements"] for o in q.values() for p in o["profiles"].values())
    lines.append(f"Every source triangle was checked at {audit['exhaustive_test_distances']:,} test coordinates. With these independent unsigned distances and the original signs, the kernel common-MAE changes were {kernel_soft['exhaustive_mae_change_pct']:+.2f}% against softmax and {kernel_mlp['exhaustive_mae_change_pct']:+.2f}% against the MLP. There were {sign_count} containment-sign disagreements in the 384 fixed probes.")
    if sign_count:
        lines += ["", f"Using solid-angle winding signs on objects with a detected discrepancy, the kernel-versus-softmax common and broad changes were {kernel_soft['winding_mae_change_pct']:+.2f}% and {kernel_soft['winding_broad_mae_change_pct']:+.2f}%. Against the MLP these were {kernel_mlp['winding_mae_change_pct']:+.2f}% and {kernel_mlp['winding_broad_mae_change_pct']:+.2f}%."]
    lines += ["", "This cohort measures interpolation on separately fitted ShapeNet instances. The three categories and the closed-mesh eligibility screen limit extension to other objects.", "",
        f"[Frozen plan]({rel(PLAN)}) · [Selection and training protocol]({rel(run/'protocol.json')}) · [Measurements for every fit]({rel(run/'measurements.json')}) · [Independent verification]({rel(run/'audit.json')})", "",
        "## Reproduction", "",
        "From the project root, the following commands repeat the study in new directories. Official source retrieval uses the approved ShapeNet login and a Python environment with huggingface_hub and fsspec. The training and analysis commands use the pinned project dependencies.", "",
        "```bash", "python runs/shapenet-extension/fetch_models.py --policy runs/shapenet-kernel-round/plan.json --mesh-python .venv/bin/python --out data/raw/kernel-replay",
        "python runs/shapenet-kernel-round/train_study.py --inputs data/raw/kernel-replay --out runs/kernel-replay",
        "python runs/shapenet-kernel-round/evaluate_study.py --run runs/kernel-replay",
        "python runs/shapenet-kernel-round/verify_study.py --run runs/kernel-replay",
        "python runs/shapenet-kernel-round/summarize_study.py --run runs/kernel-replay --out runs/kernel-replay --report runs/kernel-replay/REPORT.md", "```", ""]
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--out", type=Path, help="Directory for the rebuilt table and figure")
    parser.add_argument("--report", type=Path, default=HERE / "REPORT.md")
    args = parser.parse_args()
    run = args.run.resolve()
    output = (args.out or run).resolve()
    output.mkdir(parents=True, exist_ok=True)
    data = summarize(run)
    save(output / "comparison.json", data)
    figure(data, output / "quality-by-object.png")
    write_report(data, run, output, args.report.resolve())
