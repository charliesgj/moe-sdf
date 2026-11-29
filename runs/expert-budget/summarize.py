"""Summarize complete matched cells, with equal weights for the three objects."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

from train import HERE, digest, matrix, read, save

METRICS = ("common_mae", "broad_mae", "offset_sign", "coverage_p95", "query_ms", "seconds")


def key(row):
    return row["object"], row["seed"], row["sampler"], row["k"]


def name(sampler, k):
    return "MLP" if k == 0 else f"{sampler.upper() if sampler == 'fps' else 'Random'} K={k}"


def summarize(plan, cells):
    expected = Counter(matrix(plan))
    if Counter(map(key, cells)) != expected:
        raise ValueError("Missing, duplicate, or unexpected study cells")
    objects = list(plan["objects"])
    seeds = plan["seeds"]
    lookup = {key(row): row for row in cells}
    arms, comparisons, pairs = {}, {}, []
    for sampler, k in [("mlp", 0)] + [(s, k) for k in plan["budgets"] for s in plan["samplers"]]:
        arm = name(sampler, k)
        arms[arm] = stats = {"by_object": {}}
        for obj in objects:
            rows = [lookup[obj, seed, sampler, k] for seed in seeds]
            per_object = {m: mean(r[m] for r in rows) for m in METRICS if k or m != "coverage_p95"}
            per_object.update(
                common_seed_sd=stdev(r["common_mae"] for r in rows),
                common_seed_range=[
                    min(r["common_mae"] for r in rows),
                    max(r["common_mae"] for r in rows),
                ],
                topology_matches=sum(r["topology_match"] for r in rows),
            )
            stats["by_object"][obj] = per_object
        values = list(stats["by_object"].values())
        stats["macro"] = {m: mean(r[m] for r in values) for m in METRICS if m in values[0]}
        stats["common_object_sd"] = stdev(r["common_mae"] for r in values)
        stats["topology_matches"] = sum(r["topology_matches"] for r in values)
        params = {r["parameters"] for r in cells if r["sampler"] == sampler and r["k"] == k}
        if len(params) != 1:
            raise ValueError(f"Inconsistent model size for {arm}")
        stats["parameters"] = params.pop()
        if k:
            mlp = arms["MLP"]["macro"]
            stats["common_change_vs_mlp_pct"] = 100 * (
                stats["macro"]["common_mae"] / mlp["common_mae"] - 1
            )
            stats["broad_change_vs_mlp_pct"] = 100 * (
                stats["macro"]["broad_mae"] / mlp["broad_mae"] - 1
            )
    for k in plan["budgets"]:
        paired = []
        for obj in objects:
            for seed in seeds:
                fps, random = (lookup[obj, seed, s, k] for s in ("fps", "random"))
                paired.append(
                    dict(
                        object=obj,
                        seed=seed,
                        k=k,
                        **{
                            f"fps_minus_random_{m}": fps[m] - random[m]
                            for m in ("common_mae", "broad_mae", "coverage_p95", "offset_sign")
                        },
                    )
                )
        pairs.extend(paired)
        fps, random = (arms[name(s, k)]["macro"] for s in ("fps", "random"))
        comparisons[str(k)] = {
            "pairs": len(paired),
            "fps_change_pct": {
                m: 100 * (fps[m] / random[m] - 1) for m in ("common_mae", "broad_mae", "coverage_p95")
            },
            "fps_lower": {
                m: sum(r[f"fps_minus_random_{m}"] < 0 for r in paired)
                for m in ("common_mae", "broad_mae", "coverage_p95")
            },
            "leave_one_object_out_common_change_pct": {
                omit: 100
                * (
                    mean(
                        arms[name("fps", k)]["by_object"][o]["common_mae"] for o in objects if o != omit
                    )
                    / mean(
                        arms[name("random", k)]["by_object"][o]["common_mae"]
                        for o in objects
                        if o != omit
                    )
                    - 1
                )
                for omit in objects
            },
            "by_object_common_delta": {
                obj: mean(r["fps_minus_random_common_mae"] for r in paired if r["object"] == obj)
                for obj in objects
            },
        }
    validation_boundary = {
        "at_final_validation": sum(r["selected_step"] == plan["steps"] for r in cells),
        "in_last_tenth_inclusive": sum(r["selected_step"] >= 0.9 * plan["steps"] for r in cells),
        "selected_step_range": [
            min(r["selected_step"] for r in cells),
            max(r["selected_step"] for r in cells),
        ],
    }
    return dict(
        validation_selection=validation_boundary,
        cells=len(cells),
        independent_objects=len(objects),
        seeds_per_object=len(seeds),
        arms=arms,
        fps_vs_random=comparisons,
        paired_deltas=pairs,
    )


def figure(result, plan, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(11.1, 3.35), sharey=True, layout="constrained")
    arms = result["arms"]
    k_values = plan["budgets"]
    for method, color, marker in (("random", "#ab5230", "o"), ("fps", "#176e70", "s")):
        metrics = [arms[name(method, k)]["macro"] for k in k_values]
        error = [1000 * m["common_mae"] for m in metrics]
        for ax, x, y in zip(
            axs,
            (k_values, [m["coverage_p95"] for m in metrics], [m["query_ms"] for m in metrics]),
            (error, error, error),
            strict=True,
        ):
            ax.plot(
                x,
                y,
                marker=marker,
                color=color,
                lw=1.8,
                ms=6,
                label="FPS" if method == "fps" else "Random",
            )
        for ax, field in zip(axs[1:], ("coverage_p95", "query_ms"), strict=True):
            for idx, k in enumerate(k_values):
                ax.annotate(
                    str(k),
                    (metrics[idx][field], error[idx]),
                    xytext=(5, -12 if method == "fps" else 6),
                    textcoords="offset points",
                    color=color,
                    fontsize=8,
                )
    base = arms["MLP"]["macro"]
    axs[0].axhline(1000 * base["common_mae"], color="#566471", ls="--", lw=1, label="Global MLP")
    axs[2].scatter(base["query_ms"], 1000 * base["common_mae"], color="#566471", marker="D", zorder=4)
    axs[2].annotate("MLP",(base["query_ms"],1000*base["common_mae"]),xytext=(6,6),
                    textcoords="offset points",color="#566471",fontsize=8)
    axs[0].set_xticks(k_values)
    axs[0].legend(frameon=False, fontsize=8)
    for ax, title, xlabel in zip(
        axs,
        ("Expert budget", "Anchor coverage", "Inference cost"),
        ("Number of experts", "95th percentile distance", "CPU ms per 1,024 queries"),
        strict=True,
    ):
        ax.set(title=title, xlabel=xlabel)
        ax.grid(axis="y", color="#dce4e3", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=0.15, y=0.18)
    axs[0].set_ylabel("Common MAE × 1,000")
    fig.savefig(out, dpi=190, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, default=HERE / "measurements.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    measured = read(args.measurements)
    if measured["plan_sha256"] != digest(HERE / "plan.json"):
        raise ValueError("Measurements refer to a different plan")
    plan = read(HERE / "plan.json")
    result = summarize(plan, measured["cells"])
    result["measurements_sha256"] = digest(args.measurements)
    save(args.out, result)
    if args.figure:
        figure(result, plan, args.figure)


if __name__ == "__main__":
    main()
