"""Summarize paired distance-loss results with equal weight per object."""
import argparse
from pathlib import Path
from statistics import fmean

from train_round import DEFAULT_RUN, HERE, PLAN, read
from fetch_models import save
from sdf_project.journal import sha256

ARMS = {"mlp_mse":("mlp","mse"),"mlp_huber":("mlp","scaled-huber"),
        "moe_mse":("learned","mse"),"moe_huber":("learned","scaled-huber")}
NAMES = {"mlp_mse":"MLP, squared","mlp_huber":"MLP, scaled Huber",
         "moe_mse":"MoE, squared","moe_huber":"MoE, scaled Huber"}
METRICS = ("mae","broad_mae","grid_mae","direct_ms","grid_ms","build_seconds","sign_accuracy","offset_sign")


def change(candidate, control):
    return 100*(candidate/control-1)


def aggregate_cells(rows):
    result = {k:fmean(r[k] for r in rows) for k in METRICS}
    for alt, primary in (("winding_mae","mae"),("winding_grid_mae","grid_mae"),("winding_broad_mae","broad_mae")):
        result[alt] = fmean(r.get(alt,r[primary]) for r in rows)
    result["group_mae"] = [fmean(v) for v in zip(*(r["group_mae"] for r in rows),strict=True)]
    result["topology_matches"] = sum(r["topology_match"] for r in rows)
    return result


def effects(arms, metric):
    score = {a:x[metric] for a,x in arms.items()}
    return {"loss_change_moe":change(score["moe_huber"],score["moe_mse"]),
            "loss_change_mlp":change(score["mlp_huber"],score["mlp_mse"]),
            "legacy_moe_vs_mlp":change(score["moe_mse"],score["mlp_mse"]),
            "candidate_moe_vs_mlp":change(score["moe_huber"],score["mlp_huber"]),
            "candidate_moe_vs_original_mlp":change(score["moe_huber"],score["mlp_mse"])}


def summarize(run):
    raw, audit = read(run/"measurements.json"),read(run/"audit.json")
    assert raw["completed"] == audit["replayed_weights"] == read(PLAN)["fits"]["expected_cells"]
    assert audit["measurements_sha256"] == sha256(run/"measurements.json")
    magnitude = read(run/"magnitude-sensitivity.json")
    assert audit["magnitude_sensitivity_sha256"] == sha256(run/"magnitude-sensitivity.json")
    assert magnitude["measurements_sha256"] == audit["measurements_sha256"]
    objects = []
    for oid in dict.fromkeys(row["model_id"] for row in raw["results"]):
        cells = [r for r in raw["results"] if r["model_id"]==oid]
        arms, fits = {}, {}
        for a,pair in ARMS.items():
            selected = sorted((r for r in cells if (r["method"],r["distance_loss"])==pair),key=lambda r:r["seed"])
            assert [r["seed"] for r in selected] == [0,1,2]
            arms[a],fits[a] = aggregate_cells(selected),selected
        item = {"model_id":oid, "object":cells[0]["category"], "dataset":cells[0]["dataset"], "arms":arms}
        for metric in ("mae","grid_mae"):
            item[metric] = effects(arms,metric)
            item[metric]["candidate_lower_seed_pairs"] = sum(a[metric]<b[metric] for a,b in zip(fits["moe_huber"],fits["mlp_huber"],strict=True))
        objects.append(item)
    datasets = {}
    for dataset in dict.fromkeys(o["dataset"] for o in objects):
        subset = [o for o in objects if o["dataset"]==dataset]
        assert len(subset) == 3
        means = {}
        for a in ARMS:
            rows = [o["arms"][a] for o in subset]
            means[a] = {k:fmean(r[k] for r in rows) for k in (*METRICS,"winding_mae","winding_grid_mae","winding_broad_mae")}
            means[a]["group_mae"] = [fmean(v) for v in zip(*(r["group_mae"] for r in rows),strict=True)]
            means[a]["topology_matches"] = sum(r["topology_matches"] for r in rows)
        summary = {"arms":means, "mesh_grid_reference_mae":fmean(raw["query_audits"][o["model_id"]]["mesh_grid_common_mae"] for o in subset)}
        for metric in ("mae","grid_mae","broad_mae","winding_mae","winding_grid_mae","winding_broad_mae"):
            summary[metric] = effects(means,metric)
        for metric in ("mae","grid_mae"):
            row = summary[metric]
            row["candidate_lower_objects"] = sum(o[metric]["candidate_moe_vs_mlp"]<0 for o in subset)
            row["candidate_lower_seed_pairs"] = sum(o[metric]["candidate_lower_seed_pairs"] for o in subset)
        m = summary["mae"]
        summary["stable_direct_gain"] = m["loss_change_moe"]<0 and m["candidate_moe_vs_mlp"]<0 and m["candidate_lower_objects"]>=2
        summary["candidate_grid_latency_ratio"] = means["moe_huber"]["grid_ms"]/means["mlp_huber"]["grid_ms"]
        exact_objects = []
        for obj in subset:
            row = {}
            for a,pair in ARMS.items():
                exact_fits = [r for r in magnitude["results"] if r["model_id"]==obj["model_id"] and (r["method"],r["distance_loss"])==pair]
                assert len(exact_fits)==3
                row[a] = {k:fmean(r[k] for r in exact_fits) for k in ("mae","broad_mae","grid_mae")}
            exact_objects.append(row)
        exact_means = {a:{k:fmean(o[a][k] for o in exact_objects) for k in ("mae","broad_mae","grid_mae")} for a in ARMS}
        exact_effects = {k:effects(exact_means,k) for k in ("mae","broad_mae","grid_mae")}
        e = exact_effects["mae"]
        e["candidate_lower_objects"] = sum(o["moe_huber"]["mae"]<o["mlp_huber"]["mae"] for o in exact_objects)
        exact_effects["stable_direct_gain"] = e["loss_change_moe"]<0 and e["candidate_moe_vs_mlp"]<0 and e["candidate_lower_objects"]>=2
        summary["exhaustive_magnitudes"] = exact_effects
        datasets[dataset] = summary
    return {"plan_sha256":sha256(PLAN), "audit_sha256":sha256(run/"audit.json"), "completed":raw["completed"],
            "datasets":datasets, "objects":objects, "stable_direct_gain_on_both":all(v["stable_direct_gain"] for v in datasets.values())}


def figure(report, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig,ax=plt.subplots(figsize=(8.2,3.35))
    objs=report["objects"]
    labels=[o["object"] if o["dataset"]=="Thingi10K" else "ShapeNet "+o["object"] for o in objs]
    for dy,key,color,marker,label in (
        (-.13,"loss_change_moe","#376481","o","New loss vs old loss, same MoE"),
        (.13,"candidate_moe_vs_mlp","#b75329","D","MoE vs MLP, both with new loss")):
        ax.scatter([o["mae"][key] for o in objs],[i+dy for i in range(len(objs))],s=37,c=color,marker=marker,label=label,zorder=3)
    ax.axvline(0,color="#455253",lw=1)
    ax.axhline(2.5,color="#cccccc",lw=.75)
    ax.set(yticks=range(len(objs)),yticklabels=labels,ylim=(len(objs)-.5,-.5),xlabel="Change in common-query MAE (%)")
    ax.grid(axis="x",color="#d9dddd",linewidth=.7)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(length=0,labelsize=9)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.02),ncol=2,frameon=False,fontsize=8.6)
    fig.subplots_adjust(left=.23,right=.97,top=.82,bottom=.18)
    fig.savefig(path,dpi=190,facecolor="white")
    plt.close(fig)


def write_report(report,run,path):
    import os
    rel = lambda path_to_link: Path(os.path.relpath(path_to_link,path.parent)).as_posix()
    datasets, objects = report["datasets"],report["objects"]
    raw, audit = read(run/"measurements.json"),read(run/"audit.json")
    outcome = [d for d,v in datasets.items() if v["stable_direct_gain"]]
    lines = ["# Improving signed-distance fits on new objects","",
        "We fitted six previously unused objects under four conditions with three optimizer seeds each. The 72 fits compare the same two architectures with the original squared distance loss and a scaled Huber loss. Every comparison below gives each object equal weight.",
        "", "The prespecified direct-query criterion was met on "+(" and ".join(outcome) if outcome else "neither dataset")+
        ". It requires lower MoE common-query MAE than its original loss and than the equally treated MLP, with at least two of three object means favoring the revised MoE in each dataset.",
        "", "| Dataset | Revised vs original MoE | Revised MoE vs revised MLP | Objects favoring revised MoE | Paired seeds favoring revised MoE | Grid MAE, revised MoE vs MLP |",
        "|---|---:|---:|---:|---:|---:|"]
    for d,v in datasets.items():
        m,g=v["mae"],v["grid_mae"]
        lines.append(f"| {d} | {m['loss_change_moe']:+.2f}% | {m['candidate_moe_vs_mlp']:+.2f}% | {m['candidate_lower_objects']}/3 | {m['candidate_lower_seed_pairs']}/9 | {g['candidate_moe_vs_mlp']:+.2f}% |")
    lines.extend(["","Negative changes indicate lower error. On the same objects, changing the MLP loss changed its common MAE by "+
           " and ".join(f"{v['mae']['loss_change_mlp']:+.2f}% on {d}" for d,v in datasets.items())+".",
           "","Under the original squared loss, MoE versus MLP common MAE was "+
           " and ".join(f"{v['mae']['legacy_moe_vs_mlp']:+.2f}% on {d}" for d,v in datasets.items())+
           ". These matched controls show how much of the architecture difference was already present on this cohort. On broad-near queries the revised MoE versus the equally revised MLP was "+
           " and ".join(f"{v['broad_mae']['candidate_moe_vs_mlp']:+.2f}% on {d}" for d,v in datasets.items())+".",
           "",f"![Per-object changes in common distance error]({rel(run/'paired-errors.png')})","",
           "Circles compare the two fits of the MoE. Diamonds compare the two architectures trained with the same revised loss. Each marker averages three fixed seeds.",
           "", "## Four matched conditions","",
           "| Dataset | Model and distance loss | Common MAE | Broad-near MAE | Grid common MAE | Topology matches / 9 |",
           "|---|---|---:|---:|---:|---:|"])
    for d,v in datasets.items():
        for a,label in NAMES.items():
            m=v["arms"][a]
            lines.append(f"| {d} | {label} | {m['mae']:.6f} | {m['broad_mae']:.6f} | {m['grid_mae']:.6f} | {m['topology_matches']} |")
    lines.extend(["","Topology requires matching watertightness, component count and Euler characteristic on the 128³ extraction.",
        "","For an interpolation reference, we filled the grid vertices needed by the same queries with distances from the source triangles. The resulting common MAE was "+
        " and ".join(f"{v['mesh_grid_reference_mae']:.6f} on {d}" for d,v in datasets.items())+". This reference requires the source geometry.",
        "","To see where the loss acts, we also measured MoE error on the uniform quarter and the three near-surface quarters separately. Balanced sign accuracy gives equal weight to inside and outside recall on the paired 0.003 normal offsets.",
        "", "| Dataset | Change in uniform MAE | Change in near-surface MAE | Offset sign, original MoE | Offset sign, revised MoE |",
        "|---|---:|---:|---:|---:|"])
    for d,v in datasets.items():
        old,new = v["arms"]["moe_mse"],v["arms"]["moe_huber"]
        lines.append(f"| {d} | {change(new['group_mae'][0],old['group_mae'][0]):+.2f}% | {change(fmean(new['group_mae'][1:]),fmean(old['group_mae'][1:])):+.2f}% | {100*old['offset_sign']:.2f}% | {100*new['offset_sign']:.2f}% |")
    lines.extend([
        "","## Fixed-object query cost","","Both models use the same float32 trilinear lookup on a 128³ grid in the normalized cube. Each field occupies 8 MiB. Timings are single-thread CPU medians for batches of 1,024 points, averaged over seeds and objects. Grid construction is measured separately.",
        "", "| Dataset | Model with revised loss | Direct, ms / 1,024 | Grid, ms / 1,024 | Build, seconds |","|---|---|---:|---:|---:|"])
    for d,v in datasets.items():
        for a,label in (("mlp_huber","MLP"),("moe_huber","MoE")):
            m=v["arms"][a]
            lines.append(f"| {d} | {label} | {m['direct_ms']:.3f} | {m['grid_ms']:.4f} | {m['build_seconds']:.2f} |")
    lines.extend(["","## Protocol and verification","",
        "The intervention changes only the loss on signed-distance residuals. The revised term is 0.1 × SmoothL1 with a transition at 0.003, the normal-offset distance in the training mixture. Its outer slope matches the squared-loss slope at an absolute error of 0.05. The Eikonal, surface and normal losses, model widths, anchors, optimizer and validation selection are fixed. The MLP has 20,296 parameters and the learned-distance MoE has 20,385.",
        "", "We continued the historical Thingi10K face strata and selected fresh bowl, mug and bathtub instances by a fixed hash ordering at the approved ShapeNet revision. Each object has 32,768 training queries, 4,096 validation queries and 8,192 surface samples. Both architectures saw the same training points and 12,000 Adam steps. All weights were frozen before drawing the 4,096 common and 4,096 broad-near test queries per object. The experiment measures fresh queries on individually fitted objects.",
        "", f"The independent audit replayed {audit['replayed_weights']} checkpoints and validation selections, reloaded {audit['reloaded_meshes']} extracted meshes and checked {audit['distance_labels_checked']} triangle-distance magnitudes. It independently reconstructed trilinear predictions at the eight surrounding grid vertices for every common query. The maximum difference from the deployment lookup was {audit['max_abs_grid_replay_error']:.2g}."])
    flagged = [(o,raw["query_audits"][o["model_id"]]) for o in objects
               if any(v["ray_sign_disagreements"] for v in raw["query_audits"][o["model_id"]]["profiles"].values())]
    if flagged:
        for o,qa in flagged:
            v=qa["profiles"]
            lines.extend(["",f"{o['object']} had {sum(x['ray_sign_disagreements'] for x in v.values())}/128 probe disagreements between the original sign routine and ray containment. Rescoring with nonzero solid-angle winding changed {v['common']['winding_changed']}/4,096 common and {v['broad']['winding_changed']}/4,096 broad-near signs."])
        for d,v in datasets.items():
            if any(o["dataset"]==d for o,_ in flagged):
                lines.extend(["",f"Using alternate signs on the flagged objects, revised MoE versus revised MLP common MAE changed from {v['mae']['candidate_moe_vs_mlp']:+.2f}% to {v['winding_mae']['candidate_moe_vs_mlp']:+.2f}% on {d}. The primary tables retain the original labels."])
    else:
        lines.extend(["","Ray-based containment agreed with the primary sign labels at all 768 audited points."])
    magnitude_file = run/"magnitude-sensitivity.json"
    magnitude = read(magnitude_file)
    profiles = [p for o in magnitude["objects"].values() for p in o.values()]
    misses = sum(p["outside_original_tolerance"] for p in profiles)
    other = sum(p["outside_library_tie_rule"] for p in profiles)
    maximum = max(p["max_absolute_change"] for p in profiles)
    lines.extend(["",f"During the probe audit, two distances for Thingi10K #40171 exceeded the original tolerance. We retained all primary labels and recomputed the unsigned minimum over every source triangle at all {audit['exhaustive_test_distances']:,} common and broad-near points. Across the full test set {misses} differences exceeded the original tolerance, with maximum absolute difference {maximum:.3g}. The library can select a neighboring face by its normal when squared distances are within 1e-8. There were {other} flagged differences outside this tie rule and float32 storage precision.",
        "", "Keeping each original sign and rescoring the same predictions with exhaustive magnitudes gave revised MoE versus revised MLP changes of "+
        " and ".join(f"{v['exhaustive_magnitudes']['mae']['candidate_moe_vs_mlp']:+.2f}% on {d}" for d,v in datasets.items())+
        f". [Magnitude sensitivity]({rel(magnitude_file)})"])
    lines.extend(["",f"[Frozen plan]({rel(PLAN)}) · [Input selection and protocol]({rel(run/'protocol.json')}) · [All measurements]({rel(run/'measurements.json')}) · [Per-object effects]({rel(run/'comparison.json')}) · [Independent verification]({rel(run/'audit.json')})",
        "","## Reproduce","","From the project root, use the project environment and an approved ShapeNet login. These commands use fresh replay directories.",
        "","```bash",
        "python runs/object-extension/fetch_thingi.py --policy runs/distance-fit-round/plan.json --out data/raw/distance-fit-replay/thingi",
        "python runs/shapenet-extension/fetch_models.py --policy runs/distance-fit-round/plan.json --mesh-python .venv/bin/python --out data/raw/distance-fit-replay/shape",
        "python runs/distance-fit-round/train_round.py --inputs data/raw/distance-fit-replay --out runs/distance-fit-replay",
        "python runs/distance-fit-round/evaluate_round.py --run runs/distance-fit-replay",
        "python runs/distance-fit-round/verify_round.py --run runs/distance-fit-replay",
        "python runs/distance-fit-round/summarize_round.py --run runs/distance-fit-replay --report runs/distance-fit-replay/REPORT.md",
        "```",""])
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=DEFAULT_RUN)
    parser.add_argument("--report",type=Path,default=HERE/"REPORT.md")
    args = parser.parse_args()
    data = summarize(args.run)
    save(args.run/"comparison.json",data)
    figure(data,args.run/"paired-errors.png")
    write_report(data,args.run,args.report)
