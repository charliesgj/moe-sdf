"""Test a curvature-dependent Gaussian patch radius on two new spherical shells."""
import json
from pathlib import Path
import runpy
import sys

import numpy as np
from scipy.special import softmax
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from sdf_project.journal import record, sha256

step9 = runpy.run_path(str(OUT.parent / "thin-gate-step9/run.py"))


def evaluate(x, directions, radius, thickness, mode, plan):
    radii = np.repeat([radius, radius - thickness], len(directions))
    normal = min(plan["normal_max"], plan["normal_cap_ratio"] * thickness)
    tangent = plan["tangent_max"]
    if mode == "thickness-isotropic":
        tangent = normal
    elif mode == "curvature-support":
        # Principal curvature magnitude on each sphere is 1/r. The permitted
        # quadratic tangent-plane deviation at one bandwidth is eta * thickness.
        tangent = np.minimum(tangent, np.sqrt(2 * plan["curvature_allowance_fraction"] * thickness * radii))
    fields, exact, mass = [], [], []
    for start in range(0, len(x), 512):
        q = x[start:start + 512]
        r2 = (q*q).sum(1, keepdims=True)
        dot = np.einsum("bi,ji->bj", q, directions)
        tangent2 = np.maximum(r2 - dot*dot, 0.)
        offsets = np.column_stack([dot - radius, radius - thickness - dot])
        penalty = np.column_stack([tangent2, tangent2]) / tangent**2 + (offsets / normal)**2
        weights = softmax(-.5 * penalty, axis=1)
        outer_mass = weights[:, :len(directions)].sum(1)
        r = np.sqrt(r2[:, 0])
        fields.append((weights * offsets).sum(1))
        exact.append(outer_mass * (r - radius) + (1 - outer_mass) * (radius - thickness - r))
        mass.append(outer_mass)
    return np.concatenate(fields), np.concatenate(exact), np.concatenate(mass)


def main():
    torch.set_num_threads(1)
    plan = json.loads((OUT / "plan.json").read_text())
    if (OUT / "results.json").exists():
        raise SystemExit("Curvature results already exist")
    record("Curvature support experiment started", "D046: Fixed experts and shared new shell queries. Compare curvature and thickness support against wide-tangent and narrow-isotropic controls at two radii.", {"plan_sha256": sha256(OUT / "plan.json")}, OUT)
    rows = []
    for radius in plan["radii"]:
        for t in plan["thicknesses"]:
            for count in plan["anchors"]:
                for seed in plan["geometry_seeds"]:
                    anchors, normals, d = step9["shell_anchors"](t, count, seed, radius)
                    ray = step9["directions"](plan["rays"], seed + 8000)
                    rng = np.random.default_rng(seed + 9000)
                    probes = step9["uniform_directions"](plan["probe_directions"], rng)
                    radii = np.unique(np.r_[np.linspace(.015, 1, 257),
                                            np.linspace(max(.015, radius-3*t), radius+2*t, 513)])
                    profile = (ray[:, None] * radii[None, :, None]).reshape(-1, 3)
                    boundaries = np.concatenate([radius * probes, (radius - t) * probes])
                    outward = np.concatenate([probes, -probes])
                    offsets = np.concatenate([boundaries+.1*t*outward, boundaries-.1*t*outward])
                    truth = abs(np.linalg.norm(offsets, axis=1) - (radius - t/2)) - t/2
                    x = np.concatenate([profile, boundaries, offsets])
                    start = len(profile)
                    stop = start + len(boundaries)
                    for mode in plan["methods"]:
                        planes, exact, masses = evaluate(x, d, radius, t, mode, plan)
                        middle = start + len(probes)
                        wrong = float(.5*((1-masses[start:middle]).mean() + masses[middle:stop].mean()))
                        np.testing.assert_allclose(np.abs(exact[start:stop]).mean()/t, wrong, atol=1e-12)
                        if mode != "curvature-support":
                            name = "thickness-anisotropic" if mode == "thickness-wide" else "thickness-isotropic"
                            gate = step9["gate_for"](anchors, normals, t, name)
                            check = step9["evaluate"](gate, offsets[:64], radius, t)
                            np.testing.assert_allclose(check["tangent-plane"], planes[stop:stop+64], atol=1e-11)
                        for kind, field in [("tangent", planes), ("exact", exact)]:
                            roots = [step9["roots"](radii, f) for f in field[:start].reshape(len(ray), -1)]
                            passed = [len(rr)==2 and max(abs(rr[0]-radius+t), abs(rr[1]-radius),
                                      abs(rr[1]-rr[0]-t)) <= .05*t for rr in roots]
                            values = field[stop:]
                            sign = .5*((values[truth > 0] > 0).mean() + (values[truth < 0] < 0).mean())
                            rows.append({"radius": radius, "thickness": t, "anchors": count, "seed": seed,
                                         "method": mode, "expert": kind, "recovered_rays": int(sum(passed)),
                                         "all_rays_pass": bool(all(passed)), "balanced_sign": float(sign),
                                         "wrong_sheet_weight": wrong, "roots": roots})
    (OUT / "results.json").write_text(json.dumps(rows, separators=(",", ":"), allow_nan=False) + "\n")
    summary = {}
    for radius in plan["radii"]:
        group = {}
        for kind in ("tangent", "exact"):
            group[kind] = {}
            for method in plan["methods"]:
                cells = [r for r in rows if (r["radius"], r["expert"], r["method"]) == (radius, kind, method)]
                group[kind][method] = {"cases": len(cells), "passes": sum(r["all_rays_pass"] for r in cells),
                        "rays": sum(r["recovered_rays"] for r in cells),
                        "balanced_sign": float(np.mean([r["balanced_sign"] for r in cells])),
                        "wrong_sheet_weight": float(np.mean([r["wrong_sheet_weight"] for r in cells]))}
        summary[str(radius)] = group
    advances = all(g["tangent"]["curvature-support"]["passes"] > g["tangent"]["thickness-isotropic"]["passes"]
                   and g["tangent"]["curvature-support"]["balanced_sign"] >= g["tangent"]["thickness-isotropic"]["balanced_sign"]
                   for g in summary.values())
    result = {"by_radius": summary, "advance_to_real_mesh": advances, "fields": len(rows)}
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    record("Curvature support experiment completed", f"{len(rows)} analytic fields. Advance criterion met: {advances}.",
           {"summary_sha256": sha256(OUT / "summary.json")}, OUT)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
