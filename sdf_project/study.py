"""Complete-cell, equal-object summaries for small multi-seed SDF studies."""
import math
import statistics


METRICS = ("uniform_sdf_mae", "near_sdf_mae", "uniform_sdf_rmse", "near_sdf_rmse",
           "uniform_sign_accuracy", "near_sign_accuracy", "eikonal_abs_error_uniform",
           "surface_normal_angle_degrees_mean", "surface_abs_sdf_mean",
           "sampled_surface_chamfer_l1_mean", "forward_cpu_seconds_per_1024_queries",
           "training_seconds")


def sample_statistics(values, planned):
    present = [value for value in values if value is not None]
    if any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in present):
        raise ValueError("Study summaries require finite numeric values or explicit None")
    return {"n": len(present), "planned": planned, "complete": len(present) == planned,
            "mean": statistics.mean(present) if present else None,
            "seed_sd": statistics.stdev(present) if len(present) > 1 else None}


def build_summary(rows, objects, seeds, families):
    """Never silently average an incomplete object/seed grid into a headline result.

    Per-object sample SD describes optimizer/anchor seeds. Macro sample SD is over
    object means, a different quantity. Failed reconstruction metrics remain None;
    their topology failures remain in the planned-run denominator.
    """
    object_map = {str(item["object_id"]): item for item in objects}
    if len(object_map) != len(objects) or len(set(seeds)) != len(seeds) or len(set(families)) != len(families):
        raise ValueError("Objects, seeds, and families must be unique")
    if not objects or not seeds or not families:
        raise ValueError("Study axes must be nonempty")
    expected = {(name, family, seed) for name in object_map for family in families for seed in seeds}
    indexed = {}
    for row in rows:
        key = (str(row["object_id"]), row["family"], row["seed"])
        if key not in expected or key in indexed:
            raise ValueError("Unexpected or duplicate study cell")
        if row["status"] not in {"complete", "failed", "pending"}:
            raise ValueError("Unknown study cell status")
        if row["status"] == "complete":
            for name in ("uniform_sdf_mae", "near_sdf_mae"):
                value = row["metrics"].get(name)
                if value is None or not math.isfinite(value) or value < 0:
                    raise ValueError("Completed cells need finite nonnegative primary SDF errors")
        indexed[key] = row
    summary = {"planned": len(expected), "completed": 0, "failed": 0, "pending": 0,
               "seeds": list(seeds), "object_ids": list(object_map), "families": list(families),
               "by_object": {}, "macro": {},
               "aggregation": "equal object means; sample SD across object means; seed sample SD separately"}
    for object_id, item in object_map.items():
        summary["by_object"][object_id] = {}
        for family in families:
            cells = [indexed.get((object_id, family, seed), {"status": "pending", "seed": seed}) for seed in seeds]
            completed = [cell for cell in cells if cell["status"] == "complete"]
            failed = sum(cell["status"] == "failed" for cell in cells)
            block = {"planned": len(seeds), "completed": len(completed), "failed": failed,
                     "pending": len(seeds)-len(completed)-failed,
                     "topology_matched": sum(bool(cell["metrics"].get("reconstruction_watertight"))
                         and cell["metrics"].get("reconstruction_components") == 1
                         and cell["metrics"].get("reconstruction_euler_number") == item["euler_number"]
                         for cell in completed),
                     "metrics": {name: sample_statistics([cell["metrics"].get(name) for cell in completed], len(seeds))
                                 for name in METRICS}}
            summary["by_object"][object_id][family] = block
            for key in ("completed", "failed", "pending"):
                summary[key] += block[key]
    for family in families:
        blocks = [summary["by_object"][object_id][family] for object_id in object_map]
        macro = {key: sum(block[key] for block in blocks)
                 for key in ("planned", "completed", "failed", "pending", "topology_matched")}
        macro["metrics"] = {}
        for name in METRICS:
            values = [block["metrics"][name] for block in blocks]
            complete = all(value["complete"] for value in values)
            means = [value["mean"] for value in values if value["complete"]]
            seed_sds = [value["seed_sd"] for value in values]
            macro["metrics"][name] = {"complete": complete, "objects": len(means),
                "planned_objects": len(objects), "mean": statistics.mean(means) if complete else None,
                "between_object_sd": statistics.stdev(means) if complete and len(means) > 1 else None,
                "mean_seed_sd": statistics.mean(seed_sds) if complete and all(sd is not None for sd in seed_sds) else None}
        summary["macro"][family] = macro
    return summary
