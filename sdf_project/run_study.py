"""Run a frozen prepared-mesh/model/seed matrix with resumable progress records."""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from zoneinfo import ZoneInfo

from .journal import ROOT, record, sha256
from .study import build_summary


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def source_hashes():
    files = sorted((ROOT / "sdf_project").glob("*.py")) + sorted(ROOT.glob("requirements*.txt"))
    return {str(path.relative_to(ROOT)): sha256(path) for path in files}


def validate_plan(plan):
    if not plan.get("objects") or not plan.get("models") or not plan.get("seeds"):
        raise ValueError("Plan needs objects, models and seeds")
    for axis, key in ((plan["objects"], "object_id"), (plan["models"], "name")):
        names = [str(item[key]) for item in axis]
        if len(set(names)) != len(names) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in names):
            raise ValueError("Object/model names must be unique safe path components")
    if len(set(plan["seeds"])) != len(plan["seeds"]) or any(not isinstance(seed, int) or seed < 0 for seed in plan["seeds"]):
        raise ValueError("Seeds must be unique nonnegative integers")
    if plan["steps"] < 1 or plan["evaluation_samples"] < 1 or plan["grid_resolution"] < 16:
        raise ValueError("Invalid step/evaluation counts")
    if any(plan[key] < 1 for key in ("threads", "experts", "batch_size", "grad_batch_size", "validation_every",
                                   "query_width", "attention_dim", "kernel_features", "residual_features")):
        raise ValueError("Study counts must be positive")
    if plan["loss_weights"].get("sdf") != 1 or any(not math.isfinite(value) or value < 0
                                                   for value in plan["loss_weights"].values()):
        raise ValueError("Use the supported unit SDF coefficient and finite nonnegative losses")
    for model in plan["models"]:
        if model["model"] not in {"baseline", "moe", "attention", "kernel"} or min(model["width"], model["depth"]) < 1:
            raise ValueError("Invalid model architecture")
        if model["model"] == "attention" and model.get("attention_mode") not in {"content", "fixed", "learned"}:
            raise ValueError("Attention study models need an explicit supported mode")
    for item in plan["objects"]:
        if not isinstance(item["euler_number"], int) or not item.get("data") or not item.get("samples_sha256"):
            raise ValueError("Objects require prepared data provenance and Euler characteristic")


def training_command(plan, item, model, seed, directory):
    command = [sys.executable, "-u", "-m", "sdf_project.train", "--model", model["model"],
               "--data", str(item["data"]), "--out", str(directory), "--seed", str(seed),
               "--width", str(model["width"]), "--depth", str(model["depth"])]
    values = {"steps": plan["steps"], "threads": plan["threads"], "device": plan["device"],
              "experts": plan["experts"], "anchors": plan["anchors"],
              "batch-size": plan["batch_size"], "grad-batch-size": plan["grad_batch_size"],
              "lr": plan["lr"], "validation-every": plan["validation_every"],
              "lambda-eik": plan["loss_weights"]["eikonal"],
              "lambda-surface": plan["loss_weights"]["surface"],
              "lambda-normal": plan["loss_weights"]["normal"],
              "query-width": plan["query_width"], "attention-dim": plan["attention_dim"],
              "attention-temperature": plan["attention_temperature"], "sigma": plan["initial_sigma"],
              "kernel-features": plan["kernel_features"], "residual-features": plan["residual_features"],
              "feature-floor": plan["feature_floor"]}
    if model["model"] == "attention":
        values["attention-mode"] = model["attention_mode"]
    for flag, value in values.items():
        command.extend(["--" + flag, str(value)])
    return command


def evaluation_command(plan, directory):
    return [sys.executable, "-u", "-m", "sdf_project.evaluate", "--checkpoint",
            str(directory / "checkpoint.pt"), "--samples", str(plan["evaluation_samples"]),
            "--grid-resolution", str(plan["grid_resolution"]), "--threads", str(plan["threads"]),
            "--kernel-inference", "cached"]


def read_result(job, item, model):
    directory = Path(job["out"])
    config = json.loads((directory / "config.json").read_text())
    assert config["model"] == model["model"] and config["seed"] == job["seed"]
    assert config["width"] == model["width"] and config["depth"] == model["depth"]
    assert config["samples_sha256"] == item["samples_sha256"]
    for key, filename in (("checkpoint_sha256", "checkpoint.pt"), ("metrics_sha256", "metrics.json")):
        if key in job:
            assert job[key] == sha256(directory / filename), "Completed run was modified"
    metrics = json.loads((directory / "metrics.json").read_text())
    assert metrics["prepared_samples_sha256"] == item["samples_sha256"]
    training = json.loads((directory / "training_summary.json").read_text())
    metrics["training_seconds"] = training["seconds"]
    return {"object_id": item["object_id"], "family": model["name"], "seed": job["seed"],
            "status": "complete", "metrics": metrics, "out": str(directory)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if Path.cwd() != ROOT:
        parser.error("Run from the primary project root")
    plan = json.loads(args.plan.read_text())
    validate_plan(plan)
    identity = {"plan_sha256": sha256(args.plan), "source_sha256": source_hashes()}
    root = args.out.resolve()
    if root.exists():
        if not args.resume:
            parser.error("Study output exists; use a new directory or --resume")
        if json.loads((root / "identity.json").read_text()) != identity:
            parser.error("Plan/source changed; preserve this study and use a fresh output root")
        previous = json.loads((root / "status.json").read_text())
        if previous.get("state") == "running" and previous.get("pid") != os.getpid():
            try:
                os.kill(previous["pid"], 0)
            except ProcessLookupError:
                pass
            else:
                parser.error("The recorded study runner is still active")
        jobs = json.loads((root / "jobs.json").read_text())
    else:
        root.mkdir(parents=True)
        write_json(root / "identity.json", identity)
        write_json(root / "plan.json", plan)
        jobs = [{"object_id": item["object_id"], "family": model["name"], "seed": seed,
                 "out": str(root / str(item["object_id"]) / f"{model['name']}-s{seed}"), "status": "pending"}
                for item in plan["objects"] for seed in plan["seeds"] for model in plan["models"]]
        write_json(root / "jobs.json", jobs)
    objects = {str(item["object_id"]): item for item in plan["objects"]}
    models = {item["name"]: item for item in plan["models"]}
    rows = []

    def progress(current=None, state="running"):
        summary = build_summary(rows, plan["objects"], plan["seeds"], list(models))
        write_json(root / "summary.json", summary)
        write_json(root / "jobs.json", jobs)
        write_json(root / "status.json", {"state": state, "pid": os.getpid(), "current": current,
            "updated": datetime.now(ZoneInfo("Asia/Hong_Kong")).isoformat(timespec="seconds"),
            **{key: summary[key] for key in ("planned", "completed", "failed", "pending")}})
        return summary

    record("Subset study started", f"{len(jobs)} fixed-budget trials; sequential CPU execution; "
           "no outcome-based replacements. Failures remain in denominators.", {"plan": plan, "identity": identity}, root)
    progress()
    for index, job in enumerate(jobs):
        item, model = objects[str(job["object_id"])], models[job["family"]]
        if job["status"] == "complete":
            rows.append(read_result(job, item, model))
            continue
        if job["status"] == "failed":
            rows.append({**job, "metrics": {}})
            continue
        if source_hashes() != identity["source_sha256"]:
            raise RuntimeError("Source changed during the study; remaining jobs were not started")
        directory = Path(job["out"])
        print(f"[{index+1}/{len(jobs)}] {job['object_id']} {job['family']} seed={job['seed']}", flush=True)
        try:
            trained = (directory / "checkpoint.pt").exists() and (directory / "training_summary.json").exists()
            if directory.exists() and any(directory.iterdir()) and not trained:
                previous_out = str(directory)
                suffix = 2
                while directory.with_name(directory.name + f"-attempt{suffix}").exists():
                    suffix += 1
                directory = directory.with_name(directory.name + f"-attempt{suffix}")
                job.setdefault("interrupted_outputs_preserved", []).append(previous_out)
                job["out"] = str(directory)
            for phase in (("evaluate",) if trained else ("train", "evaluate")):
                job["status"] = "running_" + phase
                progress({key: job[key] for key in ("object_id", "family", "seed", "status")})
                command = training_command(plan, item, model, job["seed"], directory) if phase == "train" else evaluation_command(plan, directory)
                result = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                logs = root / "logs"
                logs.mkdir(exist_ok=True)
                label = f"{job['object_id']}-{job['family']}-s{job['seed']}-{phase}"
                attempt = len(job.get("commands", [])) + 1
                log = logs / f"{label}-command{attempt}.txt"
                log.write_text(result.stdout)
                job.setdefault("commands", []).append({"argv": command, "returncode": result.returncode,
                                                         "output": str(log.relative_to(root))})
                if result.returncode:
                    raise RuntimeError(f"{phase} exited {result.returncode}; see {log}")
            row = read_result(job, item, model)
            job["status"] = "complete"
            job["checkpoint_sha256"] = sha256(directory / "checkpoint.pt")
            job["metrics_sha256"] = sha256(directory / "metrics.json")
            rows.append(row)
            print(f"  completed; near MAE={row['metrics']['near_sdf_mae']:.7f}; "
                  f"Euler={row['metrics'].get('reconstruction_euler_number')}", flush=True)
        except Exception as exc:
            job["status"], job["error"] = "failed", repr(exc)
            rows.append({**job, "metrics": {}})
            record("Subset trial failed", f"{job['object_id']} {job['family']} seed={job['seed']}: {exc}", job, root)
            print(f"  failed: {exc}", flush=True)
        progress()
    summary = progress(state="complete" if all(job["status"] == "complete" for job in jobs) else "complete_with_failures")
    record("Subset study execution completed", f"Completed {summary['completed']}/{summary['planned']}; "
           f"execution failures={summary['failed']}. Geometry failures are reported separately; "
           "headline macro metrics require the full object/seed matrix.", {"summary": "summary.json"}, root)
    if summary["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
