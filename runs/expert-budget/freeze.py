"""Export a compact, relocatable snapshot of all selected weights and validation traces."""

import argparse
import csv
import math
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from train import HERE, ROOT, digest, matrix, read, save


def cell_key(row):
    return row["object"], row["seed"], row["sampler"], row["k"]


def check_validation_trace(points, row, steps):
    if [s for s, _ in points] != list(range(100, steps + 1, 100)):
        raise ValueError(f"Incomplete validation trace for {cell_key(row)}")
    if any(not math.isfinite(loss) or loss < 0 for _, loss in points):
        raise ValueError(f"Invalid validation MSE for {cell_key(row)}")
    loss, step = min((loss, step) for step, loss in points)
    if (step, loss) != (row["selected_step"], row["validation_mse"]):
        raise ValueError(f"Selection disagrees with the validation minimum for {cell_key(row)}")


def verify_snapshot(snapshot, plan):
    rows = read(snapshot / "selected.json")
    if Counter(map(cell_key, rows)) != Counter(matrix(plan)):
        raise ValueError("Incorrect frozen study matrix")
    traces = read(snapshot / "validation.json")
    if set(traces) != {r["path"] for r in rows}:
        raise ValueError("Incorrect validation trace inventory")
    for row in rows:
        if digest(snapshot / row["path"]) != row["sha256"]:
            raise ValueError(f"Checkpoint changed for {cell_key(row)}")
        check_validation_trace(traces[row["path"]], row, plan["steps"])
    for path, expected in read(snapshot / "training-identity.json").items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Training source differs from its recorded version: {path}")
    return rows


def freeze(work, target):
    plan = read(HERE / "plan.json")
    records = read(work / "selected.json")
    if target.exists():
        raise FileExistsError(target)
    if Counter(map(cell_key, records)) != Counter(matrix(plan)):
        raise ValueError("Training must finish for every planned cell before freezing")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        snapshot = Path(tmp) / "checkpoints"
        snapshot.mkdir()
        traces = {}
        for row in records:
            relative = Path(row["path"])
            dest = snapshot / relative
            dest.parent.mkdir()
            shutil.copyfile(work / relative, dest)
            # Keep the original weight bytes. A trainer's output path stored in
            # checkpoint metadata is provenance only; replay resolves the registry.
            command = row["command"]
            command[command.index("--out") + 1] = (
                Path("work/expert-budget") / relative.parent
            ).as_posix()
            with (work / relative.parent / "history.csv").open(newline="") as handle:
                trace = [
                    [int(r["step"]), float(r["validation_sdf_mse"])]
                    for r in csv.DictReader(handle)
                    if r["validation_sdf_mse"]
                ]
            traces[relative.as_posix()] = trace
        save(snapshot / "validation.json", traces)
        save(snapshot / "selected.json", records)
        shutil.copyfile(work / "training-identity.json", snapshot / "training-identity.json")
        verify_snapshot(snapshot, plan)
        snapshot.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "checkpoints")
    args = parser.parse_args()
    freeze(args.work, args.out)
