"""Reproduce each reference training command with random anchors in a fresh directory."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from zipfile import ZipFile

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))

from sdf_project.journal import record, sha256


def read(path):
    return json.loads(path.read_text())


def training_pair(cell, output, source):
    checkpoint = ROOT / cell["checkpoint"]
    if sha256(checkpoint) != cell["sha256"]:
        raise ValueError(f"Reference checkpoint changed: {checkpoint}")
    manifest = read(checkpoint.parent / "run_manifest.json")
    for name, digest in manifest["source_sha256"].items():
        if sha256(source / name) != digest:
            raise ValueError(f"Reference training source changed: {name}")
    args = shlex.split(manifest["command"])
    if args[1:4] != ["-u", "-m", "sdf_project.train"] or args[args.index("--anchors") + 1] != "fps":
        raise ValueError(f"Unexpected reference command: {checkpoint}")
    data = read(checkpoint.parent / "config.json")
    if sha256(ROOT / data["data"] / "samples.npz") != data["samples_sha256"]:
        raise ValueError(f"Training data changed: {data['data']}")
    destination = output / cell["object_id"] / f"random-s{cell['seed']}"
    args[0] = sys.executable
    args[args.index("--anchors") + 1] = "random"
    args[args.index("--out") + 1] = str(destination.relative_to(ROOT))
    return {"object_id": cell["object_id"], "seed": cell["seed"], "fps": cell["checkpoint"],
            "fps_sha256": cell["sha256"], "fps_mesh": cell["geometry_out"] + "/selected-r128.ply",
            "fps_mesh_sha256": cell["mesh_sha256"], "data": data["data"],
            "random": str(destination.relative_to(ROOT) / "checkpoint.pt"), "command": args}


def train(pair, source):
    directory = (ROOT / pair["random"]).parent
    directory.parent.mkdir(parents=True, exist_ok=True)
    if (directory / "training_summary.json").is_file() and (directory / "checkpoint.pt").is_file():
        return
    log = directory.with_suffix(".stdout.log")
    print(f"Starting {pair['object_id']} seed {pair['seed']}", flush=True)
    # Run the verified original modules, with data and outputs relative to the unpacked project.
    env = dict(os.environ, PYTHONSAFEPATH="1", PYTHONPATH=str(source))
    with log.open("x") as stdout:
        subprocess.run(pair["command"], cwd=ROOT, env=env, stdout=stdout, stderr=subprocess.STDOUT, check=True)
    print(f"Finished {pair['object_id']} seed {pair['seed']}", flush=True)


def run_pairs(output, source):
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / "plan.json"
    if not plan_path.exists():
        plan_path.write_bytes((OUT / "plan.json").read_bytes())
    plan = read(plan_path)
    cells = [c for c in read(ROOT / plan["reference"]) if c["family"] == "learned"]
    if {(c["object_id"], c["seed"]) for c in cells} != {(o, s) for o in plan["objects"] for s in plan["seeds"]} or len(cells) != 9:
        raise ValueError("Invalid reference matrix")
    pairs = [training_pair(c, output, source) for c in cells]
    identity = {"plan_sha256": sha256(plan_path), "pairs": pairs}
    registry = output / "pairs.json"
    if registry.exists():
        previous = read(registry)
        for pair, old in zip(pairs, previous["pairs"], strict=True):
            old["command"][0] = pair["command"][0]
        if previous != identity:
            raise ValueError("Training protocol changed")
    else:
        registry.write_text(json.dumps(identity, indent=2) + "\n")
        record("Paired anchor study started", "D045: Nine frozen FPS checkpoints verified. Nine matched random-anchor trainings, 16 experts and 12000 steps each. Fresh development query seeds and paired outcomes specified before training.", {"plan_sha256": identity["plan_sha256"]}, output)
    with ThreadPoolExecutor(max_workers=3) as workers:
        list(workers.map(partial(train, source=source), pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT, help="Study directory under the project")
    output = parser.parse_args().out.resolve()
    with tempfile.TemporaryDirectory(prefix="anchor-training-source-") as directory:
        source = Path(directory)
        with ZipFile(OUT / "reference-source.zip") as archive:
            archive.extractall(source)
        (source / "PROJECT_LOG.md").symlink_to(ROOT / "PROJECT_LOG.md")
        run_pairs(output, source)


if __name__ == "__main__":
    main()
