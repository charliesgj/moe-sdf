"""Small append-only project log and exact per-operation provenance."""
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shlex
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def record(title, summary, details=None, out=None):
    """Log failures as well as successes. Raw details live with the operation."""
    timestamp = datetime.now(ZoneInfo("Asia/Hong_Kong")).isoformat(timespec="seconds")
    sources = sorted((ROOT / "sdf_project").glob("*.py"))
    sources += sorted(ROOT.glob("requirements*.txt"))
    packages = {}
    for name in ["torch", "numpy", "matplotlib", "trimesh", "scipy", "rtree", "scikit-image"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    entry = {"timestamp": timestamp, "title": title, "summary": summary,
             "command": shlex.join(getattr(sys, "orig_argv", [sys.executable, *sys.argv])),
             "cwd": str(Path.cwd()), "python": platform.python_version(),
             "installed_packages": packages,
             "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in sources},
             "details": details or {}}
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "events.jsonl").open("a") as handle:
            handle.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
        manifest = out / "run_manifest.json"
        if not manifest.exists():
            manifest.write_text(json.dumps(entry, indent=2, default=str) + "\n")
    with (ROOT / "PROJECT_LOG.md").open("a") as handle:
        handle.write(f"\n## {timestamp} — {title}\n\n{summary}\n")
        if out is not None:
            try:
                label = str(out.resolve().relative_to(ROOT))
            except ValueError:
                label = str(out.resolve())
            handle.write(f"\nExact settings/command: `{label}/events.jsonl`. "
                         f"Source hashes: `{label}/run_manifest.json`.\n")
    return entry
