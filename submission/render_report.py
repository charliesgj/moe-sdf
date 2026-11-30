"""Build the editable submission LaTeX from Markdown and compile it to PDF."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "submission/sources"


def build_inputs(root, pdf):
    markdown = root / "SUBMISSION_REPORT.md"
    figures = re.findall(r"^!\[[^\]]*\]\(([^)]+)\)", markdown.read_text(encoding="utf-8"), re.M)
    names = [
        "SUBMISSION_REPORT.md",
        "submission/render_report.py",
        "submission/sources/template.tex",
        "submission/sources/report.tex",
        *figures,
    ]
    return {
        "source_sha256": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names
        },
        "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
    }


def check_build(pdf, root=ROOT):
    recorded = json.loads((root / "submission/sources/report-build.json").read_text(encoding="utf-8"))
    if build_inputs(root, pdf) != recorded:
        raise ValueError(
            "Report, figures, LaTeX source or PDF changed after compilation. Rebuild the report."
        )


def main(out=ROOT / "outputs/moe-sdf-report.pdf"):
    out = out.resolve()
    build = out.parent / "build"
    build.mkdir(parents=True, exist_ok=True)
    source = SOURCES / "report.tex"
    converted = subprocess.run(
        [
            "pandoc",
            "SUBMISSION_REPORT.md",
            "--from=markdown-implicit_figures",
            "--to=latex",
            "--wrap=none",
            "--template",
            str(SOURCES / "template.tex"),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    # Local document links are relative to outputs/, the PDF's distribution path.
    latex = re.sub(r"\\href\{(?!https?://)([^}]+)\}", r"\\href{../\1}", converted.stdout)
    source.write_text(latex, encoding="utf-8")
    subprocess.run(
        [
            "latexmk",
            "-pdf",
            "-interaction=nonstopmode",
            "-halt-on-error",
            f"-outdir={build}",
            str(source),
        ],
        cwd=ROOT,
        check=True,
    )
    shutil.copyfile(build / "report.pdf", out)
    (SOURCES / "report-build.json").write_text(
        json.dumps(build_inputs(ROOT, out), indent=2) + "\n", encoding="utf-8"
    )
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/moe-sdf-report.pdf")
    parser.add_argument(
        "--check", action="store_true", help="Check the PDF against its build inputs without LaTeX"
    )
    args = parser.parse_args()
    if args.check:
        check_build(args.out)
    else:
        main(args.out)
