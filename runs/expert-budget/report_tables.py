"""Refresh or check the budget tables embedded in the main report."""

import argparse
from pathlib import Path
import re

from train import HERE, ROOT, read


def tables(summary):
    rows = [
        "| Model | Parameters | Common MAE | Broad MAE | Sign accuracy | Topology / 9 | ms / 1,024 |",
        "|:--------------|---------:|---------:|--------:|---------:|--------:|---------:|",
    ]
    for model, arm in summary["arms"].items():
        m = arm["macro"]
        rows.append(
            f"| {model} | {arm['parameters']:,} | {m['common_mae']:.6f} | {m['broad_mae']:.6f} | "
            f"{m['offset_sign']:.1%} | {arm['topology_matches']} | {m['query_ms']:.3f} |"
        )
    object_names = {"40311": "Cuff", "1536353": "Bicycle fitting", "472082": "Locomotive part"}
    effects = [
        "| Shape or comparison | K = 8 | K = 16 | K = 32 |",
        "|:-------------------------|---------:|---------:|---------:|",
    ]
    contrasts = list(summary["fps_vs_random"].items())
    for obj, label in object_names.items():
        changes = [
            100
            * (
                summary["arms"][f"FPS K={k}"]["by_object"][obj]["common_mae"]
                / summary["arms"][f"Random K={k}"]["by_object"][obj]["common_mae"]
                - 1
            )
            for k, _ in contrasts
        ]
        effects.append("| " + label + " | " + " | ".join(f"{x:+.2f}%" for x in changes) + " |")
    for label, metric in (
        ("Equal-object common MAE", "common_mae"),
        ("Equal-object coverage p95", "coverage_p95"),
    ):
        effects.append(
            "| "
            + label
            + " | "
            + " | ".join(f"{v['fps_change_pct'][metric]:+.2f}%" for _, v in contrasts)
            + " |"
        )
    effects.append(
        "| FPS lower common MAE | "
        + " | ".join(f"{v['fps_lower']['common_mae']}/{v['pairs']}" for _, v in contrasts)
        + " |"
    )
    return {"arms": "\n".join(rows), "effects": "\n".join(effects)}


def sync(text, summary):
    for label, replacement in tables(summary).items():
        pattern = rf"(<!-- budget-{label}-start -->\n).*?(\n<!-- budget-{label}-end -->)"
        text, count = re.subn(
            pattern, lambda m: m[1] + "\n" + replacement + "\n" + m[2], text, flags=re.S
        )
        if count != 1:
            raise ValueError(f"Expected exactly one {label} table in the report")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=HERE / "summary.json")
    parser.add_argument("--report", type=Path, default=ROOT / "SUBMISSION_REPORT.md")
    parser.add_argument("--check", action="store_true", help="Fail if the report would change")
    args = parser.parse_args()
    before = args.report.read_text(encoding="utf-8")
    after = sync(before, read(args.summary))
    if args.check:
        if after != before:
            raise ValueError("Published budget tables disagree with the measurement summary")
    else:
        args.report.write_text(after, encoding="utf-8")
