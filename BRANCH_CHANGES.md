# Changes since the original handoff

This branch extends the team's original MoE signed distance field project with a 63-fit Thingi10K experiment and a verifier that can replay the submission from a fresh checkout. The original snapshot is pinned below so both versions can be read side by side. [Original snapshot at e415363](https://github.com/charliesgj/moe-sdf/tree/e415363dbb000e10cbf79225abbdb1afb5f73092) · [Original report](https://github.com/charliesgj/moe-sdf/blob/e415363dbb000e10cbf79225abbdb1afb5f73092/outputs/moe-sdf-report.pdf) · [Revised report](outputs/moe-sdf-report.pdf)

| Area | Original handoff | This branch |
| --- | --- | --- |
| Anchor selection | Nine matched random-versus-FPS comparisons at 16 experts | 54 new mixture fits at 8, 16 and 32 experts, plus nine global MLP controls |
| Reproducing results | Frozen weights and measurement tables for the original comparisons | Replays the original 45 fields and the new 63 fits. An independent float64 implementation checks the new results against triangle-distance and winding-number labels. |
| Mesh verification | Required identical bytes for a regenerated mesh | Requires exact hashes for shipped files. A regenerated mesh must match oriented triangle connectivity and topology, with maximum vertex displacement bounded by 0.01 grid cells. |
| Report and tests | Eight-page report and 62 tests | Eleven-page report, editable LaTeX, 90 tests, and receipts identifying which checks ran on the recipient's machine |

## What the experiment found

On the three studied shapes, farthest-point sampling (FPS) lowered common-query mean absolute error relative to random anchors by **9.38% at 8 experts, 9.23% at 16, and 2.24% at 32**. At 16 experts it won eight of nine matched object/seed pairs. Against the nearly equal-size global MLP, the 16-expert FPS model lowered common-query error by 14.54%, had 5.73% higher error on broader near-surface queries, and took 4.19 times as long per query batch on the test Mac. Pages 9–10 of the report give the per-object results and the accuracy–cost tradeoff. [Study protocol and results](runs/expert-budget/README.md) · [Comparison figure](runs/expert-budget/tradeoffs.png)

## Reproduce the submitted package

From the repository root, use a Python 3.12 virtual environment and run the following. The first script builds the ZIP from the versioned sources, PDF, data and weights. The second extracts it to a temporary directory, replays the available studies, runs the tests and writes a new receipt.

```sh
python -m pip install -r requirements-tested.txt
python submission/package.py
python submission/verify.py --archive outputs/moe-sdf-submission.zip --out outputs/local-verification.json
```

The verified archive contains 398 files, including 117 distinct fitted checkpoints. Its SHA-256 is `469f5dc37aa5556123c7e4b47d0b983ef62ee4d7f9dedbba43cd900ba976c7df`. Fresh extractions passed under Python 3.12.6 and 3.13.9 on Apple Silicon macOS. For 153 other historical fits, the package includes measurement records and audit evidence. Replaying those fits from weights requires additional artifacts. [Python 3.12 receipt](submission/evidence/verification-py312.json) · [Python 3.13 receipt](submission/evidence/verification-py313.json)
