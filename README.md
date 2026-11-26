# Mixture-of-Experts Signed Distance Fields

The report covers nine individually fitted Thingi10K objects and twelve ShapeNetCore v2 objects. The first three cohorts cover both datasets. A fourth ShapeNet cohort directly compares the global MLP, the distance-modulated MoE and the finite-kernel MoE with K-independent queries. [PDF report](outputs/moe-sdf-report.pdf) · [Markdown report](SUBMISSION_REPORT.md)

For a first run, use the Python 3.12 setup under [Export one reconstruction](#export-one-reconstruction). The included Thingi10K example, unit tests and saved experiment summaries run offline once the dependencies are installed. Each teammate who trains on ShapeNet obtains the original meshes through their own approved account. [Project milestones](PROJECT_LOG.md) · [ShapeNet setup](SHAPENET_ACCESS.md)

## Experimental results

The first replication completed all 36 fits. On the common query mixture the learned-distance MoE had 1.38% lower MAE than the global MLP on the new Thingi10K objects and 1.67% higher MAE on the new ShapeNet objects. Across the first six objects in each dataset the MoE had 2.82% and 4.10% lower MAE, respectively. Both methods matched source topology indicators in 9/18 Thingi10K and 12/18 ShapeNet fits. [Per-object and cohort results](runs/object-replication/cohorts.json)

On the third cohort of three objects per dataset, we trained both models with both squared and scaled Huber distance losses at three seeds, giving 72 fits. Under the same revised loss, the MoE reduced common MAE by 13.85% on Thingi10K and 11.27% on ShapeNet. With identical 128³ spatial tables, both methods took about 0.014 ms per 1,024 queries. [Distance-loss study and reproduction](runs/distance-fit-round/REPORT.md) · [All 72 measurements](runs/distance-fit-comparison/measurements.json)

The fourth cohort uses three fresh ShapeNet instances, three seeds and the same revised loss in all 27 fits. The finite-kernel MoE queried 4.08 times as fast as the distance-modulated MoE, with 40.96% higher common MAE. At nearly the same latency as the MLP, the finite-kernel model had 22.21% higher common MAE. Across the six ShapeNet objects fitted with the revised loss, the distance-modulated MoE had 12.35% lower common MAE and 2.80% higher broad MAE than the MLP. [Quality and query cost by model and object](runs/shapenet-kernel-round/REPORT.md) · [All 27 measurements](runs/shapenet-kernel-comparison/measurements.json)

With the dependencies installed as described below, rebuild the two most recent studies offline from the packaged measurements in fresh directories.

```bash
cp -R runs/distance-fit-comparison runs/distance-fit-summary-replay
python runs/distance-fit-round/summarize_round.py --run runs/distance-fit-summary-replay --report runs/distance-fit-summary-replay/REPORT.md
python runs/shapenet-kernel-round/summarize_study.py --out runs/kernel-summary-replay --report runs/kernel-summary-replay/REPORT.md
```

## Export one reconstruction

From the unpacked directory, use Python 3.12. The pinned dependencies reproduce the tested CPU environment on Apple Silicon.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tested.txt
python -m sdf_project.reconstruct --checkpoint runs/method-comparison-step7/1536353/learned/checkpoint.pt --out examples/fitting.ply
```

This extracts the validation-selected learned-distance model for the bicycle fitting on a 128³ grid. Open `examples/fitting.ply` in a mesh viewer. The expected mesh is watertight, with one connected component and Euler characteristic -2. It is in normalized coordinates. Pick a new output filename for another export.

## Reproduce the comparisons

The [45-cell frozen registry](runs/multiseed-step8/selected_frozen.json) lists the selected checkpoints and mesh hashes. The archive contains all 45 selected weights. The [main results](MULTISEED_STEP8_REPORT.md) include the independent-query measurements and eight portable figures. The [paired development table](runs/anchors-step10/cells.csv) records the additional nine random-anchor fits and their matched FPS references.

To rerun the nine random-anchor trainings and compare them against the shipped FPS checkpoints, use a fresh directory under the project. The runner uses the archived source recorded by the original training manifests. The evaluator samples fresh development data deterministically from the seeds fixed in the plan. The reference inputs include the FPS histories, meshes, and resolved training configurations.

```bash
python runs/anchors-step10/train_pairs.py --out runs/anchor-replay
python runs/anchors-step10/evaluate_pairs.py --out runs/anchor-replay
python -m unittest discover -s tests -q
```

The [ShapeNet reproduction instructions](SHAPENET_ACCESS.md) cover approved source retrieval, geometry checks, training and independent replay. The [per-fit measurements](runs/shapenet-comparison/summary.json) and [verification record](runs/shapenet-comparison/audit.json) can be read offline. ShapeNet geometry, samples and model weights are kept in the local research workspace.

Per-object records under `data/raw/subset-step5` give the Thingi10K identifiers, authors, licenses, source URLs and revision. The generated surfaces and Figure 1 use normalized copies of those shapes.

## Reproduce the six-object replication

The [frozen plan](runs/object-extension/plan.json) defines the candidate order, geometry checks, metrics and data seeds. The [input manifest](data/raw/object-extension/manifest.json) identifies all six meshes at pinned official revisions. The [cohort comparison](runs/object-replication/cohorts.json) gives per-object, original, replication and cumulative results. Negative percentage changes denote lower MoE error.

Use the approved Hugging Face login described in the ShapeNet instructions and the Python environment above. Run these commands from the project root. The fetchers record source hashes and geometry-based rejections. The training runner freezes all 36 checkpoints before generating test points.

```bash
python runs/object-extension/fetch_thingi.py --out data/raw/round-replay/thingi
python runs/shapenet-extension/fetch_models.py --policy runs/object-extension/plan.json --mesh-python .venv/bin/python --out data/raw/round-replay/shape
python runs/object-extension/study.py train --inputs data/raw/round-replay --out runs/round-replay --workers 6
python runs/object-extension/study.py audit --inputs data/raw/round-replay --out runs/round-replay
python runs/object-extension/summarize.py --run runs/round-replay --out runs/round-replay/cohorts.json --figure runs/round-replay/cohort-gains.png
python runs/object-extension/check_mug_signs.py --run runs/round-replay --out runs/round-replay/mug-sign-sensitivity.json
```

The new Thingi10K files are the Mini Cooper chassis (#129916, apdesigns, CC Attribution), the integral cookie cutter (#95497, mrbenbritton, CC Attribution), and the forward blower fan (#276935, Benjamin, GNU GPL), as credited in the pinned dataset. The three new ShapeNet categories are mug, can and bathtub. The archive carries measurements and retrieval information for these six objects. Original inputs and all 36 fitted weights are kept locally. [Thingi10K source records](data/raw/object-extension/thingi/manifest.json) · [ShapeNet source records](data/raw/object-extension/shape/manifest.json)

To check the cache derivation in the report using the included nine trained kernel checkpoints, run `python runs/object-extension/check_formula.py --out formula-check.json`.

## Build the submission

From the repository root, rebuild the portable ZIP and verify it from a fresh extraction.

```bash
python submission/package.py
python submission/verify.py --out outputs/recheck.json
```

To update the PDF after editing `SUBMISSION_REPORT.md`, install ReportLab in the project environment and run `python submission/render_report.py` before packaging. Keep newly downloaded meshes and locally generated training outputs in the ignored directories. The repository includes the public Thingi10K examples used by the tests and the reproducible comparisons. [Original verification receipt](runs/shapenet-kernel-comparison/submission-verification.json)
