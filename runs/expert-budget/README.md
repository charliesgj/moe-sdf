# Expert budget and anchor selection

This study fits 54 learned-distance mixtures and nine global MLP controls to the same three previously studied Thingi10K meshes. The primary question is how a fixed-depth, fixed-width expert architecture responds to the choice of 8, 16 or 32 anchors. Each model sees the same number of training updates. Increasing the number of experts increases the number of learned parameters. [Study protocol](plan.json)

## Read the results

[Measurements for every fit](measurements.json) · [Object means, seed spread and matched differences](summary.json) · [Accuracy, coverage and cost figure](tradeoffs.png) · [Selected weights and commands](checkpoints/selected.json) · [Validation traces](checkpoints/validation.json)

Each of the nine object/seed combinations has one MLP and six MoE fits. Uniform sampling without replacement and farthest-point sampling (FPS) draw from the same 4,096 training candidates. Within each sampling method the 8 anchors are a prefix of the 16 and the 32. The three objects are the cuff from the Parametric Pirate Hook (#40311), the bicycle fitting (#1536353) and the locomotive part (#472082). The study adds three new evaluation draws per shape and reuses training shapes from the earlier anchor analysis.

The runner freezes all 63 validation-selected weights before generating test queries. For each object, all seven configurations and all three optimizer seeds share 4,096 common queries, 4,096 broader near-surface queries and 8,192 coverage probes. The four entries of `common_group_mae` are uniform cube, Gaussian perturbations with standard deviations 0.003 and 0.01, and paired normal offsets of 0.003, in order. The balanced sign score averages sensitivity on negative and positive offset labels with equal weights. At resolution 128, a topology match requires agreement with the source in watertightness, connected-component count and Euler characteristic.

The reported MAEs are in normalized object units. Each object receives equal weight after averaging its three seeds. Differences between FPS and random use the same object, seed and expert budget. The nine paired outcomes describe three meshes. Seed and object standard deviations in the summary are separate descriptive statistics. Fit duration is elapsed wall time during concurrent CPU training. Inference times were measured serially on one thread on an Apple M3 Max after training. Each cell stores seven timed round means and their median in milliseconds per 1,024 queries.

## Repeat the measurements

Run the following from the project root after installing the scientific dependencies. The first command reloads all 63 shipped checkpoints, checks their validation minima, regenerates both query profiles and all 63 extracted topology signatures, and compares the numerical results to the stored table. Timing is specific to the machine that collected it. The second command recomputes the summary and plot from the stored timings and measures of accuracy.

```sh
python runs/expert-budget/evaluate.py --work runs/expert-budget/checkpoints --verify runs/expert-budget/measurements.json --receipt budget-replay.json
python runs/expert-budget/summarize.py --out budget-summary.json --figure budget-tradeoffs.png
```

To benchmark inference on another machine, use a new output filename. Keep the machine free of other compute-intensive jobs while timing.

```sh
python runs/expert-budget/evaluate.py --work runs/expert-budget/checkpoints --out budget-measurements-local.json
```

To repeat training, use a fresh work directory. Training is independent per object, model and seed. The local study used five concurrent workers with a single CPU thread per model. One worker is sufficient for a smaller machine. If training is interrupted, completed cells in the same directory are checked and reused. Move a partially written cell directory aside before retrying the same training command.

```sh
python runs/expert-budget/train.py --work work/budget-repeat --workers 1
python runs/expert-budget/freeze.py --work work/budget-repeat --out work/budget-repeat-frozen
python runs/expert-budget/evaluate.py --work work/budget-repeat-frozen --out work/budget-repeat-measurements.json
python runs/expert-budget/summarize.py --measurements work/budget-repeat-measurements.json --out work/budget-repeat-summary.json
```

An independent implementation evaluates the saved parameters in float64 NumPy, regenerates the probes, computes distances against every source triangle and tests signs by solid-angle winding. It also checks the paired rankings and the medians of the recorded timing rounds. The main verifier separately re-extracts the meshes. [Independent check for all 63 fits](independent-check.json)

```sh
python runs/expert-budget/independent.py --out local-independent-check.json
```

The frozen registry holds relative paths. The trainer's original output directory can appear in descriptive checkpoint metadata. Model loading uses the registry and packaged mesh identifiers. [Training source digests](checkpoints/training-identity.json)
