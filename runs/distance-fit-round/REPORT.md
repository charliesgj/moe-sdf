# Improving signed-distance fits on new objects

We fitted six previously unused objects under four conditions with three optimizer seeds each. The 72 fits compare the same two architectures with the original squared distance loss and a scaled Huber loss. Every comparison below gives each object equal weight.

The prespecified direct-query criterion was met on Thingi10K and ShapeNet. It requires lower MoE common-query MAE than its original loss and than the equally treated MLP, with at least two of three object means favoring the revised MoE in each dataset.

| Dataset | Revised vs original MoE | Revised MoE vs revised MLP | Objects favoring revised MoE | Paired seeds favoring revised MoE | Grid MAE, revised MoE vs MLP |
|---|---:|---:|---:|---:|---:|
| Thingi10K | -32.09% | -13.85% | 3/3 | 8/9 | -12.99% |
| ShapeNet | -37.60% | -11.27% | 3/3 | 6/9 | -11.98% |

Negative changes indicate lower error. On the same objects, changing the MLP loss changed its common MAE by -29.53% on Thingi10K and -37.09% on ShapeNet.

Under the original squared loss, MoE versus MLP common MAE was -10.60% on Thingi10K and -10.53% on ShapeNet. These matched controls show how much of the architecture difference was already present on this cohort. On broad-near queries the revised MoE versus the equally revised MLP was -4.47% on Thingi10K and +5.34% on ShapeNet.

![Per-object changes in common distance error](../distance-fit-comparison/paired-errors.png)

Circles compare the two fits of the MoE. Diamonds compare the two architectures trained with the same revised loss. Each marker averages three fixed seeds.

## Four matched conditions

| Dataset | Model and distance loss | Common MAE | Broad-near MAE | Grid common MAE | Topology matches / 9 |
|---|---|---:|---:|---:|---:|
| Thingi10K | MLP, squared | 0.004789 | 0.004746 | 0.004818 | 6 |
| Thingi10K | MLP, scaled Huber | 0.003375 | 0.003583 | 0.003404 | 7 |
| Thingi10K | MoE, squared | 0.004281 | 0.004359 | 0.004343 | 9 |
| Thingi10K | MoE, scaled Huber | 0.002907 | 0.003423 | 0.002961 | 9 |
| ShapeNet | MLP, squared | 0.004887 | 0.004705 | 0.004912 | 6 |
| ShapeNet | MLP, scaled Huber | 0.003075 | 0.003031 | 0.003108 | 6 |
| ShapeNet | MoE, squared | 0.004372 | 0.004445 | 0.004344 | 6 |
| ShapeNet | MoE, scaled Huber | 0.002728 | 0.003193 | 0.002736 | 6 |

Topology requires matching watertightness, component count and Euler characteristic on the 128³ extraction.

For an interpolation reference, we filled the grid vertices needed by the same queries with distances from the source triangles. The resulting common MAE was 0.000274 on Thingi10K and 0.000146 on ShapeNet. This reference requires the source geometry.

To see where the loss acts, we also measured MoE error on the uniform quarter and the three near-surface quarters separately. Balanced sign accuracy gives equal weight to inside and outside recall on the paired 0.003 normal offsets.

| Dataset | Change in uniform MAE | Change in near-surface MAE | Offset sign, original MoE | Offset sign, revised MoE |
|---|---:|---:|---:|---:|
| Thingi10K | -31.93% | -32.18% | 75.52% | 84.97% |
| ShapeNet | -33.92% | -39.23% | 73.58% | 84.99% |

## Fixed-object query cost

Both models use the same float32 trilinear lookup on a 128³ grid in the normalized cube. Each field occupies 8 MiB. Timings are single-thread CPU medians for batches of 1,024 points, averaged over seeds and objects. Grid construction is measured separately.

| Dataset | Model with revised loss | Direct, ms / 1,024 | Grid, ms / 1,024 | Build, seconds |
|---|---|---:|---:|---:|
| Thingi10K | MLP | 0.796 | 0.0144 | 1.74 |
| Thingi10K | MoE | 3.242 | 0.0146 | 6.43 |
| ShapeNet | MLP | 0.782 | 0.0142 | 1.55 |
| ShapeNet | MoE | 3.192 | 0.0144 | 6.02 |

## Protocol and verification

The intervention changes only the loss on signed-distance residuals. The revised term is 0.1 × SmoothL1 with a transition at 0.003, the normal-offset distance in the training mixture. Its outer slope matches the squared-loss slope at an absolute error of 0.05. The Eikonal, surface and normal losses, model widths, anchors, optimizer and validation selection are fixed. The MLP has 20,296 parameters and the learned-distance MoE has 20,385.

We continued the historical Thingi10K face strata and selected fresh bowl, mug and bathtub instances by a fixed hash ordering at the approved ShapeNet revision. Each object has 32,768 training queries, 4,096 validation queries and 8,192 surface samples. Both architectures saw the same training points and 12,000 Adam steps. All weights were frozen before drawing the 4,096 common and 4,096 broad-near test queries per object. The experiment measures fresh queries on individually fitted objects.

The independent audit replayed 72 checkpoints and validation selections, reloaded 72 extracted meshes and checked 768 triangle-distance magnitudes. It independently reconstructed trilinear predictions at the eight surrounding grid vertices for every common query. The maximum difference from the deployment lookup was 2.4e-07.

Ray-based containment agreed with the primary sign labels at all 768 audited points.

During the probe audit, two distances for Thingi10K #40171 exceeded the original tolerance. We retained all primary labels and recomputed the unsigned minimum over every source triangle at all 49,152 common and broad-near points. Across the full test set 17 differences exceeded the original tolerance, with maximum absolute difference 5.88e-06. The library can select a neighboring face by its normal when squared distances are within 1e-8. There were 0 flagged differences outside this tie rule and float32 storage precision.

Keeping each original sign and rescoring the same predictions with exhaustive magnitudes gave revised MoE versus revised MLP changes of -13.85% on Thingi10K and -11.27% on ShapeNet. [Magnitude sensitivity](../distance-fit-comparison/magnitude-sensitivity.json)

[Frozen plan](plan.json) · [Input selection and protocol](../distance-fit-comparison/protocol.json) · [All measurements](../distance-fit-comparison/measurements.json) · [Per-object effects](../distance-fit-comparison/comparison.json) · [Independent verification](../distance-fit-comparison/audit.json)

## Reproduce

From the project root, use the project environment and an approved ShapeNet login. These commands use fresh replay directories.

```bash
python runs/object-extension/fetch_thingi.py --policy runs/distance-fit-round/plan.json --out data/raw/distance-fit-replay/thingi
python runs/shapenet-extension/fetch_models.py --policy runs/distance-fit-round/plan.json --mesh-python .venv/bin/python --out data/raw/distance-fit-replay/shape
python runs/distance-fit-round/train_round.py --inputs data/raw/distance-fit-replay --out runs/distance-fit-replay
python runs/distance-fit-round/evaluate_round.py --run runs/distance-fit-replay
python runs/distance-fit-round/verify_round.py --run runs/distance-fit-replay
python runs/distance-fit-round/summarize_round.py --run runs/distance-fit-replay --report runs/distance-fit-replay/REPORT.md
```
