# Mixture-of-Experts Signed Distance Fields

## Reconstruction accuracy and query cost

We fit one signed distance field (SDF) per object on nine Thingi10K and twelve ShapeNetCore v2 objects. On the first six per dataset, the distance-modulated mixture of experts (MoE) reduced common-query mean absolute error (MAE) by 2.82% and 4.10% relative to a global multilayer perceptron (MLP). The first ShapeNet replication favored the MLP. On a third cohort a revised distance loss gave 13.85% and 11.27% lower MoE error than an equally revised MLP. On three further ShapeNet objects, the finite-kernel MoE queried 4.08 times as fast as the distance-modulated MoE, with 40.96% higher common MAE.

Each expert predicts signed distance to its anchor's tangent plane plus a learned residual. The gate averages expert outputs. The learned-distance gate adds a Gaussian distance penalty to the query/key dot product before softmax. Its positive bandwidth is learned during training. The sign convention is negative inside, and distances are measured after scaling the largest half-extent of each object to 0.8.

The model computes `f(x) = sum_j a_j(x) e_j(x)`, with `e_j(x) = n_j · (x - p_j) + r_j(x - p_j)`. The weights are `softmax_j(q(x) · k_j / 4 - ||x - p_j||² / (2 sigma²))`. Here p and n are fixed anchor positions and unit normals. The residual networks, query network, keys and bandwidth are trainable. The table compares all five families on the original three Thingi10K objects.

| Thingi10K model | Common MAE | Broad-near MAE | CPU ms / 1,024 | Topology / 9 |
|---|---:|---:|---:|---:|
| Global MLP | 0.004449 | 0.004545 | 0.784 | 6 |
| Distance-only MoE | 0.004387 | 0.004935 | 3.125 | 6 |
| Content attention | 0.004924 | 0.005725 | 3.064 | 6 |
| Learned-distance attention | 0.004207 | 0.004787 | 3.221 | 6 |
| Cached finite-kernel MoE | 0.005694 | 0.005924 | 0.790 | 4 |

In the original Thingi10K cohort the learned-distance model won seven of nine object/seed pairs on common MAE. Its error on the broader near-surface distribution was 5.33% higher than the MLP's, and mean normal-angle error rose from 6.87 to 7.32 degrees. The query distribution therefore matters when choosing between these methods.

**Comparison protocol.** Five families, three objects and three fixed seeds give 45 fits. Models have 19,472 to 20,385 trainable parameters. Each used 12,000 Adam steps at 0.001 with 256 query points per batch and 64 points per gradient term. SDF, Eikonal, surface and normal losses have weights 1, 0.05, 0.1 and 0.01. The selected checkpoint minimizes validation SDF MSE. Metrics are averaged within object, then across objects. Test queries were generated after checkpoint selection. Each model fits a single development shape. [Full results and per-object variability](MULTISEED_STEP8_REPORT.md)

## What the reconstructed surfaces show

![Source and reconstructed meshes for a fitting and a thin cuff](runs/anchors-step10/reconstruction-pair.png)

**Figure 1.** Source, global MLP and learned-distance MoE at seed 1. Both models recover the fitting's two openings and round its edges. The cuff silhouettes look similar, yet the learned-distance mesh has six components and Euler characteristic -32. The source has one component and Euler characteristic 0. All components are retained.

We evaluate Marching Cubes on a 128-cubed grid in normalized coordinates. A structural match requires a watertight surface with the source component count and Euler characteristic. An exact triangle-SDF control recovers the cuff's indicators at this resolution. Across all three seeds the learned-distance model matches the other two objects, while the cuff fails in every seed.

**A controlled thin-wall experiment.** Flat parallel walls isolate interactions between the two surfaces. Capping bandwidth using the known thickness recovered both boundaries in 15/15 cases for both the proposed anisotropic gate and a matched isotropic control. On a curved shell, a tangent plane on the inner surface can pass through a query on the outer surface. A gate that only penalizes normal offset can then select the wrong sheet.

On two new shell radii we fixed the tangent-plane experts, anchors and probes, and additionally constrained tangential bandwidth using curvature. Each method saw 36 configurations and 576 sampled rays. A recovered ray needs exactly two boundaries, each location and the reconstructed thickness within 5% of the true thickness.

| Gate on new shells | Recovered rays / 576 | Cases with all 16 rays / 36 | Mean wrong-sheet weight |
|---|---:|---:|---:|
| Thickness cap, wide tangent | 0 | 0 | 30.35% |
| Thickness cap, narrow isotropic | 130 | 0 | 8.22% |
| Thickness plus curvature support | 5 | 0 | 11.51% |

The curvature rule reduced wrong-sheet mixing relative to a wide tangent patch. The narrow isotropic control recovered more rays at both radii. The candidate missed its advance criterion and remains an analytic experiment. Curvature and thickness were supplied exactly. [Protocol](runs/curvature-step11/plan.json) and [per-radius results](runs/curvature-step11/summary.json)

## Does better anchor coverage improve reconstruction?

We reused nine learned-distance FPS checkpoints and trained nine randomly anchored counterparts. Each pair used the same 4,096 candidate surface points, 16 experts, initialization seed, training queries, optimizer and validation selection. Each object supplied 4,096 fresh development queries for both methods and 8,192 independent surface probes for coverage. All nine pairs are included.

![Paired changes in anchor coverage and SDF error](runs/anchors-step10/anchor-pairs.png)

**Figure 2.** Each line connects the same object and seed. The left measure is the 95th percentile distance from a fresh surface probe to its nearest anchor. FPS reduces this distance in every pair. Its reconstruction MAE improves in seven pairs.

| Thingi10K file | Random coverage p95 | FPS coverage p95 | Random MAE | FPS MAE |
|---|---:|---:|---:|---:|
| 40311 (cuff) | 0.6657 | 0.4719 | 0.004348 | 0.004065 |
| 1536353 (fitting) | 0.3274 | 0.2394 | 0.004420 | 0.004126 |
| 472082 (locomotive part) | 0.3550 | 0.2740 | 0.004389 | 0.004347 |
| Equal-object mean | 0.4494 | 0.3285 | 0.004386 | 0.004180 |

At this budget, FPS lowered mean coverage p95 by 26.91% and common MAE by 4.70%. Balanced sign accuracy on small normal offsets increased from 73.62% to 74.72%. Both methods matched topology in 6/9 fits. FPS is a reasonable default for these shapes. The pairwise reversals show why coverage alone is insufficient to rank a fitted field. [Paired records](runs/anchors-step10/cells.csv)

## Original ShapeNetCore v2 comparison

We selected one bowl, one bottle and one loudspeaker before training and fit each from three optimizer seeds. The global MLP has 20,296 trainable parameters and the learned-distance MoE has 20,385. They share each object's queries, losses and 12,000-step budget. Each object row averages three validation-selected checkpoints per method on fresh common-mixture queries. The last column counts seeds for which the MoE achieved lower MAE.

| ShapeNet object | MLP common MAE | MoE common MAE | MoE change | Lower MAE pairs |
|---|---:|---:|---:|---:|
| Bowl | 0.006972 | 0.005553 | -20.35% | 3/3 |
| Bottle | 0.002671 | 0.002120 | -20.63% | 3/3 |
| Loudspeaker | 0.003786 | 0.004063 | +7.30% | 0/3 |
| Equal-object mean | 0.004476 | 0.003912 | -12.61% | 6/9 |

![Paired error changes for both ShapeNet query distributions](runs/shapenet-comparison/paired-errors.png)

**Figure 3.** Each marker compares the same shape and seed. Negative values mean lower error for the MoE. On all three seeds both query distributions favor the MoE on the bowl and bottle and the MLP on the loudspeaker.

On broad near-surface queries, MAE decreased from 0.004615 to 0.004154 (9.99%). On the original Thingi10K cohort the same metric increased by 5.33%. On ShapeNet the MLP and MoE took 0.799 and 3.237 ms per 1,024 CPU queries. At 128³ every extracted surface was watertight, with one component and Euler characteristic 2, matching its source.

**Selection and verification.** Hash-ordered screening selected candidates 2, 14 and 165 respectively. After a direct OBJ read rejected all 186 bowls, we documented how to collapse exact opposite-wound rendering copies. An independent reader verified that all distinct triangles were preserved before training. The late loudspeaker rank illustrates the selection bias toward closed, single-component meshes. We replayed all 18 checkpoints and cross-checked 384 signed labels against exhaustive triangle distances and ray-based signs. [Screening and original model IDs](SHAPENET_ACCESS.md) · [Per-fit results](runs/shapenet-comparison/summary.json) · [Audit](runs/shapenet-comparison/audit.json)

## Does the accuracy gain recur on new objects?

We fixed the selection rule and repeated the matched comparison on three new Thingi10K objects and three new ShapeNet categories. The MLP (20,296 parameters) and learned-distance MoE (20,385) used identical data per object and seeds 0, 1 and 2. We froze all 36 validation-selected checkpoints before drawing test points. The preset criterion was lower equal-object common MAE for MoE on the new three objects of each dataset. [Replication plan](runs/object-extension/plan.json)

| Replication object | MLP common MAE | MoE common MAE | MoE change | Topology matches MLP / MoE¹ |
|---|---:|---:|---:|---:|
| Chassis #129916 | 0.003940 | 0.003617 | -8.20% | 3 / 3 |
| Cutter #95497 | 0.004561 | 0.004987 | +9.33% | 0 / 0 |
| Fan #276935 | 0.015762 | 0.015324 | -2.78% | 0 / 0 |
| Mug | 0.011152 | 0.012047 | +8.02% | 0 / 0 |
| Can | 0.003208 | 0.002323 | -27.59% | 3 / 3 |
| Bathtub | 0.005419 | 0.005740 | +5.93% | 0 / 0 |

¹ Each method had three fits per object. Across the first six objects per dataset, both methods matched the source topology indicators in 9/18 fits on Thingi10K and 12/18 on ShapeNet.

![Paired common MAE changes in the original and new cohorts](runs/object-replication/cohort-gains.png)

**Figure 4.** Open circles show three-seed object means. Diamonds compare the two methods' equal-object mean MAEs. Negative values favor the MoE.

The MoE improved common MAE in 5/9 new Thingi10K pairs and 4/9 new ShapeNet pairs. The preset criterion was met on Thingi10K alone. Broad-near MAE changed by -8.29% and +7.64% respectively. Serial CPU queries cost 3.99 and 3.71 times as much as the MLP's. [Object and cohort means](runs/object-replication/cohorts.json)

The mug's distance signs depended on the inside/outside rule at 779 of 8,192 test points. Rescoring its six frozen fits with solid-angle winding signs reduced the new ShapeNet common-MAE difference from +1.67% to +1.16%. The MLP ranked first under both conventions. [Sign sensitivity](runs/object-replication/mug-sign-sensitivity.json)

## Improving distance fits on a third cohort

We selected three further objects per dataset, including new bowl, mug and bathtub instances. Each object received both architectures, both distance losses and three seeds, giving 72 fits. The revised loss is 0.1 times SmoothL1 with a transition at 0.003. This gives small distance residuals more influence during training. Sample points, 12,000 training steps, auxiliary losses and validation selection were identical across the four conditions.

| Third cohort | Revised vs original MoE | Revised MoE vs revised MLP | Lower object means | Grid MAE vs revised MLP |
|---|---:|---:|---:|---:|
| Thingi10K | -32.09% | -13.85% | 3/3 | -12.99% |
| ShapeNetCore v2 | -37.60% | -11.27% | 3/3 | -11.98% |

![Paired changes in common MAE on six final objects](runs/distance-fit-comparison/paired-errors.png)

**Figure 5.** Circles show the effect of changing the MoE loss. Diamonds compare architectures trained with the same revised loss. Each point averages three fixed seeds. Negative values favor the revised MoE.

Both architectures benefited. The revised MLP reduced common MAE by 29.53% and 37.09%, respectively. On these same objects the squared-loss MoE already led its matched MLP by 10.60% and 10.53%. On broader near-surface queries the revised MoE had 4.47% lower error on Thingi10K and 5.34% higher error on ShapeNet. Its topology-match counts stayed at 9/9 and 6/9 under each loss.

**Fixed-object lookup.** Direct queries took 3.19 to 3.24 ms per 1,024 points for the revised MoE and 0.78 to 0.80 ms for the MLP. Both took about 0.014 ms with trilinear lookup. The 128³ table uses 8 MiB per object and took 6.02 to 6.43 seconds to build for the MoE. Both datasets met the prespecified accuracy criterion. Replaying all 72 weights and checking distances against every triangle at 49,152 test points confirmed the rankings. [Full experiment](runs/distance-fit-round/REPORT.md) · [Frozen protocol](runs/distance-fit-round/plan.json) · [Independent audit](runs/distance-fit-comparison/audit.json)

## How much accuracy do faster queries retain?

We selected three further ShapeNet instances from the official bowl, mug and bathtub categories, excluding every previously fitted ID and geometry hash. Each of the three architectures received the same scaled Huber loss, training points, 12,000 steps and three seeds. All 27 validation-selected checkpoints were frozen before evaluation. The two MoEs used the same 16 FPS anchors within each object and seed.

| Deployed field | Common MAE | Broad MAE | CPU ms / 1,024 | Topology / 9 |
|---|---:|---:|---:|---:|
| Global MLP | 0.003475 | 0.003351 | 0.779 | 8 |
| Distance-modulated MoE | 0.003013 | 0.003368 | 3.199 | 9 |
| Finite-kernel MoE | 0.004247 | 0.004208 | 0.784 | 4 |

![Common and broader near-surface errors for all three models on each new object](runs/shapenet-kernel-comparison/quality-by-object.png)

**Figure 6.** Each marker averages three seeds. The finite-kernel field approached the MLP's query time. Its common error was lower than the MLP's on the bowl and higher on the mug and bathtub. The distance-modulated MoE had the lowest common error on all three objects.

**What the speedup costs.** The finite-kernel MoE was 4.08 times as fast as the distance-modulated MoE, with 40.96% higher common MAE and 24.93% higher broad MAE. Compared with the MLP its common error was 22.21% higher. It met the latency part of the prespecified joint criterion. Within the finite-kernel model, computing the explicit expert sum took 0.901 ms per batch and the exact snapshot took 0.784 ms. Building the snapshot took 0.243 ms and its deployed tensors occupied 80,480 bytes. All three methods were queried directly at the test coordinates.

The distance-modulated MoE lowered common MAE by 13.30% relative to the MLP on this cohort, with 0.51% higher broad MAE. Across all six ShapeNet instances tested with the revised loss, the changes were -12.35% and +2.80%, respectively. [Detailed study and offline summaries](runs/shapenet-kernel-round/REPORT.md) · [Frozen plan](runs/shapenet-kernel-round/plan.json) · [Independent replay](runs/shapenet-kernel-comparison/audit.json)

## Query scaling, scope and reproduction

For the finite-kernel model, u is the positive query vector at x and each expert has a positive key vector v of the same width m = 16. Its field is `e_j(x) = n_j · (x - p_j) + c_j · h(x)`, where h is a shared basis of width H = 32. With frozen weights, the normalized kernel mixture uses four precomputed sums.

$$ A=\sum_j v_j n_j^\top,\qquad b=\sum_j v_j(n_j^\top p_j),\qquad C=\sum_j v_j c_j^\top,\qquad z=\sum_j v_j. $$

$$ f(x)=\dfrac{\sum_j (u^\top v_j)\,e_j(x)}{\sum_j u^\top v_j}=\dfrac{u^\top A x-u^\top b+u^\top C\,h(x)}{u^\top z}. $$

For fixed widths and frozen networks, building the sums takes O(KmH) work. Each query then uses O(mH) work plus the two shared networks, independent of expert count K. The learned-distance models in the accuracy comparisons evaluate their softmax over all K experts.

| K | Dense ms / 1,024 | Frozen ms / 1,024 | Snapshot build, ms |
|---|---:|---:|---:|
| 16 | 0.886 | 0.766 | 0.231 |
| 256 | 2.563 | 0.768 | 0.253 |
| 4,096 | 30.765 | 0.776 | 0.434 |

These CPU timings use untrained models to isolate scaling. Across nine trained finite-kernel checkpoints the formula reproduced the dense field and its input gradients with maximum absolute error below 2e-15 in float64. The frozen tensor payload is 80,480 bytes. [Scaling measurements](runs/kernel-step4-scaling/benchmark.json) · [Formula check](runs/object-extension/formula-check.json)

**Query construction.** Common evaluation uses equal quarters of uniform cube points, surface samples perturbed with Gaussian noise at scales 0.003 and 0.01, and paired normal offsets of 0.003. Broad-near uses Gaussian scale 0.05. Labels use mesh-triangle distances with an inside/outside sign. The main five-family test and the later anchor development comparison use separate query draws.

**Dataset scope.** The five-family and anchor studies use the original three Thingi10K objects. The first three matched cohorts each include three objects from both datasets. The fourth cohort adds three ShapeNet instances. The revised loss was tested in cohorts three and four. Each network fits one object. Fresh queries measure distance interpolation on that object. [ShapeNet provenance and reproduction](SHAPENET_ACCESS.md)

**Reproduction.** The archive includes the selected Thingi10K weights, shared samples and a normalized mesh export example. For ShapeNet it includes the per-fit measurements, original mesh identifiers, checksums and code to repeat the study with approved data access. Install the recorded Python dependencies from the unpacked directory and follow its README.

**Source credits.** The fitting (#1536353, “The Bicycle Bubble Machine”) is by heinzdrei, and the cuff (#40311, “Parametric Pirate Hook”) is by SuperAmi, both credited CC Attribution-ShareAlike. The locomotive part (#472082, “4-8-8-4 Big Boy Locomotive”) is by MakerBot, credited CC Attribution. Images show normalized and reconstructed versions. Mesh provenance and the original identifiers accompany the prepared data. [Thingi10K dataset](https://huggingface.co/datasets/Thingi10K/Thingi10K)

**Research sources.** The course project list, Problem 2, supplies the local first-order expert and the dataset comparison. The finite-feature regrouping follows the associativity used by Katharopoulos et al. (2020). The dataset descriptions are by Zhou and Jacobson (2016) and Chang et al. (2015). [Linear attention](https://proceedings.mlr.press/v119/katharopoulos20a.html) · [Thingi10K](https://arxiv.org/abs/1605.04797) · [ShapeNet](https://arxiv.org/abs/1512.03012)
