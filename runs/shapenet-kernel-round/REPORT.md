# Fast SDF queries on three new ShapeNet objects

We selected a new bowl, mug and bathtub by a fixed source ordering and fitted one network per object, method and seed. All 27 fits used scaled Huber distance loss. The MLP, distance-modulated softmax MoE and finite-kernel MoE used identical samples and training budgets. Common queries come from the four-part training mixture. Broader near-surface queries use Gaussian noise at scale 0.05.

| Deployed field | Common MAE | Broad MAE | CPU ms / 1,024 | Build ms | Offset sign accuracy | Topology / 9 |
|---|---:|---:|---:|---:|---:|---:|
| Global MLP | 0.003475 | 0.003351 | 0.779 | 0.000 | 79.07% | 8 |
| Distance-modulated MoE | 0.003013 | 0.003368 | 3.199 | 0.000 | 81.93% | 9 |
| Finite-kernel MoE | 0.004247 | 0.004208 | 0.784 | 0.243 | 76.11% | 4 |

Seeds are averaged within each object, and each object receives equal weight. Topology requires the source watertightness, component count and Euler characteristic at 128³. The sign score is balanced accuracy at the ±0.003 surface offsets.

| Candidate against baseline | Common MAE change | Broad MAE change | Query speedup | Lower object means | Lower seed pairs |
|---|---:|---:|---:|---:|---:|
| Finite-kernel MoE vs Global MLP | +22.21% | +25.56% | 0.99× | 1/3 | 2/9 |
| Finite-kernel MoE vs Distance-modulated MoE | +40.96% | +24.93% | 4.08× | 0/3 | 0/9 |
| Distance-modulated MoE vs Global MLP | -13.30% | +0.51% | 0.24× | 3/3 | 6/9 |

The finite-kernel field did not meet the prespecified joint criterion of lower common MAE than the MLP and lower query latency than softmax. Positive changes in the table mean higher error. A speedup above one means the candidate takes less time.

![Errors for each object and method under both query profiles](../shapenet-kernel-comparison/quality-by-object.png)

| Object and source ID | Eligible rank | Method | Common MAE | Broad MAE | CPU ms / 1,024 | Topology / 3 |
|---|---:|---|---:|---:|---:|---:|
| bowl (c399bfee7f25f0ff95aab58c1db71c10) | 9 | Global MLP | 0.003545 | 0.003237 | 0.782 | 3 |
| bowl (c399bfee7f25f0ff95aab58c1db71c10) | 9 | Distance-modulated MoE | 0.003084 | 0.003412 | 3.190 | 3 |
| bowl (c399bfee7f25f0ff95aab58c1db71c10) | 9 | Finite-kernel MoE | 0.003414 | 0.003408 | 0.784 | 3 |
| mug (5ef0c4f8c0884a24762241154bf230ce) | 8 | Global MLP | 0.003606 | 0.003533 | 0.775 | 3 |
| mug (5ef0c4f8c0884a24762241154bf230ce) | 8 | Distance-modulated MoE | 0.002853 | 0.002959 | 3.225 | 3 |
| mug (5ef0c4f8c0884a24762241154bf230ce) | 8 | Finite-kernel MoE | 0.004079 | 0.003900 | 0.783 | 1 |
| bathtub (63c4c61e156c25d23321831d2245cf06) | 209 | Global MLP | 0.003275 | 0.003284 | 0.780 | 2 |
| bathtub (63c4c61e156c25d23321831d2245cf06) | 209 | Distance-modulated MoE | 0.003102 | 0.003734 | 3.183 | 3 |
| bathtub (63c4c61e156c25d23321831d2245cf06) | 209 | Finite-kernel MoE | 0.005249 | 0.005316 | 0.786 | 0 |

For context, pooling these objects and the previous three ShapeNet objects fitted under the same scaled Huber loss gives six distinct objects, each weighted equally. The distance-modulated MoE changes MAE by -12.35% on common queries and +2.80% on broad queries against the MLP. The finite-kernel model was tested under the revised loss in the present cohort.

## Timing and verification

Measurements use a single CPU thread, batches of 1,024 shared shuffled points, seven interleaved timing rounds and 20 calls per round after warmup. Each fit contributes its median. The finite-kernel field uses its exact algebraic snapshot at arbitrary coordinates. Its explicit dense reference took 0.901 ms per batch. Building the full snapshot took 0.243 ms and the deployed tensors occupied 80,480 bytes, including the shared networks. Query timing excludes model loading and surface extraction. The two other fields run directly after loading.

Independent replay checked 27 validation-selected checkpoints and 27 extracted surfaces. All 9 kernel checkpoints were checked on both complete test profiles. Maximum absolute differences were 3.6e-07 in float32 field values and 8.9e-16 in float64 spatial gradients on fixed probes. Test coordinates were disjoint from training and validation coordinates.

Every source triangle was checked at 24,576 test coordinates. With these independent unsigned distances and the original signs, the kernel common-MAE changes were +40.96% against softmax and +22.21% against the MLP. There were 0 containment-sign disagreements in the 384 fixed probes.

This cohort measures interpolation on separately fitted ShapeNet instances. The three categories and the closed-mesh eligibility screen limit extension to other objects.

[Frozen plan](plan.json) · [Selection and training protocol](../shapenet-kernel-comparison/protocol.json) · [Measurements for every fit](../shapenet-kernel-comparison/measurements.json) · [Independent verification](../shapenet-kernel-comparison/audit.json)

## Reproduction

From the project root, the following commands repeat the study in new directories. Official source retrieval uses the approved ShapeNet login and a Python environment with huggingface_hub and fsspec. The training and analysis commands use the pinned project dependencies.

```bash
python runs/shapenet-extension/fetch_models.py --policy runs/shapenet-kernel-round/plan.json --mesh-python .venv/bin/python --out data/raw/kernel-replay
python runs/shapenet-kernel-round/train_study.py --inputs data/raw/kernel-replay --out runs/kernel-replay
python runs/shapenet-kernel-round/evaluate_study.py --run runs/kernel-replay
python runs/shapenet-kernel-round/verify_study.py --run runs/kernel-replay
python runs/shapenet-kernel-round/summarize_study.py --run runs/kernel-replay --out runs/kernel-replay --report runs/kernel-replay/REPORT.md
```
