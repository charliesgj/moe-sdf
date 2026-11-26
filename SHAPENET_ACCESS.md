# ShapeNetCore v2 comparison and reproduction

The fourth ShapeNet cohort brings the study to twelve separately fitted objects. We selected one new bowl, mug and bathtub after excluding all nine previous instances. Each object is shared by the global MLP, distance-modulated MoE and finite-kernel MoE. The frozen selection, training, timing and replay instructions accompany the per-fit results. [Three-method study and reproduction](runs/shapenet-kernel-round/REPORT.md) · [Fourth-cohort input records](data/raw/shapenet-kernel-round/manifest.json)

The third cohort used separate instances of a bowl, mug and bathtub. Both the MLP and distance-modulated MoE were trained with the squared and scaled Huber losses on each object. [Distance-loss study and reproduction](runs/distance-fit-round/REPORT.md) · [Third-cohort input records](data/raw/distance-fit-round/shape/manifest.json)

The 25 November replication added a mug, can and bathtub from three new categories with the same two methods and training budget. Together with the original bowl, bottle and loudspeaker described below, these form the first six ShapeNet objects. [Replication plan](runs/object-extension/plan.json) · [Replication input records](data/raw/object-extension/shape/manifest.json) · [Results across the first two cohorts](runs/object-replication/cohorts.json)

On these three new objects, common-query MAE was 0.006593 for the MLP and 0.006703 for MoE (+1.67%). The can favored the MoE at all three seeds. The mug and bathtub favored the MLP on average. Both methods matched the can's topology indicators at all seeds and missed the mug's and bathtub's at all seeds. [New per-fit measurements](runs/object-replication/summary.json)

An independent audit found 13 sign disagreements in 128 mug probes, with matching distance magnitudes. On all 8,192 mug test points, signs from triangle solid angles agreed with ray containment. They differed from the original proximity routine, which combines triangle normals and ray containment, at 387 of 4,096 common points and 392 of 4,096 broad-near points. We rescored the same six frozen mug fits with those signs while retaining the other two objects' measurements. The new ShapeNet MoE error then exceeded the MLP's by 1.16% on common and 5.22% on broad-near queries (originally 1.67% and 7.64%). The primary table retains the prespecified labels. [Audit](runs/object-replication/audit.json) · [Sensitivity calculation](runs/object-replication/mug-sign-sensitivity.json)

The original 24 November study fit a global MLP and a learned-distance attention MoE independently to each of three ShapeNetCore v2 objects. The official data revision is `73b692a98ee796df2f64511e0cbd4a8af2c20b27`. The submission includes model IDs, input hashes, the training protocol, per-fit measurements, and the code to repeat the study using approved access. The original meshes, prepared samples, weights and reconstructed surfaces are stored in the local research workspace. [Official dataset and access terms](https://huggingface.co/datasets/ShapeNet/ShapeNetCore)

## Original cohort inputs

| Category | Synset | Model ID | Rank checked | Distinct triangles |
|---|---|---|---:|---:|
| Bowl | 02880940 | ea473a79fd2c98e5789eafad9d8a9394 | 2 of 186 | 2,064 |
| Bottle | 02876657 | 10f709cecfbb8d59c2536abb1e8e5eab | 14 of 498 | 2,156 |
| Loudspeaker | 03691459 | b03efb93acd16a49699abba79f165934 | 165 of 1,597 | 344 |

Within each category we sorted model IDs by a seeded SHA-256 ordering and selected the first eligible model. The three selected meshes each have one closed component and Euler characteristic 2. Geometry screening favors shapes suitable for a signed distance field. One eligible object per category limits inference about the category, especially for the loudspeaker. [Input manifest](data/raw/shapenetcore-v2/manifest.json) · [Selection policy](runs/shapenet-extension/selection-policy.json)

Before training, the direct OBJ reader rejected all 186 bowls. Inspection showed that ShapeNet stores many rendering triangles twice with opposite winding and may provide separate normal or texture indices for the same location. We documented one change to the reader. It uses OBJ position indices, keeps each distinct triangle, and collapses exact opposite-wound duplicates in source order. The selected raw files contain 4,128, 4,312 and 688 triangles respectively. An independent reader verified that the full set of triangle coordinates is identical before and after the conversion. We then applied the project's original closure, winding, component and sign checks. Candidate order was fixed throughout. [Initial policy](runs/shapenet-extension/selection-policy-v1.json) · [Direct screening](data/raw/shapenetcore-v2/selection-audit.json) · [Geometry screening](data/raw/shapenetcore-v2/selection-audit-v2.json)

## Repeat the study

From the unpacked project, activate the project environment described in the README. For retrieval, install the tested Hugging Face client and sign in with an account approved for ShapeNetCore v2. The fetcher reads the selected revision and records checksums and each geometry-based rejection. All commands below write to fresh replay directories.

```bash
python -m pip install 'huggingface_hub==2.4.0'
hf auth login
python runs/shapenet-extension/fetch_models.py --mesh-python .venv/bin/python --out data/raw/shapenet-replay
python runs/shapenet-extension/audit_results.py --manifest data/raw/shapenet-replay/manifest.json
python runs/shapenet-extension/compare.py --manifest data/raw/shapenet-replay/manifest.json --out runs/shapenet-replay --workers 3
python runs/shapenet-extension/audit_results.py --manifest data/raw/shapenet-replay/manifest.json --run runs/shapenet-replay
```

For each object both methods share 32,768 training queries, 4,096 validation queries and 8,192 surface samples. Each fit runs for 12,000 Adam steps. The frozen checkpoint minimizes validation SDF MSE. Common and broad-near test sets contain 4,096 fresh queries each. Timing uses seven serial measurements of 20 batches of 1,024 queries on one CPU thread, after three warm-up batches. The topology check uses Marching Cubes at 128³. The three workers train independent fits while each fit uses one thread. Timing and extraction run after all fits finish. [Comparison runner](runs/shapenet-extension/compare.py) · [Protocol](runs/shapenet-comparison/protocol.json)

The original 7 November five-family proposal was superseded by the 23 November matched two-method comparison. The five-family study and the anchor ablation remain separate Thingi10K experiments. [Thingi10K five-family study](MULTISEED_STEP8_REPORT.md)

## Original cohort results

All 18 fits completed. Common-mixture MAE was 0.004476 for the MLP and 0.003912 for the learned-distance MoE. The MoE improved all three seeds on the bowl and bottle. The loudspeaker favored the MLP at all three seeds. Both methods matched the source topology indicators in all nine fits at 128³. CPU time per 1,024 queries averaged 0.799 ms for the MLP and 3.237 ms for the MoE. The local audit replayed the weights and validation selections, verified disjoint query splits and independently checked 384 signed labels. [Per-fit measurements](runs/shapenet-comparison/summary.json) · [Replay audit](runs/shapenet-comparison/audit.json)
