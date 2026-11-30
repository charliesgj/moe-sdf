# Project milestones

| Date in 2026 | Result | Evidence |
|---|---|---|
| November 11 | Compared five model families on three Thingi10K objects with three seeds each. The distance-modulated MoE had the lowest common-query error. | [Five-family results](MULTISEED_STEP8_REPORT.md) |
| November 23 | Compared random and farthest-point anchors in nine matched pairs. Farthest-point sampling improved coverage in all nine pairs and distance error in seven. | [Anchor comparison](runs/anchors-step10/summary.json) |
| November 24 | Completed the first ShapeNetCore v2 comparison on a bowl, bottle and loudspeaker. | [Source selection and reproduction](SHAPENET_ACCESS.md) |
| November 25 | Repeated the MLP and MoE comparison on three more objects from each dataset, then replayed all 36 fits. | [Replication results](runs/object-replication/cohorts.json) |
| November 26 | Compared two distance losses under an equal training budget on six new objects. The 72-fit study also measured fixed-object spatial lookup. | [Distance-loss study](runs/distance-fit-round/REPORT.md) |
| November 26 | Compared the global MLP, distance-modulated MoE and finite-kernel MoE on three further ShapeNet objects. All 27 weights and meshes were independently replayed. | [Accuracy and query cost](runs/shapenet-kernel-round/REPORT.md) |

The verified submission contains 305 files and an eight-page report. Its two latest studies reproduced from the unpacked measurements, the example mesh matched its recorded hash and all 62 tests passed. [Verification receipt](runs/shapenet-kernel-comparison/submission-verification.json)

## 2026-11-29 - Local expert-budget study

Completed 63 validation-selected CPU fits across three original Thingi10K objects and three seeds. The local study combines 54 learned-distance mixtures (8, 16 or 32 anchors, random or FPS) with nine global MLP controls. [Frozen protocol and replay instructions](runs/expert-budget/README.md) and [selected weights](runs/expert-budget/checkpoints/selected.json).
