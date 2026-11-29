# gTAO-Net

**The Evaluation Protocol Outweighs Fusion in Classroom Attention Estimation: A Controlled
Study on DIPSER, DAiSEE and EngageNet**

> **Educational use.** Copyright (c) 2026 Zakaria Makhkhas, Amal Rifai and Abdelalim Sadiq.
> This work may be used for educational and research purposes with citation; see
> [NOTICE.md](./NOTICE.md).
>
> **This repository holds the results only.** The code and the manuscript are not
> distributed here; they are available from the corresponding author on reasonable request.

The article is in preparation for journal submission and is not yet peer reviewed.

gTAO-Net is an instrumented gated ordinal fusion network (face, face-mesh, head-pose and
wrist-physiology streams, Tchebichef-moment front-ends). It is used as a diagnostic, not as a
new state of the art: four design axes are crossed in a full factorial and tested under one
fixed, subject-disjoint protocol on [DIPSER](https://arxiv.org/abs/2502.20209) (in-person
classroom) and two webcam benchmarks, [DAiSEE](https://arxiv.org/abs/1609.01885) and
[EngageNet](https://dl.acm.org/doi/10.1145/3577190.3614164).

**Links**
- Results: https://github.com/mks-zakaria/gtao-net
- Companion study (LACE-Net, a cue-based baseline of 44 to 707 parameters compared with gTAO-Net): https://github.com/mks-zakaria/lace-net
- DIPSER processed slice: https://www.kaggle.com/datasets/zakariamakhas/dipseer-paper1-slice

> **v2 results (nested early stopping) are the reference results.** In the v1 runs, early
> stopping selected the epoch on the same fold that was scored, so v1 QWKs are optimistic.
> v2 selects the epoch on an inner subject split inside each training fold. v1 files are kept
> under `results/` for comparison only.

---

## Key results (v2)

| Finding | Evidence |
|---|---|
| No fusion configuration beats the best single stream on DIPSER | face mesh + soft target QWK 0.256 ± 0.068; best fusion 0.124 ± 0.071 (495 fits: 33 configs × 5 subject folds × 3 seeds) |
| The learned gate is inert | ends one-hot in 108 of 180 folds; gate vs mean pooling Wilcoxon p = 0.68 over 12 pairs |
| The global input-to-head link helps on DIPSER… | better in 10 of 12 pairs, p = 0.002 |
| …but hurts on DAiSEE | worse in 0/8 (P1) and 1/8 (P2) pairs |
| The soft multi-rater target beats CORAL on DIPSER | 7 of 8 pairs, p = 0.02; on single-label data the soft loss equals CORAL exactly |
| The absent fusion gain transfers | DAiSEE fusion vs best stream −0.001 / +0.010 QWK; EngageNet best fusion 0.170 vs face mesh 0.366 |
| Permuted-label controls stay near zero | DIPSER 0.009, DAiSEE P2 0.024, EngageNet 0.035 |

Limitation: every EngageNet clip in the cached features is one frame repeated, so EngageNet
tests static geometry only.

Limitation: DIPSER folds are grouped by session-subject (`group/experiment/subject`). The slice
holds two sessions of the same 20 students, so for 5–20% of scored windows (depending on the
seed) the same student's other session is in training. A sensitivity analysis
rescores every run on person-disjoint windows only: no fusion beats the best stream (0/24),
the gate stays inert (p = 0.79) and the link still helps (10/12, p = 0.021); the soft-vs-CORAL
gain weakens to 6/8 pairs (p = 0.078).


## Findings on the full DIPSER release (57 students, 35,649 windows)

| Finding | Evidence |
|---|---|
| The fusion result is replicated with held-out students | 0 of 24 fusions above the best single stream (face mesh, QWK 0.116, 95% CI [0.077, 0.158]); difference -0.016 [-0.052, +0.020] |
| The sensor signal is mostly shared by the class | no stream beats a control trained on a classmate's label; label-only references reach QWK 0.372 (same lesson) and 0.378 (same moment) |
| Seven attempts to improve the sensor model fail | search, higher-order and local moments, face crop, time context, class context, three frozen face encoders (`tables/fullcorpus_tests.tex`) |
| The split changes the score more than any model choice | same model: QWK 0.342 on random windows, 0.122 on held-out students, 0.085 on a held-out class; accuracy 65.4 / 57.2 / 53.9% against a 54.4% majority rate |
| Label persistence explains the sparse-probe gain | probe every 32 s: 74.2% with sensors against 72.3% for repeating the last label |

## Contents

| Path | Content |
|---|---|
| `results/v2/` | reference results of the slice and transfer experiments (nested early stopping): metric files, logs and raw out-of-fold predictions for DIPSER, DAiSEE and EngageNet |
| `results/v1/`, top-level `results/*.json` | earlier runs without nested selection, kept for comparison only (optimistic) |
| `results/v3/` to `results/v12/` | standardised inputs, full DIPSER release (`v3b`), search (`v4`), feature variants (`v5`, `v6`), time context (`v8`), statistics of record (`v9`), class context (`v10`), sparse probe (`v11`), pretrained face encoders (`v12`) |
| `results/analysis_v2/`, `results/verification/` | statistics behind the slice tables, and the list of numbers quoted in the abstract |
| `tables/` | the tables of the article as generated from the results (LaTeX) |
| `figures/` | the figures of the article as generated from the results |
| `docs/PLAN_accuracy.md` | the analysis plan, with the criteria fixed before each full-release run |
| `SHA256SUMS` | checksums of every file in `results/`, `tables/` and `figures/` |

Result files identify samples by the pseudonymous keys of the datasets. No recording, image
or feature file is included.

## Datasets

| Dataset | Where |
|---|---|
| DIPSER | from its authors, on request (Marquez-Carpintero et al., 2025) |
| DAiSEE | from its authors (Gupta et al., 2016) |
| EngageNet | from its authors (Singh et al., 2023); the frames used here are the Kaggle datasets `laavanayadhawan/engagenet-personalization` and `laavanayadhawan/openface-engagenet` |

## Cite this work

```bibtex
@article{makhkhas2026gtaonet,
  title   = {The Evaluation Protocol Outweighs Fusion in Classroom Attention Estimation: A Controlled Study on DIPSER, DAiSEE and EngageNet},
  author  = {Makhkhas, Zakaria and Rifai, Amal and Sadiq, Abdelalim},
  year    = {2026},
  note    = {Manuscript in preparation},
  url     = {https://github.com/mks-zakaria/gtao-net}
}
```

## Terms

The results may be used for educational and research purposes with citation; see
[NOTICE.md](./NOTICE.md). The datasets remain the property of their owners.
