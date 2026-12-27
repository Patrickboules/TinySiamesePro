# Fingerprint verification with Siamese networks

Course project (deep learning): reproduce three fingerprint-verification papers, compare them under one
protocol, and test an improvement: an **enhancement-pretrained TinySiamese with learned SIFT fusion**, evaluated on
partial prints.

**Task:** 1:1 verification, "are these two prints from the same finger?"

## Papers reproduced

| # | Paper | Notebook |
|---|---|---|
| 1 | Jarraya et al., *TinySiamese*, arXiv:2307.00578 (2023) | `notebooks/paper1_tinysiamese.ipynb` |
| 2 | Chen et al., *Hybrid Siamese CNN + SIFT*, Electronics 14(9):1807 (2025) | `notebooks/paper2_hybrid_sift.ipynb` |
| 3 | Gavas et al., *Enhancement-driven pretraining*, VISAPP 2024, arXiv:2402.10847 | `notebooks/paper3_enh_pretrain.ipynb` |

Presentation: [`reports/presentation.pptx`](reports/presentation.pptx).

## Proposed method

A frozen Paper 3 U-Net encoder with a Paper 1 TinySiamese head gives a global score. SIFT + ratio test + RANSAC
(Paper 2) gives local evidence. A learned fusion (XGBoost, chosen on validation over logistic regression and an MLP)
combines them. The fusion is trained on a separate group of people, at every crop size. Notebook:
`notebooks/proposed_method.ipynb`.

## Results

Test: FVC2002 + FVC2004 DB1–3 set B (6 databases); the probe print is cut to 100 / 70 / 50 / 30 % of its area.
Equal error rate in %, lower is better; one run per model (seed 0).

| Model | FVC 100 % | 70 % | 50 % | 30 % | FRR @ FAR 1 % |
|---|---|---|---|---|---|
| **Proposed** (U-Net encoder + TinySiamese + SIFT, learned fusion) | 26.2 | 29.3 | **28.9** | **32.7** | **58.9** |
| Paper 2 hybrid (CNN + 0.02 · SIFT) | **25.0** | **27.4** | 30.2 | 35.7 | 90.9 |
| Paper 2 SIFT only | 35.4 | 35.3 | 37.4 | 39.2 | 86.9 |
| Paper 1 TinySiamese (frozen AlexNet) | 38.8 | 39.4 | 41.8 | 44.8 | 95.9 |
| Paper 3 enhancement pretraining | 42.4 | 45.7 | 46.0 | 47.9 | 100.0 |

The proposed method is best on partial prints, and its lead over Paper 2 grows as the print shrinks; at a strict
threshold (1 % false accepts) it rejects far fewer genuine pairs than any paper. Paper 2 is still slightly better on
full prints. Details and ablations: `notebooks/results_comparison.ipynb` and `notebooks/proposed_method.ipynb`.

## Data

Raw data is not in this repository (see licences). Download steps: [`data/download.md`](data/download.md).

| Dataset | Role |
|---|---|
| NIST SD 302 b + d (500 ppi; request form, research-only licence) | train / validation / fusion, split by person |
| Neurotechnology CrossMatch + UareU, FVC2000 DB1–3 B, SOCOFing | extra training data |
| FVC2002 / FVC2004 DB1–3 B | test only |

The splits in `data/splits/` are the single source of truth. They are not in this repository (they list SD 302 file
names): after downloading the data, `python -m src.data.splits --write` builds them deterministically, and
`python -m src.data.splits` verifies them and runs the leakage checks.

## Setup and running

```bash
uv sync                                   # Python 3.12, PyTorch, OpenCV, scikit-learn, xgboost, ...
uv run python -m src.data.splits --write  # build the splits from the raw data (once)
uv run python -m src.data.splits          # verify the splits + leakage checks
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/paper1_tinysiamese.ipynb
```

Run the notebooks in this order: `paper1_tinysiamese`, `paper2_hybrid_sift`, `paper3_enh_pretrain` (it pretrains
the U-Net the proposed method reuses), `proposed_method`, then `results_comparison`. Hyperparameters are in
`configs/*.yaml`; every model writes its scores and `src/eval/evaluator.py` computes all metrics
(`results/summary.csv`).

## Layout

```
configs/      hyperparameters per model
data/splits/  pair files (train / val / fusion / test), built locally from the raw data
src/          shared, class-based code: data, features (SIFT), models (U-Net, TinySiamese, fusion), eval, train
notebooks/    one notebook per model + the results comparison
reports/      presentation (presentation.pptx)
results/      summary.csv and figures, written locally by the notebooks (not in the repository)
```
