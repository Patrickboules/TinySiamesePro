# CLAUDE.md: Fingerprint Verification with Siamese Networks

## Project goal

Build and evaluate a **fingerprint verification system** (1:1 matching: "are these two prints from the same finger?") for a university deep learning course project. The assignment has four parts:

1. **Literature study:** 3 selected papers (below).
2. **Reproduction:** implement and train the core method of each paper on the same data.
3. **Comparison:** evaluate all models under one protocol with the same pairs, test set, metrics and seeds.
4. **Contribution:** propose and test an improvement: an enhancement-pretrained TinySiamese with learned SIFT fusion, evaluated on partial prints.

**The main claim to test:** learned fusion of a fingerprint-pretrained global matcher and local SIFT evidence lowers EER compared with each reproduced paper, and the gain grows as prints get smaller (partial prints).

---

## The 3 papers

| #   | Paper                                                                           | Core method to reproduce                                                                                                                                                                                                                    |
| --- | ------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --- | ------------------------------------------------------ |
| 1   | **TinySiamese**: Jarraya et al., arXiv:2307.00578 (2023)                        | Frozen pre-trained CNN → feature vector → tiny twin MLP (Linear n→n/2, ReLU, Linear n/2→n, Sigmoid) → distance layer `[(v1−v2)², v1⊙v2]` → Linear(2n→1) + Sigmoid. BCE loss, Adam, balanced pairs.                                          |
| 2   | **Hybrid Siamese CNN + SIFT**: Chen et al., _Electronics_ 14(9):1807 (2025)     | Siamese CNN (3×3 conv + BN + ReLU, 2×2 pool, filters 32→64→64→64→128), feature-map difference → Dense(1024, ReLU) → Dense(1, sigmoid). SIFT (OpenCV) + k-NN matching → S_SIFT. Fusion: `S = 0.02·S_SIFT + 0.98·S_CNN`. Input 184×184 crops. |
| 3   | **Enhancement-Driven Pretraining**: Gavas et al., VISAPP 2024, arXiv:2402.10847 | Stage 1: U-Net (depth 5) learns degraded → enhanced print (L2 loss, no identity labels). Stage 2: freeze the encoder, add a 3-layer MLP head (512-d), Siamese input `[u, v,                                                                 | u−v | ]` → binary classifier. Pairs 1 positive : 3 negative. |

**Allowed simplifications (document each one in `reports/deviations.md`):**

- Paper 1: use ResNet18 or AlexNet from torchvision as the frozen backbone.
- Paper 2: train with early stopping instead of 2,500 epochs. Paper 2 doesn't give its loss or optimizer; use BCE and Adam.
- Paper 3: use 256×256 input instead of 512×512, and possibly fewer U-Net levels. Paper 3 doesn't name its stage-2 loss; use BCE.

---

## Proposed method (our contribution)

```
x1, x2 ──► U-Net encoder E (Paper 3, pretrained, frozen) ──► TinySiamese head (Paper 1) ──► p_g  (global score)

x1, x2 ──► SIFT + ratio test (one-to-one) + RANSAC (Paper 2), on the raw views
                                          ──► s = [n_inliers, inlier_ratio, desc_dist, overlap_area, n_good, s_sift, keypoint counts]

[p_g, s] ──► learned fusion h (logistic regression / MLP / XGBoost, chosen on validation) ──► p  (final score)
```

- Built in `notebooks/proposed_method.ipynb` (`configs/proposed.yaml`); pipeline figure: `python -m src.eval.pipeline_figure`.
- The fusion model is trained on **subjects not used** to train the encoder or the Siamese head (the fusion split),
  at every crop level, and selected / thresholded on validation.
- SIFT runs on the **raw** views: on validation this beat SIFT on U-Net-enhanced views (kept as ablation
  `proposed_enhsift`). Other ablation runs: `proposed_global` (no SIFT), `proposed_fixed` (Paper 2's 0.02 rule).
- Partial prints are **zero-padded** to the input size, never stretched, and cropped before any enhancement.

## Datasets

All free. Raw data is **never committed** to git.

| Dataset | Role | Source |
| ------- | ---- | ------ |
| **NIST SD 302d** | **Training / validation / fusion (main)** | https://www.nist.gov/itl/iad/image-group/nist-special-database-302 (request form, licence: biometrics research only, no redistribution, acknowledge the N2N Challenge): plain prints from devices K, L, M, P at 500 ppi |
| **NIST SD 302b** | Training / validation / fusion | same request: rolled prints (U, V) and slap-segmented single fingers (R, S); only the 500 ppi images are used |
| Neurotechnology CrossMatch + UareU | Extra training only | https://www.neurotechnology.com/download.html: 77 fingers (9 people, 2 scanners) × 8 scans |
| SOCOFing | Extra training only (+ U-Net pretraining) | https://www.kaggle.com/ruizgara/socofing: 600 subjects × 10 fingers, one scan per finger plus synthetic alterations |
| FVC2000 DB1–DB3 B | Extra training only | http://bias.csr.unibo.it/fvc2000/download.asp: 10 fingers × 8 impressions each |
| FVC2002 DB1–DB3 B | **Test** | http://bias.csr.unibo.it/fvc2002/download.asp: 10 fingers × 8 impressions each (DB4 is synthetic, so skip it) |
| FVC2004 DB1–DB3 B | **Test** | http://bias.csr.unibo.it/fvc2004/download.asp: 10 fingers × 8 impressions each |

SD 302 (b + d, 500 ppi): 200 participants × 10 fingers = 2,000 fingers, 11,141 single-finger images. Each finger was
captured once per device, so a finger has 4–6 impressions from different devices (plain, rolled, slap-segmented).
Participants are split 70 / 15 / 15 % into train / val / fusion. SOCOFing, Neurotechnology and FVC2000 add training pairs only (all their subjects go to train); validation and fusion are SD 302 only. Each epoch draws 75 % of its pairs from the real-impression sources (SD 302, Neurotechnology, FVC2000) and 25 % from SOCOFing.

**Critical data rules**

- **Genuine pair = same subject AND same finger.** In SD 302 that is the same participant and finger position on different devices; in SOCOFing, a real print and its altered versions, or two altered versions of the same finger. Never pair different fingers of the same person.
- **Split by subject, never by image.** No SD 302 participant appears in more than one of train / val / fusion. Validation (early stopping, thresholds) and fusion are held-out SD 302 participants.
- FVC2002 and FVC2004 are **test only**; FVC2000 is training data. FVC images may be used _unlabelled_ for U-Net pretraining (Paper 3), and this must be stated in the report.
- Verify the dataset filename conventions by listing the files before writing parsers. Don't assume them.

---

## Directory structure

```
TinySiamesePro/
├── CLAUDE.md
├── pyproject.toml / uv.lock   # dependencies (uv)
├── configs/                   # ALL hyperparameters (notebooks load these)
│   ├── data.yaml              # paths, image size, crop levels, split ratios
│   ├── paper1_tinysiamese.yaml
│   ├── paper2_hybrid_sift.yaml
│   ├── paper3_enh_pretrain.yaml
│   └── proposed.yaml
├── data/
│   ├── download.md            # download steps for every dataset
│   ├── raw/                   # untouched downloads (gitignored)
│   │   ├── socofing/SOCOFing/ # Real/, Altered/Altered-Easy, -Medium, -Hard
│   │   ├── sd302/images/      # auxiliary/flat/{K,L,M,P} (302d), baseline/{U,V,R,S} (302b)
│   │   ├── neurotech/         # CrossMatch_Sample_DB/, UareU_sample_DB/ (training)
│   │   ├── fvc2000/           # DB1_B/, DB2_B/, DB3_B/ (training)
│   │   ├── fvc2002/           # DB1_B/, DB2_B/, DB3_B/
│   │   └── fvc2004/           # DB1_B/, DB2_B/, DB3_B/
│   ├── interim/               # cached features etc. (gitignored)
│   ├── enhanced/              # Gabor-enhanced targets for U-Net (gitignored)
│   └── splits/                # the single source of truth; gitignored (lists SD 302 file names), rebuilt with `python -m src.data.splits --write`
│       ├── subjects.json      # subject → train / val / fusion
│       ├── pairs_train.csv    # pair_id, img_a, img_b, label, finger_id, source (sd302 / socofing / neurotech / fvc_train)
│       ├── pairs_val.csv      # SD 302 held-out participants
│       ├── pairs_fusion.csv   # SD 302 held-out participants (proposed method's fusion)
│       └── pairs_test_fvc.csv # pair_id, img_a, img_b, label, db, crop_level (FVC2002/2004 B)
├── src/                       # class-based library (installed editable: `import src` works anywhere)
│   ├── core.py                # Paths (all locations + config loading), Runtime (seed, device)
│   ├── data/
│   │   ├── parsers.py         # SocofingParser, FvcParser, Sd302Parser, NeurotechParser
│   │   ├── images.py          # ImageLoader (invert + contrast stretch), ViewMaker (crops, zero-padding)
│   │   ├── datasets.py        # ViewDataset, PairStore (pair files, probe views, balancing)
│   │   └── splits.py          # SplitBuilder, LeakageChecker; `python -m src.data.splits` verifies
│   ├── eval/
│   │   ├── metrics.py         # VerificationMetrics: EER, FRR@FAR, AUC, rates at a threshold
│   │   ├── evaluator.py       # Evaluator: the ONE entry point that scores every model
│   │   └── report.py          # ResultsReport: cross-model tables + figures (results_comparison.ipynb)
│   └── train/
│       └── experiment.py      # ExperimentRun (run folders, score files), FeatureExtractor (cached)
├── notebooks/                 # one notebook per model (no number prefixes); import shared code from src/
│   ├── paper1_tinysiamese.ipynb
│   ├── paper2_hybrid_sift.ipynb
│   ├── paper3_enh_pretrain.ipynb      # Gabor targets, U-Net pretraining, MLP head
│   ├── proposed_method.ipynb
│   ├── ablations.ipynb
│   └── results_comparison.ipynb       # all models side by side: tables + figures for report
├── experiments/               # one folder per run (gitignored; metrics live in results/summary.csv)
│   └── <model>_<seed>_<date>/
│       ├── config.yaml
│       ├── checkpoint.pt
│       ├── scores_val.csv     # pair_id, score (threshold selection only)
│       ├── scores_test.csv    # pair_id, score
│       └── metrics.json
├── results/                   # gitignored: written locally by the notebooks and Evaluator
│   ├── summary.csv            # model, seed, db, crop_level, EER, FRR@FAR...
│   └── figures/
└── reports/
    ├── deviations.md          # every change vs the original papers
    ├── paper{1,2,3}_*.html    # one page per paper (src/eval/pages/paperN.py; `python -m src.eval.paper_pages`)
    ├── datasets.html          # datasets + what a single data point looks like (`python -m src.eval.dataset_page`)
    ├── proposed_method.html   # our contribution (`python -m src.eval.proposed_page`)
    └── literature_review.md
```

**Shared code in `src/` (class-based), models in notebooks.** Data, splits, metrics, evaluation and experiment plumbing are classes in `src/`. Each model (paper or proposed) lives in its own notebook, which imports from `src` and defines only that model and its training loop. Each model notebook has a `SEED` cell (default 0) and loads its hyperparameters through `Paths().config(...)`. Verify the splits with `uv run python -m src.data.splits`, and run a notebook headless with `uv run jupyter nbconvert --to notebook --execute --inplace notebooks/<nb>.ipynb`.

## Evaluation protocol (identical for every model)

- **Metrics:** EER; FRR at FAR = 0.1% and 1%; AUC; ROC / DET curves.
- **Breakdowns:** per FVC database (2002 and 2004 DB1–3) and per crop level (100 / 70 / 50 / 30%).
- **Seeds:** one run per model (seed 0). Each model notebook keeps a `SEED` cell for extra runs.
- **Thresholds** are chosen on the validation set, never on test.
- Every model writes `scores_val.csv` and `scores_test.csv` (via `ExperimentRun.write_scores`), and `Evaluator.evaluate` computes all metrics from scores. Models never compute their own metrics.

## Ablations (run on the proposed method)

1. ImageNet backbone vs enhancement-pretrained encoder
2. Frozen vs fine-tuned encoder
3. SIFT on raw vs U-Net-enhanced images
4. Fixed fusion (w = 0.02) vs learned fusion
5. Zero-padding vs resizing for crops
6. Distance-layer terms: `|d|`, `d²`, `v1⊙v2`, and combinations

---

## Milestones (work in this order)

1. **Data:** download, parse, `src/data/splits.py`, and the leakage checks (`python -m src.data.splits`).
2. **Evaluation code:** `metrics.py`.
3. **Paper 1** end to end. This proves the whole pipeline works.
4. **Paper 2:** Siamese CNN, SIFT and fixed fusion.
5. **Paper 3:** Gabor targets, U-Net pretraining, frozen encoder and MLP head.
6. **Proposed method**, then the ablations.
7. **Results tables and figures** for the report.

---

## Rules for Claude Code

- **Never regenerate or edit `data/splits/`** after milestone 1 without asking. Every result depends on it.
- **Never use FVC labels for training** or threshold selection.
- Set seeds everywhere (Python, NumPy, PyTorch, cuDNN deterministic where feasible).
- Keep hyperparameters in `configs/*.yaml`, not hard-coded.
- When a paper leaves a detail unstated, pick a sensible default, add a `# DEVIATION:` comment in code, and log it in `reports/deviations.md`.
- Shared code is class-based and lives in `src/`; `python -m src.data.splits` must keep passing (exact rebuild of `data/splits/` + leakage checks).
- GPU memory is limited: default batch sizes should fit about 8 GB, with gradient accumulation if needed.
- **Always delegate work to subagents.** Split each request into independent pieces and give every piece its own
  subagent (e.g. one per report page, notebook or paper), running them in parallel when they touch different files;
  the main session plans, briefs, reviews and integrates. Give each subagent its own files to avoid edit conflicts
  (e.g. the paper pages live in `src/eval/pages/paper1.py`, `paper2.py`, `paper3.py`). Exception: long training runs
  are started as background `nbconvert` processes (a subagent dies at a usage limit, a background process does not).

## Usage limits: pause and resume automatically

- **Trigger:** the user says usage is at ~95 %, **or** any tool / subagent call fails with a usage or rate limit
  ("session limit", HTTP 429), whose message states the reset time (e.g. "resets 5:30pm (Africa/Cairo)").
  Claude cannot read the usage meter itself, so these two signals are the only triggers.
- **Before stopping:** write `reports/progress.md` with what is running (process / notebook, run folder, last epoch),
  what is done, and the exact next steps. Long jobs (notebooks run via `nbconvert` in the background) keep running
  on their own; do not kill them.
- **Schedule the resume:** create a one-shot `CronCreate` job (recurring: false) a few minutes after the reset time,
  in local time, with the prompt "Usage limit has reset: read reports/progress.md and CLAUDE.md, check running jobs,
  and continue the work." Then stop working until it fires.
- **Limitations:** cron jobs live only in the open Claude Code session (not saved to disk) and fire only while it is
  idle, so the session/window must stay open. If it was closed, the user resumes manually and Claude starts from
  `reports/progress.md`.
- **Keep the Mac awake during long runs:** this Mac sleeps after 1 minute idle, which pauses training. Start every
  long job with `caffeinate -i -s -m -w <pid of the nbconvert process>` in the background (it ends with the job).
  Closing the laptop lid still sleeps the Mac unless an external display is attached.
- Prefer running long jobs directly (background `nbconvert` + Monitor) over long-lived subagents when usage is tight:
  a subagent dies at the limit, while a background process does not.

## Stack

Python 3.12 (uv), PyTorch + torchvision, OpenCV (`opencv-contrib-python` for SIFT), scikit-learn, xgboost, numpy, pandas, matplotlib, pyyaml, tqdm, jupyter.
