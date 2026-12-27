"""HTML page for our own contribution (the proposed method): motivation, pipeline, formulation, results, ablations.

Usage: python -m src.eval.proposed_page   ->   reports/proposed_method.html
Numbers come from results/summary.csv; figures from results/figures (embedded, so the page is one file).
"""
import base64

import pandas as pd

from src.core import Paths
from src.eval.paper_pages import CROPS, CSS, Results, esc, kpis, pipeline, table, ul
from src.eval.report import ablation_table

EXTRA_CSS = """
.figure{background:#fff;border:1px solid var(--line);border-radius:10px;padding:8px;margin:.8em 0}
.figure img{width:100%;height:auto;display:block}
.verdict{border-left:4px solid var(--good);background:var(--surface);border-radius:8px;padding:.7em 1em;margin:.8em 0}
code{background:var(--code);padding:.05em .3em;border-radius:4px;font-size:.88em}
"""

COMPARE = {
    "proposed": "Proposed method",
    "paper2_hybrid": "Paper 2 hybrid (CNN + 0.02·SIFT)",
    "paper2_cnn": "Paper 2 CNN only",
    "paper2_sift": "Paper 2 SIFT only",
    "paper1_tinysiamese": "Paper 1 TinySiamese (AlexNet)",
    "paper3_enh_pretrain": "Paper 3 enhancement pretraining",
}


def img_b64(path) -> str:
    return base64.b64encode(path.read_bytes()).decode() if path.exists() else ""


def figure(path, alt) -> str:
    b = img_b64(path)
    return f'<div class="figure"><img alt="{esc(alt)}" src="data:image/png;base64,{b}"></div>' if b else ""


def build(paths: Paths) -> str:
    r = Results(paths)
    fig_dir = paths.results / "figures"
    e = r.fvc("proposed") * 100
    p2 = r.fvc("paper2_hybrid") * 100
    frr = r.fvc("proposed", "frr@far=0.01")[100] * 100
    frr_p2 = r.fvc("paper2_hybrid", "frr@far=0.01")[100] * 100
    gain = {c: p2[c] - e[c] for c in CROPS}

    cmp = r.crop_table(COMPARE).sort_values("EER 50 %")
    abl = ablation_table(paths)
    abl.index.name = "Variant (same global matcher)"
    dbs = r.db_table({"proposed": "Proposed", "paper2_hybrid": "Paper 2 hybrid", "paper2_sift": "Paper 2 SIFT only"})
    gain_t = pd.DataFrame({"Paper 2 hybrid": [p2[c] for c in CROPS], "Proposed": [e[c] for c in CROPS],
                           "Proposed − Paper 2": [-gain[c] for c in CROPS]},
                          index=[f"{c} % of the print" for c in CROPS])
    gain_t.index.name = "Probe size"

    body = f"""
<h2>Why this method</h2>
<p>The three reproductions pointed at the same opening:</p>
{ul(["<b>Paper 2's fixed fusion wastes SIFT.</b> Its CNN scores saturate near 0 or 1, so 0.02·S_SIFT almost never changes "
     "the ranking: the hybrid equals the CNN alone.",
     "<b>SIFT is the most stable signal on small prints.</b> Its EER rises least as the probe shrinks.",
     "<b>Paper 3's encoder learns ridge structure without labels</b>, and Paper 1's TinySiamese head is a cheap way to "
     "compare two embeddings."])}
<p>So the proposal keeps a fingerprint-pretrained global matcher (Papers 3 + 1), adds richer geometric SIFT evidence
(Paper 2 + RANSAC), and replaces the fixed weight with a <b>learned fusion</b> that decides, per pair, how much to trust
each signal.</p>

<h2>Pipeline</h2>
{figure(fig_dir / "proposed_pipeline.png", "Pipeline of the proposed method")}
{pipeline([("1. Global matcher", "frozen Paper 3 U-Net encoder &rarr; 512-d embedding &rarr; TinySiamese head &rarr; p_g"),
           ("2. Local evidence", "SIFT &rarr; ratio test (one-to-one) &rarr; RANSAC &rarr; 9 features s"),
           ("3. Learned fusion", "XGBoost on [logit p_g, s] &rarr; final score"),
           ("4. Decision", "score &ge; t, t chosen on validation")])}

<h2>How the two branches work</h2>
<h3>Global branch: does the print look like the same finger overall?</h3>
{pipeline([("U-Net encoder", "Paper 3's encoder, pretrained to enhance prints, frozen. It replaces the AlexNet / ResNet "
            "that Paper 1 uses."),
           ("Embedding", "global average pool &rarr; 512 numbers per print"),
           ("TinySiamese head", "Paper 1: the shared twin MLP, then the distance layer [(v&#8321;&minus;v&#8322;)&sup2;, "
            "v&#8321;&#8857;v&#8322;], then one linear layer"),
           ("Global score p_g", "probability that both prints are the same finger")])}
<p>The head is trained on the train split. It sees only one summary vector per print, so it judges overall
similarity but cannot check exactly where details sit.</p>

<h3>Local branch: do specific details line up?</h3>
<div class="grid">
<div class="card"><h3>1. SIFT keypoints</h3>
<ul><li>SIFT finds a few hundred distinctive points in each print: ridge endings, bifurcations, sharp curves.</li>
<li>Each point gets a <b>descriptor</b>: 128 numbers summarising the ridge directions around it.</li>
<li>Descriptors are built to stay the same when a print is rotated, scaled or brighter.</li></ul></div>
<div class="card"><h3>2. Matching</h3>
<ul><li>For every point in print A, find the <b>two closest</b> descriptors in print B.</li>
<li><b>Lowe's ratio test:</b> keep the match only if the best is clearly closer than the second best
(distance &lt; 0.75 &times; second). That throws away ambiguous matches.</li>
<li><b>One-to-one:</b> if several points of A pick the same point of B, only the closest is kept.</li>
<li>Result: a list of "good matches" between the two prints.</li></ul></div>
<div class="card"><h3>3. RANSAC alignment</h3>
<ul><li>Many good matches are still wrong, because ridges look alike everywhere.</li>
<li>If the prints are the same finger, the <b>true</b> matches all agree on one movement that puts print A
on top of print B: a rotation, a shift and a small scale change.</li>
<li><b>RANSAC</b> repeatedly picks 2 random matches, computes the movement they imply, and counts how many
other matches land within 5 px under that movement (<b>inliers</b>). It keeps the movement with the most inliers.</li>
<li>Same finger: many matches agree. Different fingers: only a few agree, by chance.</li></ul></div>
</div>
<p>From this the local branch produces 9 numbers per pair: the number of inliers, the inlier ratio (inliers / good
matches), how much the two prints overlap once aligned, the average descriptor distance of the matches, the number
of good matches, the match score s_sift, and the keypoint counts of both prints.</p>

<h3>Fusion</h3>
<p>The global score and the 9 local numbers go into a small learned model (XGBoost), trained on the separate fusion
split at all four print sizes. It learns, for example, to rely more on the inlier count when the probe is small and
the global score is unsure. Its output is the final score, compared with a threshold chosen on validation.</p>

<h2>Training data and leakage control</h2>
{ul(["<b>Train split</b> (SD 302 &times; 140 people + Neurotechnology + FVC2000 + SOCOFing): Paper 3's U-Net (stage 1) and "
     "the TinySiamese head.",
     "<b>Fusion split</b> (30 other SD 302 people): only the fusion model h, so it learns on scores the global matcher "
     "never saw during training. Every pair appears at 100 / 70 / 50 / 30 % probe size.",
     "<b>Validation split</b> (30 more SD 302 people): early stopping, choice of fusion model, choice of raw vs enhanced "
     "SIFT, and all thresholds.",
     "<b>Test</b> (FVC2002 / FVC2004 DB1&ndash;3 B): touched once, for the numbers below."])}

<h2>Results</h2>
{kpis([(f"{e[50]:.1f} %", f"EER, 50 % partial prints (Paper 2: {p2[50]:.1f} %)"),
       (f"{e[30]:.1f} %", f"EER, 30 % partial prints (Paper 2: {p2[30]:.1f} %)"),
       (f"{frr:.0f} %", f"genuine pairs rejected at FAR 1 % (Paper 2: {frr_p2:.0f} %)"),
       (f"{r.val_eer('proposed'):.1f} %", "EER, validation (SD 302)")])}
<h3>Against the reproduced papers (pooled FVC, EER %)</h3>
{table(cmp)}
{figure(fig_dir / "eer_vs_crop.png", "EER versus probe size for every model")}

<h3>Does the gain grow as prints get smaller?</h3>
{table(gain_t)}
<div class="verdict"><b>Claim:</b> learned fusion of a fingerprint-pretrained global matcher and local SIFT evidence
lowers EER compared with each reproduced paper, and the gain grows as prints get smaller.<br>
<b>Result:</b> holds on partial prints. The proposed method beats every paper at 50 % and 30 % probe size, and its
advantage over Paper 2 grows from {gain[50]:+.1f} to {gain[30]:+.1f} points as the print shrinks. On full and 70 % prints
Paper 2's CNN is still ahead ({-gain[100]:.1f} and {-gain[70]:.1f} points). At a strict threshold (FAR 1 %) the proposed
method is far ahead of every model.</div>

<h3>Per FVC database (full prints, EER %)</h3>
{table(dbs)}

<h2>Ablations</h2>
{table(abl)}
{ul(["<b>Learned vs fixed fusion:</b> Paper 2's 0.02 rule adds nothing to the global score; learning the fusion is what "
     "brings the large gain.",
     "<b>SIFT on raw vs U-Net-enhanced views:</b> enhanced views fail on FVC. The enhancer, trained on SD 302 sensors, "
     "produces idealised ridges that remove the detail SIFT matches. Raw SIFT was chosen on validation, not on test.",
     "<b>Global matcher alone</b> is weak; most of the improvement comes from the geometric SIFT evidence combined by the "
     "learned fusion."])}

<h2>Implementation</h2>
{ul(["Notebook: <code>notebooks/proposed_method.ipynb</code>; config: <code>configs/proposed.yaml</code>.",
     "Shared code: <code>src/models/tinysiamese.py</code>, <code>src/models/unet.py</code>, "
     "<code>src/features/sift.py</code>, <code>src/features/enhanced_views.py</code>, <code>src/models/fusion.py</code>.",
     "Runs: <code>proposed</code> plus ablations <code>proposed_global</code>, <code>proposed_fixed</code>, "
     "<code>proposed_enhsift</code>; all scored by the same <code>Evaluator</code> as the papers.",
     "Pipeline figure: <code>python -m src.eval.pipeline_figure</code>."])}

<h2>Caveats</h2>
{ul(["One run (seed 0); differences of about a point should be read with care.",
     "Paper 3's U-Net saw FVC images without labels during its pretraining (allowed by our protocol).",
     "Thresholds transfer imperfectly from SD 302 validation to the FVC sensors."])}
"""
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Proposed method</title><style>{CSS}{EXTRA_CSS}</style></head>
<body><main>
<nav><a href="paper1_tinysiamese.html">Paper 1</a> <a href="paper2_hybrid_sift.html">Paper 2</a>
<a href="paper3_enh_pretrain.html">Paper 3</a> <a href="datasets.html">Datasets</a> <a href="../README.md">Project README</a></nav>
<header><span class="tag">Our contribution</span>
<h1>Enhancement-pretrained TinySiamese with learned SIFT fusion</h1>
<p>Fingerprint verification on partial prints: combining a fingerprint-pretrained global matcher with geometric
local evidence through a learned fusion.</p></header>
{body}
<footer>Generated by <code>python -m src.eval.proposed_page</code> from <code>results/summary.csv</code>. One run (seed 0);
EER = equal error rate (lower is better, 50 % = chance).</footer>
</main></body></html>
"""


def main():
    paths = Paths()
    out = paths.root / "reports" / "proposed_method.html"
    out.write_text(build(paths))
    print(out)


if __name__ == "__main__":
    main()
