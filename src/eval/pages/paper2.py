"""Paper 2 report page (paper2_hybrid_sift.html). Edit only this file to change the page.

Build all paper pages with: python -m src.eval.paper_pages
"""
from src.core import Paths
from src.eval.pages.common import PAGES, Results, kpis, page, pipeline, table, ul

# Page-local styles (common.py is shared, so extra CSS lives here).
EXTRA_CSS = """
<style>
.lead{font-size:1.08rem;background:var(--surface);border:1px solid var(--line);border-left:4px solid var(--accent);
border-radius:10px;padding:.8em 1em;margin:1em 0}
.howto{color:var(--ink2);font-size:.88rem;margin:.2em 0 .4em}
.rule{display:inline-block;background:var(--code);border-radius:6px;padding:.15em .55em;
font-family:"SF Mono",Menlo,Consolas,monospace;font-size:.92rem;white-space:nowrap}
.branch-label{font-size:.78rem;font-weight:600;color:var(--ink2);text-transform:none;margin:1.2em 0 0}
dl.terms{margin:.6em 0}
dl.terms dt{font-weight:600;margin-top:.6em}
dl.terms dd{margin:.1em 0 0 0;color:var(--ink)}
@media (max-width:520px){.pipeline{flex-direction:column}.pipeline .step{flex:0 0 auto}.pipeline .arrow{transform:rotate(90deg);align-self:center}
.rule{white-space:normal}}
</style>
"""


def build(r: Results, paths: Paths) -> str:
    models = {"paper2_hybrid": "Hybrid (CNN + SIFT)", "paper2_cnn": "CNN only", "paper2_sift": "SIFT only"}
    h = r.history("paper2_hybrid")
    best = h.loc[h["val_eer"].idxmin()] if h is not None else None

    hyb = r.fvc("paper2_hybrid") * 100
    cnn = r.fvc("paper2_cnn") * 100
    sift = r.fvc("paper2_sift") * 100
    frr = r.fvc("paper2_hybrid", "frr@far=0.01")[100] * 100
    gap = (hyb - cnn).abs().max()
    cnn_drop = cnn[30] - cnn[100]
    sift_drop = sift[30] - sift[100]
    best_epoch = f"{int(best['epoch'])}" if best is not None else "–"

    body = EXTRA_CSS + f"""
<p class="lead"><b>In one sentence:</b> two fingerprints are compared in two ways at once (a neural network that
looks at the whole print, and a classic keypoint matcher that looks at small details) and the two scores are
added together with fixed weights.</p>

<h2>1. The problem</h2>
<p>Fingerprint <b>verification</b> answers one question: <i>are these two prints from the same finger?</i>
The system gets two images and must output a score; a high score means "same finger".</p>
<p>This is hard because two scans of the same finger never look identical. The finger is pressed with a different
force, at a different angle, on a different scanner, and sometimes only part of it touches the sensor.</p>

<h2>2. The idea</h2>
<p>Two kinds of matchers make different mistakes:</p>
{ul(["A <b>neural network</b> learns from many example pairs what \"same finger\" looks like overall. "
     "It is good at the big picture (ridge flow, overall pattern).",
     "A <b>keypoint matcher</b> (SIFT) needs no training. It finds small distinctive spots in each print and "
     "checks how many of them have a twin in the other print. It is good at local detail."])}
<p>The paper runs both and combines their scores. The hope is that each one covers some of the other's mistakes.</p>

<h2>3. How it works</h2>
<p class="branch-label">Branch A: the global matcher (Siamese CNN)</p>
{pipeline([("1. Two prints", "both resized to 184 × 184 pixels"),
           ("2. Same CNN twice", "5 small conv blocks turn each print into a stack of feature maps"),
           ("3. Difference", "subtract the two stacks, value by value"),
           ("4. Small classifier", "two dense layers output S_CNN between 0 and 1")])}
<p>"Siamese" means the <b>same</b> network, with the same weights, processes both prints. Each conv block is a
3 × 3 filter, batch normalisation, ReLU and a 2 × 2 pooling step; the number of filters grows 32 → 64 → 64 → 64 → 128.
The output for each print is a set of <b>feature maps</b>: small images that light up where the network sees certain
ridge patterns.</p>
<p>The <b>feature-map difference</b> simply subtracts the two sets of maps. Where the prints agree, the difference is
close to zero; where they disagree, it is large. A dense layer of 1,024 units and a final sigmoid unit turn this
difference into one number, <b>S_CNN</b>: the network's probability that the two prints match.</p>

<p class="branch-label">Branch B: the local matcher (SIFT), run in parallel</p>
{pipeline([("1. Find keypoints", "SIFT picks distinctive spots in each print"),
           ("2. Describe them", "each spot gets a 128-number descriptor"),
           ("3. Match", "nearest neighbours + Lowe's ratio test keep only clear matches"),
           ("4. Score", "S_SIFT = good matches / keypoints of the smaller set")])}
<dl class="terms">
<dt>Keypoint</dt><dd>A small, distinctive spot in the image, such as a corner-like spot where ridges bend or end, that can be
found again even if the print is shifted or rotated.</dd>
<dt>Descriptor</dt><dd>A list of 128 numbers that summarises what the area around a keypoint looks like. Similar
spots give similar descriptors.</dd>
<dt>k-NN matching</dt><dd>For each keypoint in print 1, find the 2 most similar descriptors in print 2
(its 2 nearest neighbours).</dd>
<dt>Lowe's ratio test</dt><dd>Keep a match only if the best neighbour is clearly better than the second best
(distance ratio below 0.75). This throws away ambiguous matches.</dd>
<dt>S_SIFT (our version)</dt><dd>The number of good matches divided by the number of keypoints in the print that has
fewer of them. It is always between 0 and 1.</dd>
</dl>

<p class="branch-label">Fusion: one final score</p>
{pipeline([("S_CNN", "from branch A"), ("S_SIFT", "from branch B"),
           ("Weighted sum", "S = 0.02·S_SIFT + 0.98·S_CNN")])}
<p>The paper fixes the weights by hand: <span class="rule">S = 0.02·S_SIFT + 0.98·S_CNN</span>.
The CNN gets almost all the weight; SIFT acts as a small tie-breaker. If S is above a threshold, the pair is
accepted as "same finger".</p>

<h2>4. What we did</h2>
<p>We rebuilt the model in <code>notebooks/paper2_hybrid_sift.ipynb</code> (settings in
<code>configs/paper2_hybrid_sift.yaml</code>). Where the paper is vague or too expensive, we made a simple,
documented choice (see <code>reports/deviations.md</code>).</p>
{ul(["<b>Training data:</b> NIST SD 302 (each finger scanned on 4–6 different devices), plus Neurotechnology, "
     "FVC2000 and SOCOFing. 75 % of each epoch comes from real multi-scan sources.",
     "<b>Validation:</b> SD 302 people never seen in training; used for early stopping and to pick the threshold.",
     "<b>Test:</b> FVC2002 and FVC2004 (DB1–3, set B), never used for training. One print of each pair is also cut "
     "down to 70, 50 and 30 % of its area to imitate partial prints.",
     "<b>Inputs, 184 × 184:</b> the paper cuts 184 × 184 crops. Some of our images (SOCOFing) are smaller than that, "
     "so we scale every print to fit a 184 × 184 canvas and fill the rest with black, without stretching.",
     "<b>Loss and optimiser:</b> not given in the paper. We use binary cross-entropy (the standard loss for yes/no "
     "outputs) and the Adam optimiser.",
     "<b>Training length:</b> the paper trains for 2,500 epochs. We stop when the validation error has not improved "
     "for 8 epochs (early stopping), which is far cheaper.",
     "<b>Difference:</b> we use the <i>absolute</i> difference of the feature maps, so swapping the two prints gives "
     "the same score.",
     "<b>S_SIFT:</b> the paper does not define it exactly. We use good matches / keypoints of the smaller set, "
     "with each keypoint matched at most once, so it stays between 0 and 1.",
     "<b>Fusion:</b> the paper's fixed 0.02 / 0.98 weights, unchanged."])}

<h2>5. Results</h2>
<p>We report the <b>EER</b> (equal error rate): the error at the threshold where wrongly accepted and wrongly
rejected pairs are equally common. <b>Lower is better; 50 % means guessing.</b></p>
{kpis([(f"{hyb[100]:.1f} %", "EER, full FVC prints"),
       (f"{hyb[30]:.1f} %", "EER, 30 % partial prints"),
       (f"{r.val_eer('paper2_hybrid'):.1f} %", "EER, validation (SD 302)"),
       (f"{frr:.1f} %", "genuine pairs rejected at FAR 1 % (full prints)"),
       (best_epoch, "best epoch (early stopping)")])}

<h3>Results by print size (all FVC test databases together)</h3>
<p class="howto">How to read it: each EER column is a different probe size (100 % = whole print). <b>FRR @ FAR 1 %</b>
is the share of genuine pairs rejected when the threshold lets only 1 % of impostors through; lower is better.
<b>AUC</b> is 1.0 for a perfect matcher and 0.5 for guessing.</p>
{table(r.crop_table(models))}

<h3>Results by test database (full prints, EER %)</h3>
<p class="howto">How to read it: each row is one FVC database (a different sensor). Lower is better. Large
differences between rows show how much the sensor matters.</p>
{table(r.db_table(models))}

<h3>Why the hybrid behaves like the CNN alone</h3>
<p>The hybrid and the CNN on its own differ by at most {gap:.1f} EER points at any print size. The reason is that
the CNN's scores are almost always very close to 0 or to 1. Adding 0.02 × S_SIFT (at most 0.02) to such scores
almost never changes which pair ranks above which, so the final decision is left to the CNN.</p>
<p>SIFT alone is weaker on whole prints ({sift[100]:.1f} % vs {cnn[100]:.1f} % EER), but it loses less when the
print shrinks: from 100 % to 30 % its EER rises by {sift_drop:.1f} points, against {cnn_drop:.1f} points for the CNN.</p>

<h2>6. What we learned</h2>
{ul(["<b>The end-to-end CNN was the strongest of the three reproduced papers on whole prints</b>, but only once it "
     "was trained on real multi-scan data (SD 302). SOCOFing alone, where \"genuine\" pairs are a scan and an edited "
     "copy of it, was not enough.",
     "<b>A fixed 0.02 weight does not let SIFT help.</b> With saturated CNN scores, the hybrid gives the same results "
     "as the CNN alone.",
     "<b>SIFT holds up better on small partial prints.</b> Letting a model <i>learn</i> how to combine the two "
     "scores, instead of fixing the weight by hand, is the starting point of our proposed method."])}
"""
    return page("Hybrid Siamese CNN + SIFT with fixed score fusion", "Paper 2",
                "Chen et al., <i>Electronics</i> 14(9):1807 (2025)", "https://doi.org/10.3390/electronics14091807",
                body, PAGES["paper2"])
