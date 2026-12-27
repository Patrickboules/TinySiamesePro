"""Paper 3 report page (paper3_enh_pretrain.html). Edit only this file to change the page.

Build all paper pages with: python -m src.eval.paper_pages
"""
import pandas as pd

from src.core import Paths
from src.eval.pages.common import PAGES, Results, kpis, page, pipeline, table, ul

# Page-local styles (kept here so common.py stays untouched).
STYLE = """<style>
.lead{font-size:1.08rem;background:var(--surface);border:1px solid var(--line);border-left:4px solid var(--accent);
border-radius:10px;padding:.8em 1em;margin:1.2em 0}
.lead p{margin:0}
.terms{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:10px;margin:.8em 0}
.term{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:.65em .9em;font-size:.92rem}
.term .tt{display:block;font-weight:700;margin-bottom:.15em}
.howto{color:var(--ink2);font-size:.9rem;margin:.2em 0 .4em}
.stage{font-weight:600;margin:1.2em 0 .2em}
.pipeline .step{min-width:0;overflow-wrap:anywhere}
@media (max-width:560px){.pipeline{flex-direction:column}.pipeline .arrow{transform:rotate(90deg);align-self:center}
.step{flex:1 1 auto}.table-wrap th,.table-wrap td{white-space:nowrap}}
code{overflow-wrap:anywhere}
</style>"""


def _term(name: str, text: str) -> str:
    return f'<div class="term"><span class="tt">{name}</span>{text}</div>'


def build(r: Results, paths: Paths) -> str:
    m = "paper3_enh_pretrain"
    cfg = paths.config("paper3_enh_pretrain.yaml")
    size = cfg.get("image_size", 256)
    hidden = cfg.get("head_hidden", 512)
    unet_hist = sorted((paths.interim / "unet").glob("*_history.csv")) if (paths.interim / "unet").exists() else []
    unet_best = pd.read_csv(unet_hist[0])["val_l2"].min() if unet_hist else None
    e = r.fvc(m) * 100
    val = r.val_eer(m)
    gaps = {k: r.fvc(k)[100] * 100 - r.val_eer(k) for k in ("paper1_tinysiamese", "paper2_hybrid", m)}
    gap_note = ("This is the largest gap of the three papers: the" if max(gaps, key=gaps.get) == m else "The")

    body = f"""{STYLE}
<div class="lead"><p><b>In one sentence:</b> first teach a network to <i>clean up</i> fingerprint images, which needs
no labels, then reuse what it learned to decide whether two prints come from the same finger.</p></div>

<h2>The problem</h2>
<p>A verification model must answer one question: are these two prints from the same finger? To learn this, a model
normally needs many prints with <b>identity labels</b> (which person, which finger). Such labels are slow and costly
to collect. Plain fingerprint images without labels are much easier to get.</p>
<p>The paper asks: can we learn useful fingerprint features from unlabelled images first, and only then use a small
labelled set for the actual matching?</p>

<h2>The idea</h2>
<p>To turn a noisy, smudged print into a clean one, a network has to understand ridges: where they go, how far apart
they are, and where they end or split. That is the same knowledge a matcher needs.</p>
<p>So the paper trains in two stages. <b>Stage 1</b> learns to enhance prints (no labels). <b>Stage 2</b> keeps the
part of that network that "understands" the print and puts a small classifier on top that compares two prints.</p>

<h3>Key terms</h3>
<div class="terms">
{_term("U-Net", "An image-to-image network with two halves. The <b>encoder</b> shrinks the image step by step into a "
       "compact summary. The <b>decoder</b> rebuilds a full-size image from that summary.")}
{_term("Degraded &rarr; enhanced", "The input is a print made worse on purpose (blur, noise, smudges). The target is "
       "a clean version of the same print. The network learns to go from one to the other.")}
{_term("Why no labels?", "Both input and target come from the same image. We never need to know whose finger it is, "
       "so any fingerprint image can be used.")}
{_term("Gabor enhancement", "A classical filter (no learning). It measures the local ridge direction and spacing, "
       "then redraws clean ridges that follow them. We use its output as the &ldquo;clean&rdquo; target.")}
{_term("Freezing", "After stage 1 the encoder's weights are locked. Stage 2 only trains the small classifier; the "
       "encoder is used as a fixed feature extractor.")}
{_term("[u, v, |u &minus; v|]", "u and v are the encoder's summaries of the two prints. The classifier sees both, "
       "plus how much they differ number by number, and outputs a same-finger probability.")}
</div>

<h2>How it works</h2>
<p class="stage">Stage 1: learn to enhance (no labels)</p>
{pipeline([("1. Take a print", "any fingerprint image"),
           ("2. Damage it", "add blur, noise, low contrast, smudges"),
           ("3. U-Net", "encoder compresses, decoder rebuilds"),
           ("4. Compare", "with the clean Gabor target; the error is the pixel-wise squared difference (L2)")])}
<p class="stage">Stage 2: learn to match (with labels)</p>
{pipeline([("1. Two prints", "a pair: same finger or not"),
           ("2. Frozen encoder", f"turns each print into {hidden} numbers: u and v"),
           ("3. Combine", "[u, v, |u &minus; v|]"),
           ("4. Small classifier", "3-layer network &rarr; probability of &ldquo;same finger&rdquo;")])}
<p>Stage 2 is trained on pairs where one in four is genuine (same finger) and three are impostors (different fingers),
as in the paper.</p>

<h2>What we did</h2>
<p>We followed the two-stage recipe. Where the paper leaves something open, or where we had to save compute, we made
these choices (all listed in <code>reports/deviations.md</code>):</p>
{ul([f"<b>Smaller images:</b> {size}&times;{size} pixels instead of 512&times;512 (an allowed simplification). "
     "The U-Net has 5 levels.",
     "<b>Clean targets:</b> made with classical Gabor enhancement (<code>src/data/enhance.py</code>).",
     "<b>Damaged inputs:</b> random blur, noise, contrast changes and smudge blotches, plus a small shared rotation, "
     "zoom and shift so input and target still line up.",
     "<b>Pretraining data:</b> all training images, plus FVC images <b>without their labels</b>. This is allowed by "
     "our protocol: the U-Net never sees which prints belong together, but it has seen the test sensors' images.",
     f"<b>Print summary:</b> the encoder's final feature map is averaged over all positions, giving {hidden} numbers "
     "per print.",
     f"<b>Classifier:</b> a 3-layer network ({3 * hidden} &rarr; {hidden} &rarr; {hidden} &rarr; 1). The paper does "
     "not name its loss, so we used binary cross-entropy (the standard loss for yes/no outputs) with the Adam optimiser.",
     "<b>Pairs:</b> 1 genuine : 3 impostor, as in the paper. The two sides of a pair are swapped at random during "
     "training, because [u, v, |u &minus; v|] depends on the order.",
     "Code: <code>notebooks/paper3_enh_pretrain.ipynb</code>, settings in "
     "<code>configs/paper3_enh_pretrain.yaml</code>."])}
<p>We train on NIST SD 302, Neurotechnology, FVC2000 and SOCOFing, pick thresholds on held-out SD 302 people, and test
on FVC2002 and FVC2004 (new sensors the classifier never trained on). For the partial-print tests, the probe print is
cut to 70, 50 or 30 % of its area.</p>

<h2>Results</h2>
<p class="howto">EER (equal error rate) is the point where wrongly accepted and wrongly rejected pairs are equally
common. <b>Lower is better; 50 % means guessing.</b></p>
{kpis([(f"{val:.1f} %", "EER on validation (SD 302, same sensors as training)"),
       (f"{e[100]:.1f} %", "EER on FVC, full prints"),
       (f"{e[30]:.1f} %", "EER on FVC, 30 % partial prints"),
       (f"{unet_best:.4f}" if unet_best is not None else "&ndash;", "Stage 1: best U-Net validation L2 error")])}

<h3>By print size</h3>
<p class="howto">How to read it: each column is the probe size (100 % = full print). FRR @ FAR 1 % is the share of
genuine pairs rejected when only 1 % of impostors are let through (lower is better). AUC: 1.0 is perfect, 0.5 is
guessing.</p>
{table(r.crop_table({m: "Paper 3"}))}

<h3>By test database</h3>
<p class="howto">How to read it: EER on full prints for each FVC database. Each database uses a different sensor.</p>
{table(r.db_table({m: "EER %"}))}

<h2>What we learned</h2>
{ul([f"<b>Good on familiar sensors, weak on new ones.</b> On SD 302 validation the EER is {val:.1f} %, but on FVC "
     f"it is {e[100]:.1f} % for full prints. {gap_note} frozen features do not "
     "carry over well to sensors the classifier never saw.",
     "<b>A likely reason: averaging throws away position.</b> Reducing the whole feature map to one list of numbers "
     "loses where each ridge detail is, and matching depends on that.",
     "<b>Still useful as a building block.</b> Its pretrained encoder is the global matcher in our proposed method, "
     "where a learned fusion with SIFT keypoint matching makes up for its weakness on new sensors."])}
"""
    return page("Enhancement-driven pretraining for fingerprint representation learning", "Paper 3",
                "Gavas et al., VISAPP 2024, arXiv:2402.10847", "https://arxiv.org/abs/2402.10847", body,
                PAGES["paper3_enh_pretrain"])
