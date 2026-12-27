"""Paper 1 report page (paper1_tinysiamese.html). Edit only this file to change the page.

Build all paper pages with: python -m src.eval.paper_pages
"""
from src.core import Paths
from src.eval.pages.common import PAGES, Results, kpis, page, pipeline, table, ul

# Page-local styles (appended inside the body so common.CSS stays untouched).
STYLE = """<style>
.lead{font-size:1.08rem;background:var(--surface);border:1px solid var(--line);border-left:4px solid var(--accent);
border-radius:10px;padding:.8em 1em;margin:1em 0}
.how{color:var(--ink2);font-size:.9rem;margin:.2em 0 .4em}
.ex td:nth-child(2),.ex td:nth-child(3),.ex th:nth-child(2),.ex th:nth-child(3){text-align:center}
.ex td:last-child,.ex th:last-child{text-align:left}
.pipeline .step{min-width:0;overflow-wrap:anywhere}
.dl{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:.4em 1.1em 1em}
.dl .lead{border:0;border-left:4px solid var(--accent);border-radius:0;padding:.2em .9em;background:none}
.dl .card{background:var(--bg)}
@media (max-width:520px){.dl{padding:.3em .7em .8em}}
@media (max-width:520px){.pipeline{flex-direction:column}.pipeline .step{flex:none}.pipeline .arrow{transform:rotate(90deg);align-self:center}}
</style>"""


def build(r: Results, paths: Paths) -> str:
    m = "paper1_tinysiamese"
    cfg = paths.config("paper1_tinysiamese.yaml")
    h = r.history(m)
    e = r.fvc(m) * 100
    frr = r.fvc(m, "frr@far=0.01")[100] * 100
    auc = r.fvc(m, "auc")[100]

    n = 4096  # AlexNet penultimate-layer size
    head_weights = (n * n // 2 + n // 2) + (n // 2 * n + n) + (2 * n + 1)

    if h is not None:
        best = h.loc[h["val_eer"].idxmin()]
        best_ep = int(best["epoch"]) + 1  # history counts epochs from 0
        stop_ep = int(h["epoch"].max()) + 1
        last = h.iloc[-1]
        overfit = (f"The best validation score came after epoch {best_ep}. After that the training loss kept falling "
                   f"(from {h['train_loss'].iloc[0]:.2f} to {last['train_loss']:.2f}) while the validation EER got "
                   f"worse ({best['val_eer'] * 100:.1f} % to {last['val_eer'] * 100:.1f} %), so early stopping ended "
                   f"training at epoch {stop_ep}. The head memorises the training pairs instead of learning something "
                   f"that carries over.")
        best_kpi = f"{best_ep}"
    else:
        overfit = "The head reached its best validation score within the first few epochs and then started to overfit."
        best_kpi = "&ndash;"

    lr = f"{cfg['lr']:g}"
    body = f"""{STYLE}
<h2>1. In one sentence</h2>
<p class="lead">Take a network that was already trained on millions of everyday photos, keep it <b>frozen</b>, and train
only a <b>very small</b> Siamese network on top of it to decide whether two images show the same thing.</p>

<h2>2. The problem</h2>
<p>We want <b>fingerprint verification</b>: given two prints, say "same finger" or "different finger".</p>
<p>Deep networks are good at this, but training one from scratch needs a lot of labelled data, a big GPU and a lot of
time. Many projects have none of these.</p>

<h2>3. The idea</h2>
<p>A CNN trained on ImageNet (a large photo dataset) has already learned general visual patterns: edges, curves,
textures. The paper reuses such a CNN as a fixed <b>feature extractor</b>: it turns each image into a long list of
numbers (a <i>feature vector</i>) and is never changed.</p>
<p>Only a tiny network on top is trained. It learns how to <b>compare</b> two feature vectors. Because so little is
trained, training is fast and needs little data. This tiny network is "TinySiamese".</p>
<p class="note">Siamese = two identical copies of the same network (shared weights), one for each image, so both images
are described in exactly the same way.</p>

<h2>4. How it works</h2>
{pipeline([("1. Frozen CNN", "Each print goes through the pre-trained CNN. Out comes a feature vector of n numbers."),
           ("2. Twin MLP", "A small two-layer network (n &rarr; n/2 &rarr; n), the same for both prints, "
                           "squeezes each value into 0&ndash;1. Result: v&#8321; and v&#8322;."),
           ("3. Distance layer", "Compares v&#8321; and v&#8322; feature by feature (next section)."),
           ("4. Decision", "One linear layer + sigmoid gives a score from 0 to 1: the chance it is the same finger.")])}
<p>Training uses pairs of prints labelled "same" or "different", with a balanced number of each. The loss is binary
cross-entropy (it punishes confident wrong answers most) and the optimiser is Adam. The CNN is never updated; only
steps 2&ndash;4 learn.</p>

<h2>5. The distance layer, explained</h2>
<div class="dl">
<p class="lead">This is the heart of TinySiamese: the step that turns two prints into <b>one</b> verdict. It asks two
simple questions about every feature: <i>do the prints disagree?</i> and <i>do both have it?</i></p>
{pipeline([("v&#8321;, v&#8322;", "n numbers per print"),
           ("Disagreement", "(v&#8321; &minus; v&#8322;)&sup2; per feature"),
           ("+ Shared presence", "v&#8321; &times; v&#8322; per feature, next to disagreement"),
           ("Weigh 2n values", "one linear layer + sigmoid &rarr; match probability")])}

<h3>Step 1: what v&#8321; and v&#8322; are</h3>
<p>After the twin MLP, each print is a list of <b>n numbers between 0 and 1</b>, one per learned feature
(n = 4,096 for AlexNet). v&#8321; belongs to the first print, v&#8322; to the second. Near 1 means "this feature is clearly
there", near 0 means "it is not".</p>

<h3>Step 2: two signals for every feature</h3>
<div class="grid">
<div class="card"><h3>(v&#8321; &minus; v&#8322;)&sup2;: disagreement</h3>
<p>"How much do the two prints disagree on this feature?"</p>
<ul><li>0 if both values are the same, big if they differ.</li>
<li>Swapping the prints gives the same result.</li>
<li>Squaring makes big differences count much more than small ones.</li></ul></div>
<div class="card"><h3>v&#8321; &times; v&#8322;: shared presence</h3>
<p>"Is this feature present in <b>both</b> prints?"</p>
<ul><li>Big only if both prints have it.</li>
<li>Near 0 if either print lacks it.</li>
<li>Swapping the prints gives the same result.</li></ul></div>
</div>

<h3>Step 3: why both are needed</h3>
<p>Disagreement alone cannot tell "both prints have this feature" from "neither has it": both give 0. The product tells
them apart. Sharing a distinctive pattern is real evidence of a match; sharing its absence is not.</p>
<div class="table-wrap"><table class="ex"><thead><tr><th>v&#8321;, v&#8322;</th><th>Disagreement</th>
<th>Shared</th><th>Meaning</th></tr></thead><tbody>
<tr><td>0.9, 0.9</td><td>0.00</td><td>0.81</td><td>both have it: points to a match</td></tr>
<tr><td>0.1, 0.1</td><td>0.00</td><td>0.01</td><td>both lack it: says little</td></tr>
<tr><td>0.9, 0.1</td><td>0.64</td><td>0.09</td><td>they differ: points to no match</td></tr>
</tbody></table></div>

<h3>Step 4: from 2n numbers to a decision</h3>
<p>The two signals for all n features are put side by side: 2n numbers (8,192 for AlexNet). The final linear layer
gives <b>each</b> of them its own learned weight, adds them up, and a sigmoid squeezes the total into a probability
between 0 and 1 that the prints come from the same finger.</p>
<p>Training learns <b>which features matter and how much</b>: disagreement on an important feature gets a negative
weight and pushes the score down; shared presence of an important feature gets a positive weight and pushes it up.
So the model learns its own weighted mix of "how different" and "how alike", instead of using a fixed distance with a
hand-picked cut-off.</p>
</div>

<h2>6. What we did</h2>
{ul(["<b>Backbone:</b> a frozen <b>AlexNet</b> trained on ImageNet (from torchvision). Each print is fed in at "
     f"{cfg['image_size']} &times; {cfg['image_size']} pixels and becomes a vector of n = {n:,} numbers. The paper "
     "builds on a frozen pre-trained CNN; our project brief allows AlexNet or ResNet18 for this.",
     f"<b>Head:</b> exactly the paper's twin MLP, distance layer and classifier: about {head_weights / 1e6:.1f} million "
     "trainable weights, while the CNN stays fixed.",
     "<b>Training data:</b> NIST SD 302 (140 people, each finger scanned on 4&ndash;6 different devices), "
     "Neurotechnology, FVC2000 and SOCOFing. Three quarters of every epoch comes from real repeated scans, one quarter "
     "from SOCOFing.",
     "<b>Validation:</b> 30 other SD 302 people, never seen in training. Used to stop training and to pick "
     "the decision threshold.",
     "<b>Test:</b> FVC2002 and FVC2004 (databases 1&ndash;3, set B). To mimic small sensors, one print of each pair is "
     "cut to 100, 70, 50 or 30 % of its area and zero-padded (filled with empty pixels), never stretched.",
     "Pairs are 1 genuine : 3 impostor, identical for every model in the project."])}
<h3>What differs from the paper</h3>
{ul([f"<b>Settings the paper does not give:</b> learning rate {lr}, batch size {cfg['batch_size']}, and early "
     f"stopping when the validation error has not improved for {cfg['patience']} epochs. We chose these.",
     "<b>Balancing:</b> instead of throwing away impostor pairs to get 50/50, we keep all pairs and count each genuine "
     "pair 3 times in the loss. Same effect, more data used.",
     "<b>Pair order:</b> the two prints are swapped at random during training, so the score does not depend on which "
     "print comes first.",
     "<b>Speed:</b> since the CNN never changes, its features are computed once and stored, then reused every epoch."])}
<p class="note">Code: <code>notebooks/paper1_tinysiamese.ipynb</code>, settings: <code>configs/paper1_tinysiamese.yaml</code>,
all changes: <code>reports/deviations.md</code>.</p>

<h2>7. Results</h2>
<p class="how"><b>EER</b> (equal error rate) is the error when false accepts and false rejects are equally common.
Lower is better; 0 % is perfect and 50 % is pure guessing.</p>
{kpis([(f"{e[100]:.1f} %", "EER, full FVC prints"), (f"{e[30]:.1f} %", "EER, 30 % partial prints"),
       (f"{r.val_eer(m):.1f} %", "EER, validation (SD 302)"),
       (best_kpi, "best epoch (early stopping)")])}

<h3>Smaller prints</h3>
<p class="how">Each column is one probe size. FRR @ FAR 1 % = share of genuine pairs rejected when only 1 % of impostors
may get through (lower is better). AUC = how well scores separate genuine from impostor (1 = perfect, 0.5 = guessing).</p>
{table(r.crop_table({m: "TinySiamese (AlexNet)"}))}
<p>The error rises from {e[100]:.1f} % on full prints to {e[30]:.1f} % when only 30 % of the print is left. At a strict
setting the model is close to useless: it rejects {frr:.0f} % of genuine pairs, and its AUC is {auc:.2f}.</p>

<h3>Each test database</h3>
<p class="how">Full prints only. Each FVC database uses a different sensor, so this shows how stable the model is
across devices.</p>
{table(r.db_table({m: "EER %"}))}

<h2>8. What we learned</h2>
{ul(["<b>Photo features are not fingerprint features.</b> ImageNet AlexNet was never trained to tell ridge patterns "
     "apart, and since it is frozen it cannot learn to. In our project this is one of the weakest models on real "
     "prints from different sensors.",
     f"<b>The tiny head overfits fast.</b> {overfit}",
     "<b>More data barely helps.</b> Adding SD 302, Neurotechnology and FVC2000 improved it only a little, because the "
     "bottleneck is the frozen features, not the amount of data. The idea of a small learned comparison head is still "
     "useful: our proposed method keeps the TinySiamese head but puts it on a fingerprint-trained encoder."])}
"""
    return page("TinySiamese: a tiny Siamese network on frozen pre-trained features", "Paper 1",
                "Jarraya et al., arXiv:2307.00578 (2023)", "https://arxiv.org/abs/2307.00578", body,
                PAGES["paper1_tinysiamese"])
