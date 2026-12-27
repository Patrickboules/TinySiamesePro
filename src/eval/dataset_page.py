"""HTML report of the datasets: sources, statistics, splits, and what a single data point looks like.

Usage: python -m src.eval.dataset_page   ->   reports/datasets.html

SD 302 images are never embedded (its licence forbids redistribution); only its counts and shapes are shown.
"""
import base64

import cv2
import numpy as np
import pandas as pd

from src.core import Paths
from src.data.datasets import PairStore, ViewDataset
from src.data.images import ImageLoader, ViewMaker
from src.data.parsers import FvcParser, NeurotechParser, Sd302Parser, SocofingParser
from src.eval.paper_pages import CSS, esc, table

EXTRA_CSS = """
.imgs{display:flex;flex-wrap:wrap;gap:10px;margin:.6em 0}
figure{margin:0;background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:6px;text-align:center}
figure img{display:block;width:150px;height:150px;image-rendering:auto;border-radius:4px;background:#000}
figcaption{font-size:.76rem;color:var(--ink2);margin-top:4px;max-width:150px}
.flow{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:.6em 0}
.flow .step{flex:1 1 150px}
td{white-space:nowrap}
table.shapes td:nth-child(n+4){white-space:normal;min-width:9em}
table.shapes td:nth-child(n+4),table.shapes th:nth-child(n+4){text-align:left}
p code{white-space:nowrap}
code{background:var(--code);padding:.05em .3em;border-radius:4px;font-size:.88em}
.pairrow{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.card p{margin:.3em 0;font-size:.9rem}
.card .role{margin:0;color:var(--accent);font-size:.8rem;font-weight:600}
dl.cols{display:grid;grid-template-columns:max-content 1fr;gap:.25em 1em;font-size:.9rem;margin:.6em 0}
dl.cols dt{font-weight:600} dl.cols dd{margin:0;color:var(--ink2)}
@media (max-width:520px){dl.cols{grid-template-columns:1fr} dl.cols dd{margin-bottom:.4em}}
"""


def png_b64(img: np.ndarray, size: int = 150) -> str:
    """Float [0, 1] or uint8 image -> base64 PNG (resized to a thumbnail)."""
    if img.dtype != np.uint8:
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    h, w = img.shape[:2]  # fit inside size x size, keep the aspect ratio, pad with black
    k = size / max(h, w)
    small = cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    img = np.zeros((size, size), np.uint8)
    y, x = (size - small.shape[0]) // 2, (size - small.shape[1]) // 2
    img[y:y + small.shape[0], x:x + small.shape[1]] = small
    ok, buf = cv2.imencode(".png", img)
    return base64.b64encode(buf.tobytes()).decode()


def fig(img, caption) -> str:
    return f'<figure><img alt="{esc(caption)}" src="data:image/png;base64,{png_b64(img)}"><figcaption>{caption}</figcaption></figure>'


def dataset_stats(paths: Paths) -> pd.DataFrame:
    raw = paths.raw
    soco = SocofingParser(raw).scan()
    sd = Sd302Parser(raw).scan()
    nt = NeurotechParser(raw).scan()
    rows = {}

    def add(name, df, subj, role):
        per_finger = df.groupby("finger_id").size()
        rows[name] = {"Role": role, "Images": len(df), "People / subjects": df[subj].nunique() if subj else "n/a",
                      "Fingers": df["finger_id"].nunique(),
                      "Impressions per finger": f"{per_finger.min()}–{per_finger.max()}" if per_finger.min() != per_finger.max()
                      else str(per_finger.min())}

    add("NIST SD 302 (b + d)", sd, "subject", "train / val / fusion")
    add("Neurotechnology", nt, "subject", "train")
    add("SOCOFing", soco, "subject", "train")
    for y, role in ((2000, "train"), (2002, "test"), (2004, "test")):
        fvc = FvcParser(raw, years=(y,)).scan()
        add(f"FVC{y} DB1–3 B", fvc, None, role)
    t = pd.DataFrame(rows).T
    t.index.name = "Dataset"
    return t


def dataset_cards(stats: pd.DataFrame) -> str:
    """One short plain-words card per dataset; every count comes from the stats table."""
    sd, nt, so = (stats.loc[k] for k in ("NIST SD 302 (b + d)", "Neurotechnology", "SOCOFing"))
    f00, f02, f04 = (stats.loc[f"FVC{y} DB1–3 B"] for y in (2000, 2002, 2004))
    items = [
        ("NIST SD 302 (b + d)", "main training data",
         f"Real fingerprints of {sd['People / subjects']} people. Every finger was captured on several different devices "
         f"(plain, rolled and slap prints), so the same finger appears {sd['Impressions per finger']} times. "
         "We train on most people; validation and fusion use other people from the same set. Its images cannot be "
         "shown here (licence: research only, no redistribution)."),
        ("Neurotechnology (CrossMatch + UareU)", "extra training",
         f"Small free sample sets: {nt['People / subjects']} people, each finger scanned {nt['Impressions per finger']} "
         "times on two scanners. Few people, but many real touches of each finger."),
        ("SOCOFing", "extra training",
         f"{so['People / subjects']} people, but only one real scan per finger plus computer-made alterations "
         "(obliteration, rotation, cuts). Useful extra variety, but on its own it teaches spotting near-duplicates "
         "rather than matching two separate touches."),
        ("FVC2000 DB1–3 B", "extra training",
         f"A classic benchmark: {f00['Fingers'] // 3} fingers &times; {f00['Impressions per finger']} impressions in each "
         "of 3 databases. Used only for extra training."),
        ("FVC2002 + FVC2004 DB1–3 B", "test set",
         f"Same benchmark family, newer sensors: {f02['Fingers'] // 3} fingers &times; {f02['Impressions per finger']} "
         f"impressions per database ({f02['Images'] + f04['Images']:,} images in total). Our test set: never used for "
         "training or for choosing thresholds."),
    ]
    return '<div class="grid">' + "".join(
        f'<div class="card"><h3>{esc(n)}</h3><p class="role">{esc(r)}</p><p>{t}</p></div>' for n, r, t in items) + "</div>"


def split_stats(paths: Paths) -> pd.DataFrame:
    store = PairStore(paths.splits)
    rows = {}
    for name in ("train", "val", "fusion", "test_fvc"):
        d = store.load(name)
        by_src = d.groupby("source").size().to_dict() if "source" in d else {"fvc2002/2004": len(d)}
        rows[name] = {"Pairs": len(d), "Genuine": int(d["label"].sum()), "Impostor": int((1 - d["label"]).sum()),
                      "Sources (pairs)": ", ".join(f"{k}: {v:,}" for k, v in sorted(by_src.items(), key=lambda kv: -kv[1]))}
    t = pd.DataFrame(rows).T
    t.index.name = "Split file"
    return t


def example_pairs(paths: Paths, store: PairStore) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = store.load("test_fvc")
    gen = t[(t["label"] == 1) & (t["crop_level"] == 100)].iloc[0]
    imp = t[(t["label"] == 0) & (t["crop_level"] == 100) & (t["db"] == gen["db"])].iloc[0]
    return gen, imp


def build(paths: Paths) -> str:
    raw, store = paths.raw, PairStore(paths.splits)
    loader = ImageLoader(raw)
    stats, splits = dataset_stats(paths), split_stats(paths)
    gen, imp = example_pairs(paths, store)
    tr = store.load("train")
    row_example = tr[(tr["source"] == "neurotech") & (tr["label"] == 1)].iloc[0]

    # Example prints per dataset (no SD 302 pixels).
    soco = SocofingParser(raw).scan()
    nt = NeurotechParser(raw).scan()
    ex = [(soco[soco["level"] == "Real"]["path"].iloc[0], "SOCOFing, real scan"),
          (soco[soco["level"] == "Hard"]["path"].iloc[0], "SOCOFing, Hard alteration"),
          (nt[nt["db"] == "CrossMatch"]["path"].iloc[0], "Neurotechnology, CrossMatch"),
          (nt[nt["db"] == "UareU"]["path"].iloc[0], "Neurotechnology, UareU")]
    ex += [(f"fvc{y}/DB{d}_B/105_3.tif", f"FVC{y} DB{d}") for y, d in ((2000, 1), (2002, 1), (2002, 3), (2004, 1), (2004, 2))]
    raw_figs = "".join(fig(cv2.imread(str(raw / p), cv2.IMREAD_GRAYSCALE), esc(c)) for p, c in ex)

    # Preprocessing steps on one FVC print.
    p = gen["img_a"]
    vm256 = ViewMaker(256)
    raw_img = cv2.imread(str(raw / p), cv2.IMREAD_GRAYSCALE)
    pre = loader.load(p)
    steps = [fig(raw_img, f"1. raw file<br>{raw_img.shape[0]}×{raw_img.shape[1]} uint8"),
             fig(1 - raw_img.astype(np.float32) / 255, "2. inverted<br>(ridges bright)"),
             fig(pre, "3. contrast stretch<br>1–99th percentile"),
             fig(vm256.make(pre), "4. fit + zero-pad<br>256×256 float32")]

    # Crops of the probe.
    crops = "".join(fig(vm256.make(loader.load(gen["img_b"]), c, 7), f"probe at {c} %") for c in (100, 70, 50, 30))

    # The example pairs.
    pair_html = ""
    for lab, r in (("Genuine pair (label 1)", gen), ("Impostor pair (label 0)", imp)):
        pair_html += (f'<h3>{lab}</h3><div class="pairrow">'
                      + fig(vm256.make(loader.load(r["img_a"])), f"img_a<br>{esc(r['img_a'])}")
                      + fig(vm256.make(loader.load(r["img_b"])), f"img_b<br>{esc(r['img_b'])}") + "</div>")

    # Exact tensor shapes per model (computed, not typed in).
    one = pd.DataFrame({"path": [p], "crop_level": [100], "seed": [0]})
    shapes = {
        "Paper 1 (TinySiamese)": (ViewDataset(one, loader, ViewMaker(224), imagenet=True)[0].shape,
                                  "ImageNet-normalised, grey copied to 3 channels", "4096-d AlexNet feature per print"),
        "Paper 2 (CNN + SIFT)": (ViewDataset(one, loader, ViewMaker(184), imagenet=False)[0].shape,
                                 "values 0–1", "128×5×5 feature map → 3200-d; SIFT on the same 184 px view"),
        "Paper 3 (U-Net + MLP)": (ViewDataset(one, loader, ViewMaker(256), imagenet=False)[0].shape,
                                  "values 0–1", "512×16×16 bottleneck → 512-d embedding"),
        "Proposed method": (ViewDataset(one, loader, ViewMaker(256), imagenet=False)[0].shape,
                            "values 0–1", "512-d embedding + 9 SIFT/RANSAC features"),
    }
    shape_rows = "".join(
        f"<tr><td>{esc(k)}</td><td><code>({', '.join(map(str, s))})</code></td><td><code>(2, {', '.join(map(str, s))})</code></td>"
        f"<td>{esc(n)}</td><td>{esc(f)}</td></tr>" for k, (s, n, f) in shapes.items())

    csv_cols = ["pair_id", "img_a", "img_b", "label", "finger_id", "source"]
    row_html = "".join(f"<tr><td><code>{c}</code></td><td><code>{esc(row_example[c])}</code></td></tr>" for c in csv_cols)
    te = store.load("test_fvc")
    n_db, n_crop = te["db"].nunique(), te["crop_level"].nunique()
    per_db = te[te["crop_level"] == te["crop_level"].max()].groupby("db")["label"].agg(["sum", "size"]).iloc[0]
    n_gen, n_imp = int(per_db["sum"]), int(per_db["size"] - per_db["sum"])

    body = f"""
<h2>Datasets at a glance</h2>
<p>We train on a mix of real fingerprints (SD 302, Neurotechnology, FVC2000) and SOCOFing's computer-altered prints.
Validation and fusion use SD 302 people who are not in training. The test set is FVC2002 + FVC2004, which is never
used for training or for choosing thresholds.</p>
{table(stats, fmt="{:,.0f}")}
<p class="note">All images are about 500 ppi (dots per inch), so prints from different datasets have a similar scale.
SD 302 counts use single-finger images only; whole four-finger slaps and 1000 ppi images are left out.</p>

<h3>What the columns mean</h3>
<dl class="cols">
<dt>Role</dt><dd>What we use the dataset for: training, validation / fusion, or testing.</dd>
<dt>Images</dt><dd>Number of fingerprint image files we use.</dd>
<dt>People / subjects</dt><dd>Number of different people (n/a for FVC, which does not say who gave which finger).</dd>
<dt>Fingers</dt><dd>Number of different fingers; each finger is one identity to match.</dd>
<dt>Impressions per finger</dt><dd>How many times each finger was captured. An <b>impression</b> is one separate
capture of a finger: the finger touches the sensor once and gives one image.</dd>
</dl>

<h3>The datasets in plain words</h3>
{dataset_cards(stats)}

<h2>Example prints (raw files)</h2>
<div class="imgs">{raw_figs}</div>
<p class="note">SD 302 images are not shown: its licence (biometrics research only, no redistribution) does not allow
copying them into this report.</p>

<h2>Splits and pairs</h2>
{table(splits, fmt="{:,.0f}")}
<p class="note">Splits are made by person: nobody appears in more than one of train / val / fusion. The pair files
hold 1 genuine pair for every 3 impostor pairs. The FVC test file holds, for each database, all {n_gen:,} genuine pairs and
{n_imp:,} impostor pairs (different fingers), repeated at {n_crop} probe sizes: {n_db} databases &times;
{n_gen + n_imp:,} &times; {n_crop} = {len(te):,} pairs. <code>python -m src.data.splits</code> rebuilds every file from the raw data and checks that it matches exactly.</p>

<h2>What a single data point is</h2>
<p>One data point is a <b>pair of prints plus a label</b>. The label is 1 if both prints come from the same finger of
the same person (a genuine pair) and 0 if not (an impostor pair). It is one row of a pair file:</p>
<div class="table-wrap"><table><thead><tr><th>column</th><th>value (one real training row)</th></tr></thead><tbody>{row_html}</tbody></table></div>
<p class="note">Test rows add <code>db</code> (e.g. FVC2004_DB1) and <code>crop_level</code> (100 / 70 / 50 / 30). Paths are
relative to <code>data/raw/</code>.</p>
{pair_html}

<h3>From file to network input</h3>
<div class="imgs">{"".join(steps)}</div>
<ol>
<li>Read the file as 8-bit greyscale (SOCOFing's constant 2–4 px frame is trimmed).</li>
<li>Invert, so ridges are bright and the background is close to 0.</li>
<li>Stretch the contrast (1st to 99th percentile), so prints from all sensors look alike.</li>
<li>Shrink the print until its longer side fits the model's input size (shape kept), then centre it on a black square.</li>
</ol>

<h3>Partial prints (test probes)</h3>
<div class="imgs">{crops}</div>
<p class="note">Only the probe (<code>img_b</code>) is cropped; the enrolled print (<code>img_a</code>) stays whole.
The crop keeps its original scale and the rest is filled with black (zero-padding); it is never stretched. Where the
crop sits is random but fixed for each pair (seeded from <code>pair_id</code>), so every model sees exactly the same
crops.</p>

<h3>Tensor shape of one data point, per model</h3>
<div class="table-wrap"><table class="shapes"><thead><tr><th>Model</th><th>one print</th><th>one pair</th><th>values</th><th>after the encoder</th></tr></thead>
<tbody>{shape_rows}</tbody></table></div>
<p class="note">Shapes are channels &times; height &times; width, computed by running the real data pipeline. A training
batch adds one more dimension in front, e.g. (256, 2, 3, 224, 224) for Paper 1. Each pair's label is one number:
0.0 or 1.0.</p>
"""
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Datasets and data points</title><style>{CSS}{EXTRA_CSS}</style></head>
<body><main>
<nav><a href="paper1_tinysiamese.html">Paper 1</a> <a href="paper2_hybrid_sift.html">Paper 2</a>
<a href="paper3_enh_pretrain.html">Paper 3</a> <a href="../README.md">Project README</a></nav>
<header><span class="tag">Data</span><h1>Datasets and what a single data point looks like</h1>
<p>Fingerprint verification: are two prints from the same finger?</p></header>
{body}
<footer>Generated by <code>python -m src.eval.dataset_page</code> from <code>data/raw</code> and <code>data/splits</code>.</footer>
</main></body></html>
"""


def main():
    paths = Paths()
    out = paths.root / "reports" / "datasets.html"
    out.write_text(build(paths))
    print(out)


if __name__ == "__main__":
    main()
