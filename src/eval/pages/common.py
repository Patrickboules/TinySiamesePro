"""Shared building blocks for the HTML report pages: CSS, small HTML helpers, measured results, page shell."""
import html
from pathlib import Path

import pandas as pd

from src.core import Paths

CROPS = [100, 70, 50, 30]
DBS = [f"FVC{y}_DB{d}" for y in (2002, 2004) for d in (1, 2, 3)]

CSS = """
:root{--bg:#fcfcfb;--surface:#ffffff;--ink:#0b0b0b;--ink2:#52514e;--line:#e4e3df;--accent:#2a78d6;--good:#13875f;
--warn:#a86f00;--bad:#c23b3b;--code:#f3f2ef}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#1a1a19;--surface:#222221;--ink:#f5f5f3;
--ink2:#c3c2b7;--line:#3a3a37;--accent:#5598e7;--good:#3cc28e;--warn:#e0a63a;--bad:#e66767;--code:#2c2c2a}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",
Helvetica,Arial,sans-serif}
main{max-width:860px;margin:0 auto;padding:32px 16px 64px}
header p{color:var(--ink2);margin:.2em 0}
h1{font-size:1.75rem;line-height:1.25;margin:.2em 0 .3em}
h2{font-size:1.2rem;margin:2.2em 0 .6em;padding-bottom:.3em;border-bottom:1px solid var(--line)}
h3{font-size:1rem;margin:1.4em 0 .4em}
a{color:var(--accent)}
.tag{display:inline-block;font-size:.78rem;font-weight:600;letter-spacing:.02em;color:var(--accent);
border:1px solid var(--line);border-radius:999px;padding:.1em .7em;margin-bottom:.6em}
.pipeline{display:flex;flex-wrap:wrap;gap:8px;align-items:stretch;margin:.8em 0}
.step{flex:1 1 140px;background:var(--surface);border:1px solid var(--line);border-left:3px solid var(--accent);
border-radius:8px;padding:.55em .7em;font-size:.88rem}
.step b{display:block;font-size:.92rem}
.arrow{align-self:center;color:var(--ink2)}
.formula{background:var(--code);border-radius:8px;padding:.7em 1em;font-family:"SF Mono",Menlo,Consolas,monospace;
font-size:.9rem;overflow-x:auto;white-space:pre}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:.8em 1em}
.card h3{margin-top:0}
.card.good h3{color:var(--good)} .card.warn h3{color:var(--warn)} .card.bad h3{color:var(--bad)}
.card ul{margin:.3em 0 0;padding-left:1.1em} .card li{margin:.25em 0}
.table-wrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:.9rem;margin:.6em 0;font-variant-numeric:tabular-nums}
th,td{padding:.45em .6em;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}
th{color:var(--ink2);font-weight:600}
.note{color:var(--ink2);font-size:.88rem}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:.8em 0}
.kpi{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:.7em .9em}
.kpi .v{font-size:1.5rem;font-weight:700;font-variant-numeric:tabular-nums}
.kpi .l{color:var(--ink2);font-size:.82rem}
footer{margin-top:3em;color:var(--ink2);font-size:.82rem}
nav{font-size:.88rem;margin-bottom:1.2em} nav a{margin-right:1em}
"""

PAGES = {
    "paper1_tinysiamese": "paper1_tinysiamese.html",
    "paper2": "paper2_hybrid_sift.html",
    "paper3_enh_pretrain": "paper3_enh_pretrain.html",
}


def esc(x) -> str:
    return html.escape(str(x))


def ul(items) -> str:
    return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def cards(strengths, assumptions, limitations) -> str:
    return ('<div class="grid">'
            f'<div class="card good"><h3>Strengths</h3>{ul(strengths)}</div>'
            f'<div class="card warn"><h3>Assumptions</h3>{ul(assumptions)}</div>'
            f'<div class="card bad"><h3>Limitations</h3>{ul(limitations)}</div></div>')


def pipeline(steps) -> str:
    parts = []
    for i, (title, body) in enumerate(steps):
        if i:
            parts.append('<span class="arrow">&rarr;</span>')
        parts.append(f'<div class="step"><b>{title}</b>{body}</div>')
    return '<div class="pipeline">' + "".join(parts) + "</div>"


def table(df: pd.DataFrame, fmt="{:.1f}") -> str:
    head = "".join(f"<th>{esc(c)}</th>" for c in [df.index.name or ""] + list(df.columns))
    rows = []
    for idx, r in df.iterrows():
        cells = "".join(f"<td>{fmt.format(v) if isinstance(v, (int, float)) else esc(v)}</td>" for v in r)
        rows.append(f"<tr><td>{esc(idx)}</td>{cells}</tr>")
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


class Results:
    """Our measured numbers for one or more model ids."""

    def __init__(self, paths: Paths):
        self.paths = paths
        self.s = pd.read_csv(paths.results / "summary.csv")

    def run(self, model: str) -> str:
        return self.s.loc[self.s["model"] == model, "run"].iloc[0]

    def val_eer(self, model: str) -> float:
        d = self.s[(self.s["model"] == model) & (self.s["testset"] == "val")]
        return d["eer"].iloc[0] * 100

    def fvc(self, model: str, metric: str = "eer", db: str = "all") -> pd.Series:
        d = self.s[(self.s["model"] == model) & (self.s["testset"] == "fvc") & (self.s["db"] == db)]
        return d.set_index("crop_level")[metric].reindex(CROPS)

    def crop_table(self, models: dict) -> pd.DataFrame:
        """Rows: label; columns: EER per probe size, FRR @ FAR 1 % and AUC on full prints (pooled FVC)."""
        rows = {}
        for m, label in models.items():
            e = self.fvc(m) * 100
            rows[label] = {**{f"EER {c} %": e[c] for c in CROPS},
                           "FRR @ FAR 1 % (100 %)": self.fvc(m, "frr@far=0.01")[100] * 100,
                           "AUC (100 %)": f"{self.fvc(m, 'auc')[100]:.3f}"}
        t = pd.DataFrame(rows).T
        t.index.name = "Model"
        return t

    def db_table(self, models: dict) -> pd.DataFrame:
        t = pd.DataFrame({label: [self.fvc(m, db=db)[100] * 100 for db in DBS] for m, label in models.items()},
                         index=[db.replace("_", " ") for db in DBS])
        t.index.name = "FVC database (full prints)"
        return t

    def history(self, model: str) -> pd.DataFrame | None:
        f = self.paths.experiments / self.run(model) / "history.csv"
        return pd.read_csv(f) if f.exists() else None


def kpis(items) -> str:
    return '<div class="kpis">' + "".join(
        f'<div class="kpi"><div class="v">{v}</div><div class="l">{esc(l)}</div></div>' for v, l in items) + "</div>"


def page(title, tag, cite, link, body_html, nav_self) -> str:
    nav = " ".join(f'<a href="{f}">{n}</a>' for n, f in [("Paper 1", PAGES["paper1_tinysiamese"]),
                                                            ("Paper 2", PAGES["paper2"]),
                                                            ("Paper 3", PAGES["paper3_enh_pretrain"])]
                   if f != nav_self)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(title)}</title><style>{CSS}</style></head>
<body><main>
<nav>{nav} <a href="../README.md">Project README</a></nav>
<header><span class="tag">{esc(tag)}</span><h1>{esc(title)}</h1><p>{cite} &middot; <a href="{link}">{link}</a></p></header>
{body_html}
<footer>Generated by <code>python -m src.eval.paper_pages</code> from <code>results/summary.csv</code>.
Our numbers: one run (seed 0); training on NIST SD 302 + Neurotechnology + FVC2000 + SOCOFing; validation on held-out
SD 302 people; test on FVC2002 / FVC2004 DB1&ndash;3 B. EER = equal error rate (lower is better, 50 % = chance).</footer>
</main></body></html>
"""


def our_setup_block() -> str:
    return ul([
        "<b>Train:</b> NIST SD 302 (140 people, each finger on 4&ndash;6 devices) + Neurotechnology + FVC2000 + "
        "SOCOFing; 75 % of every epoch comes from the real-impression sources.",
        "<b>Validation:</b> 30 other SD 302 people (early stopping, thresholds).",
        "<b>Test:</b> FVC2002 / FVC2004 DB1&ndash;3 set B, with the probe cut to 100 / 70 / 50 / 30 % of its area "
        "(zero-padded, never stretched).",
        "Pairs: 1 genuine : 3 impostor; same splits, crops and evaluator for every model.",
    ])
