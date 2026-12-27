"""Comparison tables and figures across models, built only from results/summary.csv and run score files.

Colours follow a validated categorical palette in fixed slot order (identity follows the model, never
its rank); the heatmap uses a single-hue sequential ramp. Every multi-series figure has a legend, and
line charts are also direct-labelled, so identity never relies on colour alone.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import norm

from src.core import Paths
from src.data.datasets import PairStore
from src.eval.metrics import VerificationMetrics

# model id -> (display label, categorical slot colour). Order = fixed slot order.
MODELS = {
    "paper1_tinysiamese": ("P1 TinySiamese", "#2a78d6"),
    "paper2_cnn": ("P2 CNN only", "#eb6834"),
    "paper2_sift": ("P2 SIFT only", "#1baf7a"),
    "paper2_hybrid": ("P2 hybrid (0.02·SIFT)", "#eda100"),
    "paper3_enh_pretrain": ("P3 enh. pretraining", "#e87ba4"),
    "proposed": ("Proposed method", "#008300"),
}
ABLATIONS = {
    "proposed": "Proposed: learned fusion, SIFT on raw views",
    "proposed_enhsift": "SIFT on U-Net-enhanced views instead",
    "proposed_fixed": "Paper 2 fixed rule (0.02) instead of learned fusion",
    "proposed_global": "Global matcher only (no SIFT)",
}
TEXT, TEXT_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CROPS = [100, 70, 50, 30]


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)
    ax.title.set_color(TEXT)


class ResultsReport:
    def __init__(self, paths: Paths = Paths(), models: dict = MODELS):
        self.paths = paths
        self.summary = pd.read_csv(paths.results / "summary.csv")
        self.models = {m: v for m, v in models.items() if m in set(self.summary["model"])}
        self.summary = self.summary[self.summary["model"].isin(self.models)]
        self.figures = paths.results / "figures"

    # -- tables -------------------------------------------------------------------------------
    def label(self, model: str) -> str:
        return self.models[model][0]

    def _agg(self, df: pd.DataFrame, index: list, metric: str, scale: float) -> pd.DataFrame:
        g = df.groupby(["model"] + index)[metric].agg(["mean", "std", "count"])
        g[["mean", "std"]] *= scale
        return g

    def _fmt(self, g: pd.DataFrame, decimals: int) -> pd.DataFrame:
        cell = g["mean"].round(decimals).map(f"{{:.{decimals}f}}".format) + " ± " + \
            g["std"].fillna(0).round(decimals).map(f"{{:.{decimals}f}}".format)
        t = cell.unstack("model")[list(self.models)]
        return t.rename(columns=self.label)

    def seeds(self) -> pd.Series:
        return self.summary.groupby("model")["seed"].nunique().rename(index=self.label)

    def main_table(self, decimals: int = 2) -> pd.DataFrame:
        """EER % (mean ± std over seeds): SOCOFing test and pooled FVC per crop level."""
        s = self.summary
        rows = pd.concat([
            s[(s["testset"] == "socofing") & (s["difficulty"] == "all")].assign(condition="SOCOFing test"),
            *[s[(s["testset"] == "fvc") & (s["db"] == "all") & (s["crop_level"] == c)]
              .assign(condition=f"FVC crop {c}%") for c in CROPS],
        ])
        t = self._fmt(self._agg(rows, ["condition"], "eer", 100), decimals)
        return t.loc[["SOCOFing test"] + [f"FVC crop {c}%" for c in CROPS]]

    def socofing_table(self, decimals: int = 2) -> pd.DataFrame:
        s = self.summary[self.summary["testset"] == "socofing"]
        t = self._fmt(self._agg(s, ["difficulty"], "eer", 100), decimals)
        return t.loc[["Easy", "Medium", "Hard", "all"]]

    def fvc_db_means(self, crop: int = 100) -> pd.DataFrame:
        s = self.summary[(self.summary["testset"] == "fvc") & (self.summary["db"] != "all")
                         & (self.summary["crop_level"] == crop)]
        return (s.groupby(["db", "model"])["eer"].mean() * 100).unstack("model")[list(self.models)]

    def operating_points(self, crop: int = 100) -> pd.DataFrame:
        """FRR at FAR 1 % / 0.1 % and AUC on pooled FVC, plus FRR/FAR at the val-chosen 1 % threshold."""
        s = self.summary[(self.summary["testset"] == "fvc") & (self.summary["db"] == "all")
                         & (self.summary["crop_level"] == crop)]
        cols = {"frr@far=0.01": "FRR @ FAR 1 %", "frr@far=0.001": "FRR @ FAR 0.1 %", "auc": "AUC",
                "far@val_thr_far=0.01": "test FAR @ val thr (1 %)",
                "frr@val_thr_far=0.01": "test FRR @ val thr (1 %)"}
        t = s.groupby("model")[list(cols)].mean().rename(columns=cols)
        return t.loc[list(self.models)].rename(index=self.label)

    # -- figures ------------------------------------------------------------------------------
    def plot_eer_vs_crop(self, ax=None):
        """Pooled FVC EER vs crop level, mean ± std over seeds, direct-labelled."""
        ax = ax or plt.subplots(figsize=(7.5, 4.5))[1]
        s = self.summary[(self.summary["testset"] == "fvc") & (self.summary["db"] == "all")]
        g = self._agg(s, ["crop_level"], "eer", 100)
        x = np.arange(len(CROPS))
        ends = []
        for m, (lab, col) in self.models.items():
            gm = g.loc[m].reindex(CROPS)
            ax.errorbar(x, gm["mean"], yerr=gm["std"].fillna(0), color=col, lw=2, marker="o", ms=7,
                        mec=SURFACE, mew=1.5, capsize=3, label=lab, zorder=3)
            ends.append((gm["mean"].iloc[-1], lab, col))
        # direct labels at the right end, nudged apart so they never collide
        ends.sort()
        ys = [e[0] for e in ends]
        for i in range(1, len(ys)):
            ys[i] = max(ys[i], ys[i - 1] + 1.1)
        for (y0, lab, col), y in zip(ends, ys):
            ax.annotate(lab, (x[-1], y0), xytext=(x[-1] + 0.12, y), color=TEXT_2, fontsize=8.5,
                        va="center", arrowprops=dict(arrowstyle="-", color=col, lw=1))
        ax.axhline(50, color=TEXT_2, lw=1, ls=(0, (4, 3)))
        ax.text(-0.1, 50.4, "chance (50 %)", color=TEXT_2, fontsize=8)
        ax.set_xticks(x, [f"{c}%" for c in CROPS])
        ax.set_xlim(-0.2, len(CROPS) - 1 + 1.3)
        ax.set_xlabel("probe size (% of print area kept)")
        ax.set_ylabel("EER on pooled FVC (%)  ↓ better")
        ax.set_title("FVC equal error rate vs partial-print size", fontsize=11, loc="left")
        style_axes(ax)
        ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=3,
                  labelcolor=TEXT_2)
        return ax

    def plot_db_heatmap(self, crop: int = 100, ax=None):
        """EER % per FVC database and model (single-hue sequential ramp; darker = worse)."""
        t = self.fvc_db_means(crop)
        ax = ax or plt.subplots(figsize=(8, 3.6))[1]
        cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
        im = ax.imshow(t.to_numpy(), cmap=cmap, vmin=10, vmax=60, aspect="auto")
        for i in range(t.shape[0]):
            for j in range(t.shape[1]):
                v = t.iat[i, j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=9,
                        color="white" if v > 38 else TEXT)
        ax.set_xticks(range(t.shape[1]), [self.label(m) for m in t.columns], rotation=20, ha="right")
        ax.set_yticks(range(t.shape[0]), [d.replace("_", " ") for d in t.index])
        ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"EER % per FVC database, crop {crop}% (mean over seeds)", fontsize=11, loc="left",
                     color=TEXT)
        cb = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
        cb.set_label("EER %  (darker = worse)", color=TEXT_2, fontsize=9)
        cb.ax.tick_params(colors=TEXT_2, labelsize=8)
        cb.outline.set_visible(False)
        return ax

    # -- curves from kept runs ----------------------------------------------------------------
    def kept_runs(self) -> dict:
        """Model -> run folder still on disk (one kept seed per model)."""
        out = {}
        for m in self.models:
            dirs = sorted(d for d in self.paths.experiments.glob(f"{m}_*") if (d / "scores_test.csv").exists())
            if dirs:
                out[m] = dirs[-1]
        return out

    def run_scores(self, run: Path, crop: int) -> pd.DataFrame:
        test = PairStore(self.paths.splits).load("test_fvc")
        test = test[test["crop_level"] == crop]
        return test.merge(pd.read_csv(run / "scores_test.csv"), on="pair_id")

    def plot_det(self, crop: int = 100, ax=None):
        """DET curves (FRR vs FAR on normal-deviate axes) on pooled FVC for each kept run."""
        ax = ax or plt.subplots(figsize=(5.5, 5))[1]
        ticks = np.array([0.001, 0.01, 0.05, 0.2, 0.5, 0.8])
        for m, run in self.kept_runs().items():
            d = self.run_scores(run, crop)
            vm = VerificationMetrics(d["label"], d["score"])
            far, frr = np.clip(vm.far, 1e-4, 1 - 1e-4), np.clip(vm.frr, 1e-4, 1 - 1e-4)
            lab, col = self.models[m]
            seed = run.name.split("_")[-2]
            ax.plot(norm.ppf(far), norm.ppf(frr), color=col, lw=2, label=f"{lab} (seed {seed})")
        lim = norm.ppf([5e-4, 0.95])
        ax.plot(lim, lim, color=TEXT_2, lw=1, ls=(0, (4, 3)))
        ax.text(lim[1] - 0.1, lim[1] - 0.35, "EER line", color=TEXT_2, fontsize=8, ha="right")
        ax.set_xticks(norm.ppf(ticks), [f"{t:g}" for t in ticks * 100])
        ax.set_yticks(norm.ppf(ticks), [f"{t:g}" for t in ticks * 100])
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_xlabel("FAR (%)")
        ax.set_ylabel("FRR (%)")
        ax.set_title(f"DET, pooled FVC crop {crop}%", fontsize=11, loc="left")
        style_axes(ax)
        ax.legend(frameon=False, fontsize=8, loc="lower left", labelcolor=TEXT_2)
        return ax

    def plot_score_distributions(self, model: str, crops=(100, 30)):
        """Genuine vs impostor score histograms for one kept run (e.g. to show CNN saturation)."""
        run = self.kept_runs()[model]
        fig, axes = plt.subplots(1, len(crops), figsize=(4.5 * len(crops), 3.2), sharey=False)
        for ax, c in zip(np.atleast_1d(axes), crops):
            d = self.run_scores(run, c)
            bins = np.linspace(0, 1, 41)
            ax.hist(d.loc[d["label"] == 0, "score"], bins=bins, color="#9ec5f4", label="impostor",
                    density=True, edgecolor=SURFACE, linewidth=1)
            ax.hist(d.loc[d["label"] == 1, "score"], bins=bins, color="#eb6834", alpha=0.75, label="genuine",
                    density=True, edgecolor=SURFACE, linewidth=1)
            ax.set_title(f"{self.label(model)}, FVC crop {c}%", fontsize=10, loc="left")
            ax.set_xlabel("score")
            ax.set_yscale("log")
            style_axes(ax)
            ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_2)
        fig.tight_layout()
        return fig

    def save(self, fig, name: str) -> Path:
        self.figures.mkdir(parents=True, exist_ok=True)
        path = self.figures / f"{name}.png"
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
        return path


FVC_AVG = "FVC average"


def simple_table(report: "ResultsReport") -> pd.DataFrame:
    """One row per model: validation EER and FVC EER per probe size plus their average
    (%, lower is better), sorted best first by the FVC average."""
    s = report.summary
    rows = {}
    for m, (lab, _) in report.models.items():
        d = s[s["model"] == m]
        row = {"Validation": d[d["testset"] == "val"]["eer"].mean() * 100}
        for c in CROPS:
            row[f"FVC {c}%"] = d[(d["testset"] == "fvc") & (d["db"] == "all") & (d["crop_level"] == c)]["eer"].mean() * 100
        row[FVC_AVG] = np.mean([row[f"FVC {c}%"] for c in CROPS])
        rows[lab] = row
    return pd.DataFrame(rows).T.sort_values(FVC_AVG).round(1)


def per_db_average(summary: pd.DataFrame, dbs) -> pd.Series:
    """Mean over the given FVC databases and all 4 crop levels of the per-database EER (%), per model."""
    s = summary[(summary["testset"] == "fvc") & summary["db"].isin(dbs)]
    return s.groupby("model")["eer"].mean() * 100


def before_after(report: "ResultsReport", before_csv) -> pd.DataFrame:
    """Same models, old (SOCOFing-only) vs current training data, on the FVC databases both test on."""
    old = pd.read_csv(before_csv)
    common = sorted((set(old.loc[old["testset"] == "fvc", "db"])
                     & set(report.summary.loc[report.summary["testset"] == "fvc", "db"])) - {"all"})
    t = pd.DataFrame({"before (SOCOFing only)": per_db_average(old, common),
                      "now (SD 302 + SOCOFing)": per_db_average(report.summary, common)})
    t = t.loc[[m for m in report.models if m in t.index]]
    t["change"] = t.iloc[:, 1] - t.iloc[:, 0]
    t.index = [report.label(m) for m in t.index]
    t.attrs["dbs"] = common
    return t.round(1)


def plot_ranking(report: "ResultsReport", ax=None):
    """Horizontal bars of the FVC average EER, best at the top; colour = model identity."""
    t = simple_table(report)
    ax = ax or plt.subplots(figsize=(7, 3))[1]
    colours = {lab: col for lab, col in report.models.values()}
    y = np.arange(len(t))[::-1]
    ax.barh(y, t[FVC_AVG], color=[colours[l] for l in t.index], height=0.6, edgecolor=SURFACE, linewidth=2)
    for yi, v in zip(y, t[FVC_AVG]):
        ax.text(v + 0.4, yi, f"{v:.1f} %", va="center", color=TEXT, fontsize=9)
    ax.set_yticks(y, t.index)
    ax.set_xlim(0, 55)
    ax.set_xlabel("average EER on FVC (9 databases, 4 probe sizes); 50 % = chance  \u2190 better")
    ax.set_title("Which model is best on real fingerprints?", fontsize=11, loc="left")
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    return ax


def ablation_table(paths: Paths) -> pd.DataFrame:
    """Pooled FVC EER (%) per probe size, FRR at FAR = 1 % on full prints, and validation EER per proposed variant."""
    s = pd.read_csv(paths.results / "summary.csv")
    rows = {}
    for m, label in ABLATIONS.items():
        d = s[s["model"] == m]
        if d.empty:
            continue
        fvc = d[(d["testset"] == "fvc") & (d["db"] == "all")].set_index("crop_level")
        rows[label] = {"Validation": d[d["testset"] == "val"]["eer"].mean() * 100,
                       **{f"FVC {c}%": fvc.loc[c, "eer"] * 100 for c in CROPS},
                       "FRR @ FAR 1 % (FVC 100%)": fvc.loc[100, "frr@far=0.01"] * 100}
    return pd.DataFrame(rows).T.round(1)


def operating_point_table(report: "ResultsReport") -> pd.DataFrame:
    """FRR at FAR = 1 % and 0.1 % and AUC on full FVC prints, best first."""
    s = report.summary[(report.summary["testset"] == "fvc") & (report.summary["db"] == "all")
                       & (report.summary["crop_level"] == 100)]
    t = s.groupby("model")[["frr@far=0.01", "frr@far=0.001", "auc"]].mean()
    t = t.loc[[m for m in report.models if m in t.index]].rename(index=report.label)
    t.columns = ["FRR @ FAR 1 %", "FRR @ FAR 0.1 %", "AUC"]
    t[["FRR @ FAR 1 %", "FRR @ FAR 0.1 %"]] *= 100
    return t.sort_values("FRR @ FAR 1 %").round(3)
