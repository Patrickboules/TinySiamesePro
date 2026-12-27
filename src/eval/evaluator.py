"""Single evaluation entry point for every model.

A run folder must contain:
  config.yaml       with at least ``model`` and ``seed``
  scores_val.csv    pair_id, score   (pairs_val.csv; used only to pick thresholds)
  scores_test.csv   pair_id, score   (pairs_test_fvc.csv and/or pairs_test_socofing.csv)

Usage: python -m src.eval.evaluator --run experiments/<run>
Writes <run>/metrics.json and upserts rows into results/summary.csv.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from src.core import Paths
from src.data.datasets import PairStore
from src.eval.metrics import VerificationMetrics


class Evaluator:
    FAR_TARGETS = (0.001, 0.01)
    SHOW = ["testset", "db", "crop_level", "difficulty", "eer", "auc", "frr@far=0.01", "frr@far=0.001"]

    def __init__(self, paths: Paths = Paths(), summary: Path | None = None):
        self.paths = paths
        self.pairs = PairStore(paths.splits)
        self.summary_file = summary or paths.results / "summary.csv"

    @staticmethod
    def join_scores(path: Path, pairs: pd.DataFrame) -> pd.DataFrame:
        s = pd.read_csv(path)
        if s["pair_id"].duplicated().any():
            raise ValueError(f"{path}: duplicate pair_id")
        df = pairs.merge(s[["pair_id", "score"]], on="pair_id", how="inner")
        if len(df) != len(s):
            raise ValueError(f"{path}: {len(s) - len(df)} pair_ids not found in the split files")
        return df

    def val_thresholds(self, val: pd.DataFrame) -> dict:
        m = VerificationMetrics(val["label"], val["score"])
        th = {"eer": m.eer()[1]}
        for f in self.FAR_TARGETS:
            th[f"far={f:g}"] = m.threshold_at_far(f)
        return th

    def group_metrics(self, df: pd.DataFrame, thresholds: dict) -> dict:
        m = VerificationMetrics(df["label"], df["score"])
        out = m.summary(self.FAR_TARGETS)
        for name, t in thresholds.items():
            r = m.rates_at(t)
            out[f"far@val_thr_{name}"] = r["far"]
            out[f"frr@val_thr_{name}"] = r["frr"]
        return out

    @staticmethod
    def test_groups(test: pd.DataFrame):
        """Yield (testset, db, crop_level, difficulty, frame) for every reported breakdown."""
        fvc = test[test["pair_id"].str.startswith("tfvc_")]
        for crop, g in fvc.groupby("crop_level"):
            yield "fvc", "all", int(crop), "all", g
            for db, gg in g.groupby("db"):
                yield "fvc", db, int(crop), "all", gg
        soco = test[test["pair_id"].str.startswith("tsoco_")]
        if len(soco):
            yield "socofing", "SOCOFing", 100, "all", soco
            for diff, g in soco.groupby("difficulty"):
                yield "socofing", "SOCOFing", 100, diff, g

    def evaluate(self, run: Path) -> pd.DataFrame:
        run = Path(run)
        cfg = yaml.safe_load(open(run / "config.yaml"))
        val = self.join_scores(run / "scores_val.csv", self.pairs.load("val"))
        test = self.join_scores(run / "scores_test.csv", self.pairs.load_test())

        th = self.val_thresholds(val)
        rows = [{"testset": "val", "db": "val", "crop_level": 100, "difficulty": "all",
                 **self.group_metrics(val, th)}]
        for testset, db, crop, diff, g in self.test_groups(test):
            rows.append({"testset": testset, "db": db, "crop_level": crop, "difficulty": diff,
                         **self.group_metrics(g, th)})
        res = pd.DataFrame(rows)
        res.insert(0, "run", run.name)
        res.insert(1, "model", cfg["model"])
        res.insert(2, "seed", cfg["seed"])

        with open(run / "metrics.json", "w") as f:
            json.dump({"val_thresholds": th, "results": res.to_dict("records")}, f, indent=1)
        self.upsert_summary(res)
        return res

    def upsert_summary(self, res: pd.DataFrame) -> None:
        self.summary_file.parent.mkdir(parents=True, exist_ok=True)
        if self.summary_file.exists():
            old = pd.read_csv(self.summary_file)
            res = pd.concat([old[~old["run"].isin(res["run"])], res], ignore_index=True)
        res.to_csv(self.summary_file, index=False)

    @classmethod
    def headline(cls, res: pd.DataFrame) -> pd.DataFrame:
        """Val, pooled FVC per crop level, and SOCOFing per difficulty."""
        return res[res["db"].isin(["val", "all", "SOCOFing"])][cls.SHOW]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    res = Evaluator().evaluate(ap.parse_args().run)
    print(Evaluator.headline(res).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
