"""Subject-level splits and pair files: data/splits/* is the single source of truth.

Usage:
  python -m src.data.splits            # verify the committed splits (rebuild in memory + compare)
  python -m src.data.splits --write    # write them (refuses if they exist, unless --force)

Protocol:
- train / val / fusion: NIST SD 302 participants (split by participant); SOCOFing, Neurotechnology
  and FVC2000 (all their subjects) optionally add pairs to train only;
- test: FVC2002/2004 DB1-3 B at every crop level, never used for training or thresholds;
- genuine = same finger_id (same subject AND same finger); impostors are drawn within the same
  source and split.
"""
import argparse
import itertools
import json

import numpy as np
import pandas as pd

from src.core import Paths
from src.data.parsers import FvcParser, NeurotechParser, Sd302Parser, SocofingParser

PAIR_COLUMNS = ["img_a", "img_b", "label", "finger_id"]
TRAIN_SPLITS = ("train", "val", "fusion")


class SplitBuilder:
    """Builds subjects.json and every pairs_*.csv from the raw datasets with a fixed seed."""

    def __init__(self, cfg: dict, paths: Paths = Paths()):
        self.cfg, self.paths = cfg, paths
        self.pcfg = cfg["pairs"]
        self.rng = np.random.default_rng(cfg["seed"])

    # -- subject assignment -------------------------------------------------------------------
    def assign_by_ratio(self, subjects, ratios: dict) -> dict:
        subjects = sorted(subjects)
        order = self.rng.permutation(len(subjects))
        out, start = {}, 0
        names = list(ratios)
        for i, name in enumerate(names):
            n = len(subjects) - start if i == len(names) - 1 else round(ratios[name] * len(subjects))
            for j in order[start:start + n]:
                out[subjects[j]] = name
            start += n
        return out

    # -- pairs --------------------------------------------------------------------------------
    def socofing_genuine(self, images: pd.DataFrame) -> pd.DataFrame:
        """All real-vs-altered pairs per finger, plus n random altered-vs-altered pairs."""
        n_alt_alt = self.pcfg["socofing_alt_alt_per_finger"]
        rows = []
        for fid, g in images.groupby("finger_id", sort=True):
            real = g.loc[g["level"] == "Real", "path"].tolist()
            alt = g.loc[g["level"] != "Real", "path"].tolist()
            rows += [(r, a, 1, fid) for r in real for a in alt]
            combos = list(itertools.combinations(alt, 2))
            for i in self.rng.permutation(len(combos))[:n_alt_alt]:
                rows.append((*combos[i], 1, fid))
        return pd.DataFrame(rows, columns=PAIR_COLUMNS)

    @staticmethod
    def all_genuine(images: pd.DataFrame) -> pd.DataFrame:
        """Every within-finger pair (SD 302: impressions of one finger from different devices)."""
        rows = []
        for fid, g in images.groupby("finger_id", sort=True):
            rows += [(a, b, 1, fid) for a, b in itertools.combinations(sorted(g["path"]), 2)]
        return pd.DataFrame(rows, columns=PAIR_COLUMNS)

    def impostors_for(self, pos: pd.DataFrame, pool: pd.DataFrame) -> pd.DataFrame:
        """For each genuine pair, pair img_a with k images of *other* fingers from ``pool``."""
        paths, fids = pool["path"].to_numpy(), pool["finger_id"].to_numpy()
        rows = []
        for a, fid in zip(pos["img_a"], pos["finger_id"]):
            n = 0
            while n < self.pcfg["neg_per_pos"]:
                j = self.rng.integers(len(paths))
                if fids[j] != fid:
                    rows.append((a, paths[j], 0, f"{fid}|{fids[j]}"))
                    n += 1
        return pd.DataFrame(rows, columns=PAIR_COLUMNS).drop_duplicates(subset=["img_a", "img_b"])

    @staticmethod
    def fvc_test(fvc: pd.DataFrame, crop_levels) -> pd.DataFrame:
        """Per DB: all 280 genuine + all 2880 cross-finger impostor pairs, at each crop level."""
        rows = []
        for db, g in fvc.groupby("db", sort=True):
            recs = g.sort_values("path")[["path", "finger_id"]].to_numpy()
            for (pa, fa), (pb, fb) in itertools.combinations(recs, 2):
                rows.append((pa, pb, int(fa == fb), db))
        base = pd.DataFrame(rows, columns=["img_a", "img_b", "label", "db"])
        return pd.concat([base.assign(crop_level=c) for c in crop_levels], ignore_index=True)

    def finalize(self, df: pd.DataFrame, prefix: str) -> pd.DataFrame:
        df = df.iloc[self.rng.permutation(len(df))].reset_index(drop=True)
        df.insert(0, "pair_id", [f"{prefix}_{i:07d}" for i in range(len(df))])
        return df

    def source_pairs(self, images: pd.DataFrame, genuine_fn, source: str) -> pd.DataFrame:
        pos = genuine_fn(images)
        neg = self.impostors_for(pos, images)
        return pd.concat([pos, neg], ignore_index=True).assign(source=source)

    # -- orchestration ------------------------------------------------------------------------
    def build(self) -> dict:
        """Returns {"subjects": {subject: split}, "pairs": {name: DataFrame}}.

        The test file is drawn first, so changing the training data never changes it. The order
        of the remaining random draws is part of the contract: changing it changes the splits.
        """
        raw = self.paths.root / self.cfg["raw_root"]
        fvc = FvcParser(raw, years=tuple(self.cfg["test_fvc_years"])).scan()
        pairs = {"test_fvc": self.finalize(self.fvc_test(fvc, self.cfg["crop_levels"]), "tfvc")}

        sd = Sd302Parser(raw, ppi=self.cfg["sd302_ppi"]).scan()
        subjects = self.assign_by_ratio(sd["subject"].unique(), self.cfg["sd302_split"])
        sd_split = sd["subject"].map(subjects)
        extras = self.extra_train_sources(raw)  # [(images, genuine_fn, source)], train only
        for images, _, _ in extras:
            subjects.update(dict.fromkeys(images["subject"].unique(), "train"))

        for split in TRAIN_SPLITS:
            parts = [self.source_pairs(sd[sd_split == split], self.all_genuine, "sd302")]
            if split == "train":
                parts += [self.source_pairs(images, fn, source) for images, fn, source in extras]
            pairs[split] = self.finalize(pd.concat(parts, ignore_index=True), split)
        return {"subjects": subjects, "pairs": pairs}

    def extra_train_sources(self, raw) -> list:
        """Training-only sources enabled in the config, in a fixed order (part of the split contract)."""
        out = []
        if self.cfg.get("use_socofing"):
            out.append((SocofingParser(raw).scan(), self.socofing_genuine, "socofing"))
        if self.cfg.get("use_neurotech"):
            out.append((NeurotechParser(raw).scan(), self.all_genuine, "neurotech"))
        if self.cfg.get("train_fvc_years"):
            fvc0 = FvcParser(raw, years=tuple(self.cfg["train_fvc_years"])).scan()
            fvc0["subject"] = fvc0["finger_id"]  # FVC gives no person ids: one finger = one subject
            out.append((fvc0, self.all_genuine, "fvc_train"))
        return out

    @staticmethod
    def serialize(result: dict) -> dict[str, str]:
        """File name -> exact file contents."""
        files = {"subjects.json": json.dumps(dict(sorted(result["subjects"].items())), indent=1)}
        files.update({f"pairs_{k}.csv": v.to_csv(index=False) for k, v in result["pairs"].items()})
        return files

    def verify(self) -> list[str]:
        """Rebuild in memory and return the names of committed files that differ (empty = OK)."""
        files = self.serialize(self.build())
        return [n for n, text in files.items() if (self.paths.splits / n).read_text() != text]

    def write(self, force: bool = False) -> dict:
        out = self.paths.splits
        if (out / "subjects.json").exists() and not force:
            raise FileExistsError(f"{out} already has splits; every result depends on them.")
        out.mkdir(parents=True, exist_ok=True)
        result = self.build()
        files = self.serialize(result)
        for stale in out.glob("pairs_*.csv"):  # e.g. a test file from an older protocol
            if stale.name not in files:
                stale.unlink()
        for name, text in files.items():
            (out / name).write_text(text)
        return result


class LeakageChecker:
    """Checks the committed split files against identities parsed from the raw data."""

    PAIR_FILES = (*TRAIN_SPLITS, "test_fvc")

    def __init__(self, paths: Paths = Paths()):
        self.paths = paths
        cfg = paths.config("data.yaml")
        sd = Sd302Parser(paths.raw, ppi=cfg["sd302_ppi"]).scan()
        fvc = FvcParser(paths.raw, years=tuple(cfg["test_fvc_years"])).scan()
        extras = [images for images, _, _ in SplitBuilder(cfg, paths).extra_train_sources(paths.raw)]
        self.fvc_paths = set(fvc["path"])
        self.img_subject = dict(zip(sd["path"], sd["subject"]))
        self.img_finger = {**dict(zip(sd["path"], sd["finger_id"])), **dict(zip(fvc["path"], fvc["finger_id"]))}
        for images in extras:
            self.img_subject.update(zip(images["path"], images["subject"]))
            self.img_finger.update(zip(images["path"], images["finger_id"]))
        self.subjects = json.loads((paths.splits / "subjects.json").read_text())

    def pairs(self, name: str) -> pd.DataFrame:
        return pd.read_csv(self.paths.splits / f"pairs_{name}.csv")

    def check_subject_split(self, name: str) -> None:
        """Both images of every train/val/fusion pair belong to subjects of that split."""
        df = self.pairs(name)
        for col in ("img_a", "img_b"):
            split = df[col].map(self.img_subject).map(self.subjects)
            if not (split == name).all():
                raise AssertionError(f"{name}.{col}: {int((split != name).sum())} images outside '{name}'")

    def check_labels(self, name: str) -> None:
        """label == 1 exactly when both images share a finger_id; no self-pairs; unique ids."""
        df = self.pairs(name)
        same = df["img_a"].map(self.img_finger) == df["img_b"].map(self.img_finger)
        if df["img_a"].map(self.img_finger).isna().any() or df["img_b"].map(self.img_finger).isna().any():
            raise AssertionError(f"{name}: images that no parser knows")
        if not (same.astype(int) == df["label"]).all():
            raise AssertionError(f"{name}: labels do not match finger identity")
        if (df["img_a"] == df["img_b"]).any() or not df["pair_id"].is_unique:
            raise AssertionError(f"{name}: self-pairs or duplicate pair_id")
        if name != "test_fvc" and (df["img_a"].isin(self.fvc_paths).any() or df["img_b"].isin(self.fvc_paths).any()):
            raise AssertionError(f"{name}: FVC test images outside the test file")
        if name == "test_fvc" and not (df["img_a"].isin(self.fvc_paths).all() and df["img_b"].isin(self.fvc_paths).all()):
            raise AssertionError("test_fvc: contains non-FVC images")

    def check_fvc_protocol(self) -> None:
        g = self.pairs("test_fvc").groupby(["db", "crop_level"])["label"].agg(["sum", "size"])
        n_db = len({p.split("/")[0] + p.split("/")[1] for p in self.fvc_paths})
        if not (len(g) == 4 * n_db and (g["sum"] == 280).all() and (g["size"] == 3160).all()):
            raise AssertionError("FVC test file does not follow the 280 + 2880 per DB protocol")

    def check_all(self) -> None:
        for name in TRAIN_SPLITS:
            self.check_subject_split(name)
        for name in self.PAIR_FILES:
            self.check_labels(name)
        self.check_fvc_protocol()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="data.yaml")
    ap.add_argument("--write", action="store_true", help="write the splits (default: verify)")
    ap.add_argument("--force", action="store_true", help="overwrite existing splits")
    args = ap.parse_args()
    paths = Paths()
    builder = SplitBuilder(paths.config(args.config), paths)
    if args.write:
        res = builder.write(force=args.force)
        for k, v in res["pairs"].items():
            print(f"pairs_{k}.csv: {len(v):>7} pairs, {int(v['label'].sum()):>6} genuine")
    else:
        diff = builder.verify()
        if diff:
            raise SystemExit(f"committed splits differ from a fresh build: {diff}")
        print("splits match a fresh build exactly")
    LeakageChecker(paths).check_all()
    print("leakage checks passed")


if __name__ == "__main__":
    main()
