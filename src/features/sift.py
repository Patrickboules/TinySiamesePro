"""SIFT matching between two views: Paper 2's S_SIFT and the proposed method's feature vector.

For each pair: SIFT keypoints on both views -> 2-NN matching with Lowe's ratio test -> RANSAC
partial-affine fit (rotation, translation, uniform scale) on the good matches.
"""
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from src.data.datasets import PairStore
from src.data.images import ImageLoader, ViewMaker

FEATURES = ["n_kp_a", "n_kp_b", "n_good", "s_sift", "n_inliers", "inlier_ratio",
            "mean_desc_dist", "overlap_area"]


class SiftMatcher:
    def __init__(self, ratio: float = 0.75, ransac_thresh: float = 5.0, min_matches: int = 3,
                 mask_thresh: float = 0.05):
        self.ratio, self.ransac_thresh = ratio, ransac_thresh
        self.min_matches, self.mask_thresh = min_matches, mask_thresh
        self.sift = cv2.SIFT_create()
        self.bf = cv2.BFMatcher(cv2.NORM_L2)

    def detect(self, view: np.ndarray):
        img = (np.clip(view, 0, 1) * 255).astype(np.uint8)
        return self.sift.detectAndCompute(img, None)

    def match(self, view_a: np.ndarray, view_b: np.ndarray) -> dict:
        """Feature dict (see FEATURES) for two float views in [0, 1]."""
        kp_a, des_a = self.detect(view_a)
        kp_b, des_b = self.detect(view_b)
        out = dict.fromkeys(FEATURES, 0.0)
        out["n_kp_a"], out["n_kp_b"] = float(len(kp_a)), float(len(kp_b))
        out["mean_desc_dist"] = 512.0  # no matches: maximal distance (SIFT descriptors have norm 512)
        if des_a is None or des_b is None or len(kp_a) < 2 or len(kp_b) < 2:
            return out
        good = [m for m, n in self.bf.knnMatch(des_a, des_b, k=2) if m.distance < self.ratio * n.distance]
        # One-to-one: several query keypoints may pick the same target keypoint; keep only the closest,
        # so n_good <= min(#keypoints) and s_sift stays in [0, 1].
        best = {}
        for m in good:
            if m.trainIdx not in best or m.distance < best[m.trainIdx].distance:
                best[m.trainIdx] = m
        good = list(best.values())
        out["n_good"] = float(len(good))
        # DEVIATION: Paper 2 does not define S_SIFT exactly; we use good matches / fewer keypoints.
        out["s_sift"] = len(good) / max(1, min(len(kp_a), len(kp_b)))
        if not good:
            return out
        out["mean_desc_dist"] = float(np.mean([m.distance for m in good]))
        if len(good) < self.min_matches:
            return out
        pa = np.float32([kp_a[m.queryIdx].pt for m in good])
        pb = np.float32([kp_b[m.trainIdx].pt for m in good])
        M, inl = cv2.estimateAffinePartial2D(pb, pa, method=cv2.RANSAC,
                                             ransacReprojThreshold=self.ransac_thresh)
        if M is None:
            return out
        n_in = int(inl.sum())
        out["n_inliers"], out["inlier_ratio"] = float(n_in), n_in / len(good)
        mask_a = view_a > self.mask_thresh
        mask_b = (view_b > self.mask_thresh).astype(np.uint8)
        warped = cv2.warpAffine(mask_b, M, mask_a.shape[::-1], flags=cv2.INTER_NEAREST) > 0
        denom = min(mask_a.sum(), mask_b.sum())
        out["overlap_area"] = float((mask_a & warped).sum() / denom) if denom else 0.0
        return out


_worker = {}


def _init_worker(raw_root, size, mode, matcher_kw, enhanced_dir=None):
    cv2.setNumThreads(1)
    _worker.update(loader=ImageLoader(raw_root), views=ViewMaker(size, mode),
                   matcher=SiftMatcher(**matcher_kw), enhanced_dir=enhanced_dir)


def _view(path, crop, seed):
    """Raw view, or the stored U-Net-enhanced view when an enhanced directory is set."""
    if _worker["enhanced_dir"]:
        from src.features.enhanced_views import view_file
        f = Path(_worker["enhanced_dir"]) / view_file(f"{path}|{crop}|{seed}")
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f)
        return img.astype(np.float32) / 255.0
    return _worker["views"].make(_worker["loader"].load(path), crop, seed)


def _match_chunk(rows):
    m = _worker["matcher"]
    out = []
    for pid, pa, ca, sa, pb, cb, sb in rows:
        va = _view(pa, ca, sa)
        vb = _view(pb, cb, sb)
        out.append({"pair_id": pid, **m.match(va, vb)})
    return out


class SiftScorer:
    """SIFT features for many pairs in parallel, cached on disk per (view size, mode, image source).

    ``enhanced_dir``: read U-Net-enhanced views from an EnhancedViewStore directory instead of raw views.
    """

    def __init__(self, raw_root: Path, size: int, mode: str, cache_dir: Path,
                 n_jobs: int | None = None, enhanced_dir: Path | None = None, **matcher_kw):
        self.raw_root, self.size, self.mode = Path(raw_root), size, mode
        self.matcher_kw, self.enhanced_dir = matcher_kw, (str(enhanced_dir) if enhanced_dir else None)
        tag = "_".join(f"{k}{v}" for k, v in sorted(matcher_kw.items()))
        src = f"_enh-{Path(enhanced_dir).name}" if enhanced_dir else ""
        self.cache_file = Path(cache_dir) / f"sift_{size}_{mode}{src}{'_' + tag if tag else ''}.csv"
        self.n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 1)

    def _load_cache(self) -> pd.DataFrame:
        if self.cache_file.exists():
            return pd.read_csv(self.cache_file)
        return pd.DataFrame(columns=["pair_id", *FEATURES])

    def score(self, pairs: pd.DataFrame, chunk: int = 256) -> pd.DataFrame:
        """DataFrame aligned with ``pairs``: pair_id + FEATURES."""
        cache = self._load_cache()
        todo = pairs[~pairs["pair_id"].isin(cache["pair_id"])]
        if len(todo):
            a, b = PairStore.views(todo)
            rows = list(zip(todo["pair_id"], a["path"], a["crop_level"], a["seed"],
                            b["path"], b["crop_level"], b["seed"]))
            chunks = [rows[i:i + chunk] for i in range(0, len(rows), chunk)]
            new = []
            with ProcessPoolExecutor(self.n_jobs, initializer=_init_worker,
                                     initargs=(str(self.raw_root), self.size, self.mode,
                                               self.matcher_kw, self.enhanced_dir)) as ex:
                for res in tqdm(ex.map(_match_chunk, chunks), total=len(chunks),
                                desc=f"SIFT ({len(rows)} pairs)"):
                    new.extend(res)
            cache = pd.concat([cache, pd.DataFrame(new)], ignore_index=True)
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache.to_csv(self.cache_file, index=False)
        out = pairs[["pair_id"]].merge(cache, on="pair_id", how="left")
        # The cache starts as an empty frame, so concatenated columns can come back as dtype object.
        out[FEATURES] = out[FEATURES].astype(float)
        assert out[FEATURES].notna().all().all()
        return out
