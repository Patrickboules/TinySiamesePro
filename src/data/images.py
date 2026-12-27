"""Image loading and partial-print views.

Loaded images have ridges bright and background ~0, so zero padding looks like empty background
rather than a black frame.
"""
import zlib
from pathlib import Path

import cv2
import numpy as np


class ImageLoader:
    """Grayscale float32 in [0, 1], inverted and contrast-stretched per image."""

    def __init__(self, raw_root: str | Path):
        self.raw_root = Path(raw_root)

    def load(self, rel_path: str) -> np.ndarray:
        img = cv2.imread(str(self.raw_root / rel_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(self.raw_root / rel_path)
        if rel_path.startswith("socofing/"):
            # Every SOCOFing image has a constant frame: 2 px top/left, 4 px bottom/right.
            img = img[2:-4, 2:-4]
        x = 1.0 - img.astype(np.float32) / 255.0
        # DEVIATION: per-image 1-99 percentile contrast stretch. Sensors differ a lot in contrast
        # (FVC2004 DB1 has 95% of pixels below 0.22 after inversion); this equalises them.
        lo, hi = np.percentile(x, (1, 99))
        return np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)


class ViewMaker:
    """Full or partial print placed on a size x size canvas.

    mode="pad": the full print is scaled to fit the canvas, and a crop keeps that same scale
    and is zero-padded (ridge spacing is unchanged; never stretched).
    mode="resize": the crop itself is scaled to fit the canvas (ablation 5).
    """

    def __init__(self, size: int, mode: str = "pad"):
        if mode not in ("pad", "resize"):
            raise ValueError(f"unknown mode {mode}")
        self.size, self.mode = size, mode

    @staticmethod
    def crop_seed(pair_id: str, side: str = "b") -> int:
        """Stable per-pair seed so every model sees exactly the same test crops."""
        return zlib.crc32(f"{pair_id}|{side}".encode())

    @staticmethod
    def random_crop(img: np.ndarray, level: int, seed: int) -> np.ndarray:
        """Keep ``level``% of the image area as a same-aspect rectangle at a random position."""
        if level >= 100:
            return img
        h, w = img.shape[:2]
        f = np.sqrt(level / 100.0)
        ch, cw = max(1, round(h * f)), max(1, round(w * f))
        rng = np.random.default_rng(seed)
        y = int(rng.integers(0, h - ch + 1))
        x = int(rng.integers(0, w - cw + 1))
        return img[y:y + ch, x:x + cw]

    def fit_scale(self, h: int, w: int) -> float:
        return self.size / max(h, w)

    def place(self, img: np.ndarray, scale: float) -> np.ndarray:
        """Rescale by ``scale`` (aspect kept) and paste centred on a zero canvas."""
        h, w = img.shape[:2]
        nh = min(self.size, max(1, round(h * scale)))
        nw = min(self.size, max(1, round(w * scale)))
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        r = cv2.resize(img, (nw, nh), interpolation=interp)
        out = np.zeros((self.size, self.size), dtype=np.float32)
        y, x = (self.size - nh) // 2, (self.size - nw) // 2
        out[y:y + nh, x:x + nw] = r
        return out

    def make(self, img: np.ndarray, level: int = 100, seed: int = 0) -> np.ndarray:
        crop = self.random_crop(img, level, seed)
        if self.mode == "pad":
            return self.place(crop, self.fit_scale(*img.shape[:2]))
        return self.place(crop, self.fit_scale(*crop.shape[:2]))
