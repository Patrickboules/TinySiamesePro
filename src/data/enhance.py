"""Classical Gabor enhancement (Hong, Wan & Jain, 1998): targets for Paper 3's U-Net pretraining.

Pipeline on a view (float, ridges bright, background ~0):
  1. foreground mask from block standard deviation;
  2. normalisation to zero mean / unit variance inside the mask;
  3. ridge orientation field from smoothed gradient moments;
  4. one ridge frequency per image from the radial peak of the masked spectrum;
  5. oriented Gabor filter bank, each pixel takes the filter matching its orientation;
  6. squashing to [0, 1] and masking the background to 0.
"""
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from src.data.images import ImageLoader, ViewMaker


class GaborEnhancer:
    def __init__(self, block: int = 16, mask_thresh: float = 0.2, orient_sigma: float = 7.0,
                 n_orient: int = 16, period_range: tuple = (3.0, 16.0), gain: float = 3.0):
        self.block, self.mask_thresh, self.orient_sigma = block, mask_thresh, orient_sigma
        self.n_orient, self.period_range, self.gain = n_orient, period_range, gain

    def mask(self, img: np.ndarray) -> np.ndarray:
        b = self.block
        mean = cv2.blur(img, (b, b))
        std = np.sqrt(np.maximum(cv2.blur(img * img, (b, b)) - mean ** 2, 0))
        m = (std > self.mask_thresh * std.max()).astype(np.uint8)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (b, b))
        m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
        return m.astype(bool)

    def orientation(self, img: np.ndarray) -> np.ndarray:
        """Ridge orientation in [0, pi) at every pixel."""
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        s = self.orient_sigma
        gxx = cv2.GaussianBlur(gx * gx, (0, 0), s)
        gyy = cv2.GaussianBlur(gy * gy, (0, 0), s)
        gxy = cv2.GaussianBlur(gx * gy, (0, 0), s)
        # Gradient direction is perpendicular to the ridges.
        return (0.5 * np.arctan2(2 * gxy, gxx - gyy) + np.pi / 2) % np.pi

    def frequency(self, img: np.ndarray, mask: np.ndarray) -> float:
        """Dominant ridge frequency (cycles / pixel) from the radial spectrum peak."""
        # High-pass first so the print outline / large blotches do not dominate the spectrum.
        hp = img - cv2.GaussianBlur(img, (0, 0), 6)
        x = np.where(mask, hp, 0).astype(np.float32)
        win = np.outer(np.hanning(x.shape[0]), np.hanning(x.shape[1])).astype(np.float32)
        spec = np.abs(np.fft.fftshift(np.fft.fft2(x * win)))
        h, w = spec.shape
        yy, xx = np.indices(spec.shape)
        r = np.hypot((yy - h / 2) / h, (xx - w / 2) / w)  # cycles / pixel
        lo, hi = 1 / self.period_range[1], 1 / self.period_range[0]
        band = (r >= lo) & (r <= hi)
        bins = np.linspace(lo, hi, 48)
        idx = np.digitize(r[band], bins)
        prof = np.bincount(idx, weights=spec[band], minlength=len(bins) + 1)[1:len(bins)]
        cnt = np.maximum(np.bincount(idx, minlength=len(bins) + 1)[1:len(bins)], 1)
        centers = (bins[:-1] + bins[1:]) / 2
        # Natural images have ~1/f amplitude spectra; weighting by f removes the low-frequency bias.
        k = int(np.argmax(prof / cnt * centers))
        return float((bins[k] + bins[k + 1]) / 2)

    def kernel(self, freq: float, theta: float) -> np.ndarray:
        sigma = 0.65 / freq  # Gaussian envelope ~0.65 ridge periods wide
        size = int(np.ceil(3 * sigma)) * 2 + 1
        # cv2 theta is the normal to the stripes; ridges run along ``theta``.
        return cv2.getGaborKernel((size, size), sigma, theta + np.pi / 2, 1.0 / freq, 1.0, 0,
                                  ktype=cv2.CV_32F)

    def enhance(self, img: np.ndarray) -> np.ndarray:
        """Enhanced view in [0, 1] (ridges ~1, valleys and background ~0)."""
        img = img.astype(np.float32)
        mask = self.mask(img)
        if mask.sum() < self.block ** 2:
            return np.zeros_like(img)
        mu, sd = img[mask].mean(), img[mask].std() + 1e-6
        norm = np.where(mask, (img - mu) / sd, 0).astype(np.float32)
        theta = self.orientation(norm)
        freq = self.frequency(norm, mask)
        bins = np.round(theta / np.pi * self.n_orient).astype(int) % self.n_orient
        out = np.zeros_like(norm)
        for k in range(self.n_orient):
            sel = bins == k
            if sel.any():
                kern = self.kernel(freq, k * np.pi / self.n_orient)
                kern -= kern.mean()  # zero DC: respond to ridges, not brightness
                out[sel] = cv2.filter2D(norm, cv2.CV_32F, kern)[sel]
        out /= out[mask].std() + 1e-6
        enhanced = 1 / (1 + np.exp(-self.gain * out))
        return np.where(mask, enhanced, 0).astype(np.float32)


_worker = {}


def _init_worker(raw_root, size, mode, enh_kw):
    cv2.setNumThreads(1)
    _worker.update(loader=ImageLoader(raw_root), views=ViewMaker(size, mode), enh=GaborEnhancer(**enh_kw))


def _enhance_chunk(rows):
    ld, vm, enh = _worker["loader"], _worker["views"], _worker["enh"]
    out = []
    for path, dst in rows:
        e = enh.enhance(vm.make(ld.load(path)))
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(dst, (e * 255).round().astype(np.uint8))
        out.append(path)
    return out


class EnhancementTargets:
    """Gabor-enhanced full-print views on disk: data/enhanced/<size>_<mode>/<raw path>.png."""

    def __init__(self, raw_root: Path, enhanced_root: Path, size: int, mode: str = "pad",
                 n_jobs: int | None = None, **enh_kw):
        self.raw_root, self.size, self.mode, self.enh_kw = Path(raw_root), size, mode, enh_kw
        self.dir = Path(enhanced_root) / f"{size}_{mode}"
        self.n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 1)

    def target_path(self, rel_path: str) -> Path:
        return self.dir / (rel_path + ".png")

    def build(self, paths: list[str], chunk: int = 64) -> None:
        """Compute targets that do not exist yet (in parallel)."""
        todo = [(p, str(self.target_path(p))) for p in sorted(set(paths)) if not self.target_path(p).exists()]
        if not todo:
            return
        chunks = [todo[i:i + chunk] for i in range(0, len(todo), chunk)]
        with ProcessPoolExecutor(self.n_jobs, initializer=_init_worker,
                                 initargs=(str(self.raw_root), self.size, self.mode, self.enh_kw)) as ex:
            for _ in tqdm(ex.map(_enhance_chunk, chunks), total=len(chunks),
                          desc=f"Gabor targets ({len(todo)} images)"):
                pass

    def load(self, rel_path: str) -> np.ndarray:
        img = cv2.imread(str(self.target_path(rel_path)), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(self.target_path(rel_path))
        return img.astype(np.float32) / 255.0


class EnhancementDataset(Dataset):
    """(input view, Gabor target) for U-Net pretraining; no identity labels are used.

    Training items get the same random rotation / scale / shift on input and target, and the input
    alone is degraded (blur, noise, contrast, smudge blotches) so the network learns to restore.
    """

    def __init__(self, paths: list[str], loader: ImageLoader, view_maker: ViewMaker,
                 targets: EnhancementTargets, augment: bool, seed: int = 0):
        self.paths, self.loader, self.view_maker = list(paths), loader, view_maker
        self.targets, self.augment, self.seed, self.epoch = targets, augment, seed, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        p = self.paths[i]
        x = self.view_maker.make(self.loader.load(p))
        y = self.targets.load(p)
        if self.augment:
            rng = np.random.default_rng((self.seed, self.epoch, i))
            x, y = self.geometric(x, y, rng)
            x = self.degrade(x, rng)
        return torch.from_numpy(x)[None], torch.from_numpy(y)[None]

    @staticmethod
    def geometric(x, y, rng):
        s = x.shape[0]
        M = cv2.getRotationMatrix2D((s / 2, s / 2), rng.uniform(-15, 15), rng.uniform(0.9, 1.1))
        M[:, 2] += rng.uniform(-10, 10, 2)
        warp = lambda im: cv2.warpAffine(im, M, (s, s), flags=cv2.INTER_LINEAR, borderValue=0)
        return warp(x), warp(y)

    @staticmethod
    def degrade(x, rng):
        if rng.random() < 0.2:
            return x
        if rng.random() < 0.5:
            x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.5, 1.5))
        x = np.clip(x, 0, 1) ** rng.uniform(0.7, 1.4)
        fg = x > 0.02
        x = x + fg * rng.normal(0, rng.uniform(0, 0.1), x.shape).astype(np.float32)
        for _ in range(rng.integers(0, 3)):  # smudges / missing ridge areas
            c = tuple(int(v) for v in rng.integers(0, x.shape[0], 2))
            ax = tuple(int(v) for v in rng.integers(8, 32, 2))
            blob = np.zeros_like(x)
            cv2.ellipse(blob, c, ax, float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
            fill = rng.uniform(0, 1)
            x = np.where((blob > 0) & fg, fill, x)
        return np.clip(x, 0, 1).astype(np.float32)
