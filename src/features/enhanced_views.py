"""U-Net-enhanced views on disk, one PNG per (image, crop level, crop seed) view.

Each view is enhanced as the network would see it at test time: a partial print is cropped first and
then enhanced, so the enhancer never sees ridges outside the crop.
"""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.core import Runtime
from src.data.datasets import ViewDataset, view_keys
from src.data.images import ImageLoader, ViewMaker
from src.models.unet import UNet


def view_file(key: str) -> str:
    """File name for a view key (``path|crop_level|seed``)."""
    return hashlib.sha1(key.encode()).hexdigest()[:20] + ".png"


class EnhancedViewStore:
    def __init__(self, unet_ckpt: Path, depth: int, base: int, view_maker: ViewMaker, raw_root: Path,
                 out_root: Path, device: torch.device, batch_size: int = 32, num_workers: int = 4):
        ckpt = Path(unet_ckpt)
        tag = hashlib.sha1(ckpt.read_bytes()).hexdigest()[:8]
        self.dir = Path(out_root) / f"{ckpt.stem}_{tag}_{view_maker.size}_{view_maker.mode}"
        self.unet_ckpt, self.depth, self.base = ckpt, depth, base
        self.view_maker, self.loader = view_maker, ImageLoader(raw_root)
        self.device, self.batch_size, self.num_workers = device, batch_size, num_workers

    def missing(self, views: pd.DataFrame) -> pd.DataFrame:
        uniq = views.assign(key=view_keys(views)).drop_duplicates("key")
        return uniq[[not (self.dir / view_file(k)).exists() for k in uniq["key"]]]

    @torch.no_grad()
    def ensure(self, views: pd.DataFrame) -> None:
        """Enhance and save every view of ``views`` that is not on disk yet."""
        todo = self.missing(views)
        if not len(todo):
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        unet = UNet(self.depth, self.base)
        unet.load_state_dict(torch.load(self.unet_ckpt, map_location="cpu"))
        unet.to(self.device).eval()
        dl = DataLoader(ViewDataset(todo, self.loader, self.view_maker, imagenet=False),
                        batch_size=self.batch_size, num_workers=self.num_workers)
        keys = list(todo["key"])
        with ThreadPoolExecutor(4) as pool:
            i = 0
            for x in tqdm(dl, desc=f"U-Net enhance ({len(todo)} views)"):
                y = (unet(x.to(self.device))[:, 0].clamp(0, 1) * 255).round().byte().cpu().numpy()
                for img in y:
                    pool.submit(cv2.imwrite, str(self.dir / view_file(keys[i])), img)
                    i += 1
        Runtime.empty_cache(self.device)

    def load(self, key: str) -> np.ndarray:
        img = cv2.imread(str(self.dir / view_file(key)), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(self.dir / view_file(key))
        return img.astype(np.float32) / 255.0
