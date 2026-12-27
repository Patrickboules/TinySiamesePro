"""PyTorch datasets and access to the committed pair files."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from src.data.images import ImageLoader, ViewMaker

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def view_keys(views: pd.DataFrame) -> pd.Series:
    """Unique identity of a rendered view: ``path|crop_level|seed``."""
    return views["path"] + "|" + views["crop_level"].astype(str) + "|" + views["seed"].astype(str)


class ViewDataset(Dataset):
    """One item per (path, crop_level, seed) view; used for feature extraction."""

    def __init__(self, views: pd.DataFrame, loader: ImageLoader, view_maker: ViewMaker,
                 imagenet: bool = True):
        self.views = views.reset_index(drop=True)
        self.loader, self.view_maker, self.imagenet = loader, view_maker, imagenet

    def __len__(self):
        return len(self.views)

    def __getitem__(self, i):
        r = self.views.iloc[i]
        v = self.view_maker.make(self.loader.load(r["path"]), int(r["crop_level"]), int(r["seed"]))
        return self.to_tensor(v, self.imagenet)

    @staticmethod
    def to_tensor(view, imagenet: bool) -> torch.Tensor:
        t = torch.from_numpy(view)[None]  # 1 x H x W
        if imagenet:
            t = t.repeat(3, 1, 1)
            mean = torch.tensor(IMAGENET_MEAN)[:, None, None]
            std = torch.tensor(IMAGENET_STD)[:, None, None]
            t = (t - mean) / std
        return t


class PairStore:
    """Read-only access to data/splits/pairs_*.csv, plus pair helpers."""

    def __init__(self, splits_dir: str | Path):
        self.dir = Path(splits_dir)

    def load(self, name: str) -> pd.DataFrame:
        return pd.read_csv(self.dir / f"pairs_{name}.csv")

    def load_test(self) -> pd.DataFrame:
        """Every test pair file present (FVC; plus held-out SOCOFing under older protocols)."""
        names = [n for n in ("test_fvc", "test_socofing") if (self.dir / f"pairs_{n}.csv").exists()]
        return pd.concat([self.load(n) for n in names], ignore_index=True)

    @staticmethod
    def views(pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Views for both sides of each pair. img_a is the enrolled (full) print; img_b is the
        probe, cropped to ``crop_level`` at a pair-specific position. A missing column or NaN
        (e.g. SOCOFing rows in the combined test set) means the full print (100)."""
        crop = pairs.get("crop_level", pd.Series(100, index=pairs.index)).fillna(100).astype(int)
        a = pd.DataFrame({"path": pairs["img_a"], "crop_level": 100, "seed": 0})
        b = pd.DataFrame({
            "path": pairs["img_b"],
            "crop_level": crop,
            "seed": [ViewMaker.crop_seed(p) if c < 100 else 0 for p, c in zip(pairs["pair_id"], crop)],
        })
        return a, b

    @staticmethod
    def balance(pairs: pd.DataFrame, seed: int) -> pd.DataFrame:
        """Keep all genuine pairs and an equal-size random subset of impostors."""
        pos = pairs[pairs["label"] == 1]
        neg = pairs[pairs["label"] == 0].sample(n=len(pos), random_state=seed)
        return pd.concat([pos, neg]).sample(frac=1, random_state=seed).reset_index(drop=True)


class ViewBank:
    """Rendered views held in memory as uint8 (N x H x W), each unique view rendered once.

    Used by models trained end to end on images, so each epoch only indexes into memory.
    """

    def __init__(self, views: pd.DataFrame, loader: ImageLoader, view_maker: ViewMaker,
                 num_workers: int = 4, batch_size: int = 256):
        uniq = views.assign(key=view_keys(views)).drop_duplicates("key").reset_index(drop=True)
        dl = DataLoader(ViewDataset(uniq, loader, view_maker, imagenet=False), batch_size=batch_size,
                        num_workers=num_workers, persistent_workers=False)
        self.images = torch.cat([(x[:, 0] * 255).round().to(torch.uint8)
                                 for x in tqdm(dl, desc=f"render ({len(uniq)} views)")])
        self.index = dict(zip(uniq["key"], range(len(uniq))))

    def __len__(self):
        return len(self.images)

    def indices(self, views: pd.DataFrame) -> np.ndarray:
        return view_keys(views).map(self.index).to_numpy()

    def batch(self, idx) -> torch.Tensor:
        """Float views in [0, 1], shape B x 1 x H x W."""
        return self.images[torch.as_tensor(idx)].unsqueeze(1).float().div_(255)

    @classmethod
    def for_pairs(cls, pairs: pd.DataFrame, loader: ImageLoader, view_maker: ViewMaker,
                  **kw) -> tuple["ViewBank", np.ndarray, np.ndarray]:
        """One bank holding both sides of ``pairs``, plus the index arrays of sides a and b."""
        a, b = PairStore.views(pairs)
        bank = cls(pd.concat([a, b], ignore_index=True), loader, view_maker, **kw)
        return bank, bank.indices(a), bank.indices(b)
