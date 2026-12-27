"""Experiment folders and cached feature extraction shared by every model."""
import datetime as dt
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.core import Paths, Runtime
from src.data.datasets import PairStore, ViewDataset, view_keys
from src.data.images import ImageLoader, ViewMaker


class ExperimentRun:
    """One folder per run: experiments/<model>_<seed>_<timestamp>/."""

    def __init__(self, directory: Path):
        self.dir = Path(directory)

    @classmethod
    def create(cls, model: str, seed: int, cfg: dict, config_file: str,
               paths: Paths = Paths()) -> "ExperimentRun":
        d = paths.experiments / f"{model}_{seed}_{dt.datetime.now():%Y%m%d-%H%M%S}"
        d.mkdir(parents=True)
        with open(d / "config.yaml", "w") as f:
            yaml.safe_dump({**cfg, "model": model, "seed": seed, "config_file": config_file}, f,
                           sort_keys=False)
        return cls(d)

    @property
    def checkpoint(self) -> Path:
        return self.dir / "checkpoint.pt"

    def write_scores(self, name: str, pair_ids, scores) -> Path:
        """name: "val" or "test" -> scores_<name>.csv with columns pair_id, score."""
        path = self.dir / f"scores_{name}.csv"
        pd.DataFrame({"pair_id": list(pair_ids), "score": np.asarray(scores, dtype=float)}).to_csv(
            path, index=False)
        return path


class FeatureExtractor:
    """Runs a frozen backbone over image views, computing each unique view once.

    Features are cached on disk keyed by ``path|crop_level|seed``, so re-runs and other seeds
    reuse them.
    """

    def __init__(self, backbone: torch.nn.Module, cache_file: Path, view_maker: ViewMaker,
                 device: torch.device, paths: Paths = Paths(), batch_size: int = 128,
                 num_workers: int = 4, imagenet: bool = True):
        self.backbone, self.cache_file, self.view_maker = backbone, Path(cache_file), view_maker
        self.device, self.batch_size, self.num_workers = device, batch_size, num_workers
        self.loader, self.imagenet = ImageLoader(paths.raw), imagenet

    def _load_cache(self) -> dict:
        return torch.load(self.cache_file) if self.cache_file.exists() else {}

    def _save_cache(self, cache: dict) -> None:
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_file.with_suffix(".tmp")
        torch.save(cache, tmp)
        shutil.move(tmp, self.cache_file)

    @torch.no_grad()
    def extract(self, views: pd.DataFrame, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Features (CPU, ``dtype``; float32 by default) for every row of ``views``.

        The cache stores float16, so ``dtype=torch.float16`` returns the same values at half the
        memory (useful for large pair sets; cast each batch to float32 before the model).
        """
        cache = self._load_cache()
        keys = view_keys(views)
        todo = views.assign(key=keys).drop_duplicates("key")
        todo = todo[~todo["key"].isin(cache.keys())]
        if len(todo):
            self.backbone.to(self.device)
            ds = ViewDataset(todo, self.loader, self.view_maker, self.imagenet)
            dl = DataLoader(ds, batch_size=self.batch_size, num_workers=self.num_workers,
                            persistent_workers=self.num_workers > 0)
            out = [self.backbone(x.to(self.device)).float().cpu()
                   for x in tqdm(dl, desc=f"features ({len(todo)} views)")]
            cache.update(zip(todo["key"], torch.cat(out).half()))
            Runtime.empty_cache(self.device)
            self._save_cache(cache)
        return torch.stack([cache[k] for k in keys]).to(dtype)

    def pair_features(self, pairs: pd.DataFrame, dtype: torch.dtype = torch.float32
                      ) -> tuple[torch.Tensor, torch.Tensor]:
        a, b = PairStore.views(pairs)
        return self.extract(a, dtype), self.extract(b, dtype)


def positive_class_weight(labels, mode) -> float:
    """Weight for genuine pairs in BCE.

    ``"balanced"``: n_impostor / n_genuine, so both classes contribute equally to the loss (with the
    committed 1:3 pair files this is 3). A number is used as given; 1.0 means unweighted.
    """
    labels = np.asarray(labels)
    if mode == "balanced":
        return float((labels == 0).sum() / max((labels == 1).sum(), 1))
    return float(mode)


def mixed_epoch_indices(sources, real_fraction, n: int, generator: torch.Generator) -> np.ndarray:
    """Pair indices for one epoch of ``n`` pairs in which ``real_fraction`` are real-impression pairs.

    Real pairs (any source other than "socofing") are far fewer than SOCOFing's synthetic ones, so they
    are cycled through in shuffled passes (repeating within an epoch if needed); SOCOFing pairs are drawn
    without replacement. ``real_fraction=None`` (or no real pairs) means plain shuffling of all pairs.
    """
    src = np.asarray(sources)
    real, synth = np.flatnonzero(src != "socofing"), np.flatnonzero(src == "socofing")
    if real_fraction is None or len(real) == 0:
        return torch.randperm(len(src), generator=generator).numpy()[:n]
    n_real = int(round(n * real_fraction))
    reps = -(-n_real // len(real))  # ceil
    r = np.concatenate([real[torch.randperm(len(real), generator=generator).numpy()] for _ in range(reps)])[:n_real]
    s = synth[torch.randperm(len(synth), generator=generator).numpy()[:n - n_real]]
    idx = np.concatenate([r, s])
    return idx[torch.randperm(len(idx), generator=generator).numpy()]
