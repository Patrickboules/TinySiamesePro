"""Project paths, config loading, seeding and device selection."""
import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml


@dataclass(frozen=True)
class Paths:
    """Every project location, derived from the repo root."""

    root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1])

    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def splits(self) -> Path:
        return self.root / "data" / "splits"

    @property
    def interim(self) -> Path:
        return self.root / "data" / "interim"

    @property
    def configs(self) -> Path:
        return self.root / "configs"

    @property
    def experiments(self) -> Path:
        return self.root / "experiments"

    @property
    def results(self) -> Path:
        return self.root / "results"

    def config(self, name: str) -> dict:
        """Load configs/<name>; hyperparameters live in YAML, never in code."""
        with open(self.configs / name) as f:
            return yaml.safe_load(f)


class Runtime:
    """Seeding and device selection."""

    @staticmethod
    def set_seed(seed: int, deterministic: bool = True) -> None:
        """Seed Python, NumPy and PyTorch (CPU, CUDA, MPS)."""
        random.seed(seed)
        np.random.seed(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    @staticmethod
    def empty_cache(device: torch.device) -> None:
        """Release cached accelerator memory. On Apple silicon the GPU shares RAM with the CPU,
        so a large cached pool (e.g. after a big inference batch) makes the whole system swap."""
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()

    @staticmethod
    def device(name: str = "auto") -> torch.device:
        if name != "auto":
            return torch.device(name)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
