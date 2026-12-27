"""Paper 1 TinySiamese head (Jarraya et al., arXiv:2307.00578), shared by Paper 1 and the proposed method.

Feature vector v (n) -> tiny twin MLP (Linear n->n/2, ReLU, Linear n/2->n, Sigmoid) -> distance layer
[(v1-v2)^2, v1*v2] -> Linear(2n -> 1). Returns logits; sigmoid(logit) is the paper's output probability.
"""
import numpy as np
import torch
from torch import nn

DISTANCE_TERMS = {
    "abs": lambda a, b: (a - b).abs(),
    "sq": lambda a, b: (a - b) ** 2,
    "prod": lambda a, b: a * b,
}


class TinySiamese(nn.Module):
    def __init__(self, n: int, distance=("sq", "prod")):
        super().__init__()
        self.twin = nn.Sequential(nn.Linear(n, n // 2), nn.ReLU(), nn.Linear(n // 2, n), nn.Sigmoid())
        self.distance = tuple(distance)
        self.out = nn.Linear(len(self.distance) * n, 1)

    def forward(self, f1, f2):
        v1, v2 = self.twin(f1), self.twin(f2)
        d = torch.cat([DISTANCE_TERMS[t](v1, v2) for t in self.distance], dim=1)
        return self.out(d).squeeze(1)

    @torch.no_grad()
    def logits(self, fa, fb, device, bs=8192) -> np.ndarray:
        """Logits for feature pairs (CPU tensors, any float dtype), in batches."""
        self.eval()
        out = [self(fa[i:i + bs].to(device).float(), fb[i:i + bs].to(device).float()).cpu()
               for i in range(0, len(fa), bs)]
        return torch.cat(out).numpy()

    def predict(self, fa, fb, device, bs=8192) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.logits(fa, fb, device, bs)))
