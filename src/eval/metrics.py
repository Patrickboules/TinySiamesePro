"""Verification metrics computed from scores only (higher score = more likely genuine).

FAR = fraction of impostor pairs accepted, FRR = fraction of genuine pairs rejected,
at the rule ``accept if score >= threshold``.
"""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


class VerificationMetrics:
    """All metrics for one set of (labels, scores); the ROC is computed once."""

    def __init__(self, labels, scores):
        self.labels = np.asarray(labels).astype(int)
        self.scores = np.asarray(scores, dtype=float)
        if self.labels.shape != self.scores.shape:
            raise ValueError("labels and scores must have the same shape")
        if not set(np.unique(self.labels)) <= {0, 1}:
            raise ValueError("labels must be 0/1")
        if self.labels.min() == self.labels.max():
            raise ValueError("need both genuine and impostor pairs")
        if not np.isfinite(self.scores).all():
            raise ValueError("scores must be finite")
        fpr, tpr, thr = roc_curve(self.labels, self.scores, drop_intermediate=False)
        # Ordered by decreasing threshold; thr[0] is +inf (accept nothing).
        self.far, self.frr, self.thresholds = fpr, 1.0 - tpr, thr

    def eer(self) -> tuple[float, float]:
        """Equal error rate and its threshold (linear interpolation where FAR - FRR changes sign)."""
        far, frr, thr = self.far, self.frr, self.thresholds
        diff = far - frr  # goes from < 0 (strict threshold) to >= 0 (lenient)
        i = int(np.argmax(diff >= 0))
        if diff[i] == 0 or i == 0:
            return float((far[i] + frr[i]) / 2), float(thr[i])
        d0, d1 = diff[i - 1], diff[i]
        w = d0 / (d0 - d1)
        e = far[i - 1] + w * (far[i] - far[i - 1])
        t0 = thr[i - 1] if np.isfinite(thr[i - 1]) else thr[i]
        return float(e), float(t0 + w * (thr[i] - t0))

    def auc(self) -> float:
        return float(roc_auc_score(self.labels, self.scores))

    def frr_at_far(self, target_far: float) -> float:
        """Lowest FRR over thresholds whose FAR <= target_far."""
        return float(self.frr[self.far <= target_far + 1e-12].min())

    def threshold_at_far(self, target_far: float) -> float:
        """Lowest threshold whose FAR <= target_far (used on validation scores)."""
        ok = (self.far <= target_far + 1e-12) & np.isfinite(self.thresholds)
        return float(self.thresholds[ok].min()) if ok.any() else float(self.scores.max() + 1e-9)

    def rates_at(self, threshold: float) -> dict:
        accept = self.scores >= threshold
        return {"far": float(accept[self.labels == 0].mean()),
                "frr": float((~accept[self.labels == 1]).mean())}

    def summary(self, far_targets=(0.001, 0.01)) -> dict:
        """Threshold-free metrics."""
        e, t = self.eer()
        out = {"eer": e, "eer_threshold": t, "auc": self.auc(),
               "n_genuine": int(self.labels.sum()), "n_impostor": int(len(self.labels) - self.labels.sum())}
        for f in far_targets:
            out[f"frr@far={f:g}"] = self.frr_at_far(f)
        return out
