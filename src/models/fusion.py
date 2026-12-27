"""Learned score fusion for the proposed method: global matcher score + SIFT/RANSAC evidence -> final score.

Trained only on the fusion split (subjects used for neither the encoder nor the Siamese head), selected on
validation. Paper 2's fixed rule ``w * s_sift + (1 - w) * p`` is kept as a baseline.

macOS: torch and xgboost each bundle an OpenMP runtime and cannot be used in one process (in either import
order one of them segfaults). XGBoost therefore trains and predicts in a separate spawned process; this module
never imports xgboost in the calling process.
"""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FUSION_FEATURES = ["global_logit", "log_n_inliers", "inlier_ratio", "desc_dist", "overlap_area",
                   "log_n_good", "s_sift", "log_n_kp_a", "log_n_kp_b"]


def fusion_features(global_logit, sift: pd.DataFrame) -> pd.DataFrame:
    """Model inputs: the global score as a logit (unsaturated) plus scale-normalised SIFT evidence."""
    return pd.DataFrame({
        "global_logit": np.clip(np.asarray(global_logit, dtype=float), -30, 30),
        "log_n_inliers": np.log1p(sift["n_inliers"].to_numpy()),
        "inlier_ratio": sift["inlier_ratio"].to_numpy(),
        "desc_dist": sift["mean_desc_dist"].to_numpy() / 512.0,
        "overlap_area": sift["overlap_area"].to_numpy(),
        "log_n_good": np.log1p(sift["n_good"].to_numpy()),
        "s_sift": sift["s_sift"].to_numpy(),
        "log_n_kp_a": np.log1p(sift["n_kp_a"].to_numpy()),
        "log_n_kp_b": np.log1p(sift["n_kp_b"].to_numpy()),
    })


def balanced_weights(y) -> np.ndarray:
    """Per-sample weights so genuine and impostor pairs count equally."""
    y = np.asarray(y)
    w = np.ones(len(y), dtype=float)
    w[y == 1] = (y == 0).sum() / max((y == 1).sum(), 1)
    return w


def _xgb_fit(X: np.ndarray, y: np.ndarray, w: np.ndarray, params: dict, seed: int) -> bytes:
    from xgboost import XGBClassifier
    m = XGBClassifier(n_estimators=params.get("n_estimators", 300), max_depth=params.get("max_depth", 4),
                      learning_rate=params.get("learning_rate", 0.05), subsample=0.8, colsample_bytree=0.8,
                      eval_metric="logloss", random_state=seed, n_jobs=4)
    m.fit(X, y, sample_weight=w)
    return bytes(m.get_booster().save_raw("ubj"))


def _xgb_predict(raw: bytes, X: np.ndarray) -> np.ndarray:
    import xgboost as xgb
    booster = xgb.Booster()
    booster.load_model(bytearray(raw))
    return booster.predict(xgb.DMatrix(X))


def _isolated(fn, *args):
    """Run ``fn`` in a fresh spawned process (keeps xgboost's OpenMP runtime away from torch's)."""
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
        return ex.submit(fn, *args).result()


class LearnedFusion:
    """One of: "logreg", "mlp", "xgboost"; ``score`` returns P(genuine)."""

    def __init__(self, kind: str, seed: int = 0, **params):
        self.kind = kind
        if kind == "logreg":
            self.model = make_pipeline(StandardScaler(), LogisticRegression(C=params.get("C", 1.0), max_iter=2000))
        elif kind == "mlp":
            self.model = make_pipeline(StandardScaler(), MLPClassifier(
                hidden_layer_sizes=tuple(params.get("hidden", (32, 16))), alpha=params.get("alpha", 1e-3),
                early_stopping=True, max_iter=500, random_state=seed))
        elif kind == "xgboost":
            self.model, self.params, self.seed = None, params, seed  # booster bytes after fit
        else:
            raise ValueError(kind)

    def fit(self, X: pd.DataFrame, y) -> "LearnedFusion":
        X = X[FUSION_FEATURES]
        if self.kind == "xgboost":
            y = np.asarray(y)
            self.model = _isolated(_xgb_fit, X.to_numpy(np.float32), y, balanced_weights(y), self.params, self.seed)
            return self
        if self.kind == "mlp":  # MLPClassifier has no sample weights: balance by oversampling genuine pairs
            y = np.asarray(y)
            pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
            idx = np.concatenate([neg, np.random.default_rng(0).choice(pos, len(neg), replace=True)])
            self.model.fit(X.iloc[idx], y[idx])
        else:
            self.model.fit(X, y, logisticregression__sample_weight=balanced_weights(y))
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        if self.kind == "xgboost":
            return _isolated(_xgb_predict, self.model, X[FUSION_FEATURES].to_numpy(np.float32))
        return self.model.predict_proba(X[FUSION_FEATURES])[:, 1]


def fixed_fusion(global_prob, s_sift, w: float = 0.02) -> np.ndarray:
    """Paper 2's fixed rule."""
    return w * np.asarray(s_sift) + (1 - w) * np.asarray(global_prob)
