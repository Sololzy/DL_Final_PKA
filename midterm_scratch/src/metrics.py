"""Binary classification metrics aligned with OpenCV brightness baseline (ON=1)."""
from __future__ import annotations

import numpy as np


def _ratio(num: int, den: int) -> float | None:
    return float(num / den) if den else None


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int | float | None]:
    """Compute confusion matrix and binary metrics with positive class ON=1."""
    yt = np.asarray(y_true).reshape(-1).astype(np.int64)
    yp = np.asarray(y_pred).reshape(-1).astype(np.int64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: {yt.shape} vs {yp.shape}")

    tp = int(np.sum((yt == 1) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    n = int(yt.size)

    return {
        "n": n,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "accuracy": _ratio(tn + tp, n),
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": _ratio(fp, fp + tn),
    }
