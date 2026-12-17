"""Pixel counts and internal track A metrics for (time, y, x) arrays."""
from statistics import mean, stdev

import numpy as np


METRICS = ("dice", "iou", "precision", "recall")


def frame_counts(predicted: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Return one row of TP, FP, FN, TN per frame, in TIFF page order."""
    if predicted.shape != truth.shape or truth.ndim != 3 or not truth.size:
        raise ValueError(f"Expected matching nonempty TYX stacks: {predicted.shape}, {truth.shape}")
    if predicted.dtype != bool or truth.dtype != bool:
        raise ValueError("Both masks must be boolean")
    tp = np.count_nonzero(predicted & truth, axis=(1, 2))
    fp = np.count_nonzero(predicted, axis=(1, 2)) - tp
    fn = np.count_nonzero(truth, axis=(1, 2)) - tp
    tn = truth.shape[1] * truth.shape[2] - tp - fp - fn
    return np.column_stack((tp, fp, fn, tn))


def scores(tp, fp, fn, tn):
    """Two empty masks agree. Undefined precision and recall remain missing."""
    def ratio(a, b):
        return a / b if b else None

    tp, fp, fn = int(tp), int(fp), int(fn)
    union = tp + fp + fn
    return dict(dice=2 * tp / (tp + union) if union else 1.0,
                iou=tp / union if union else 1.0,
                precision=ratio(tp, tp + fp),
                recall=ratio(tp, tp + fn))


def score_record(predicted: np.ndarray, truth: np.ndarray) -> dict:
    """Pool pixel counts across frames before computing ratios."""
    return scores(*frame_counts(predicted, truth).sum(axis=0))


def summarize(records):
    """Each defined recording contributes once, irrespective of length."""
    result = {}
    for key in METRICS:
        values = [row[key] for row in records if row[key] is not None]
        result[key] = mean(values) if values else None
        result[key + "_n"] = len(values)
        if key == "dice":
            result["dice_sd"] = stdev(values) if len(values) > 1 else None
    return result
