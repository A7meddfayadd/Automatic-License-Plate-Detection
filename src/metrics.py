"""Evaluation metrics shared by every pipeline.

The formulas follow the project specification:
``MSE = mean((A - B)^2)``, ``PSNR = 10 log10(255^2 / MSE)`` and
``IoU = |A & B| / |A | B|``.

Box IoU is available for one pair (:func:`iou_box`) and for one box against
many reference boxes (:func:`iou_boxes`, vectorised with NumPy broadcasting).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def mse(reference: np.ndarray, test: np.ndarray) -> float:
    """Mean squared error between two arrays of identical shape."""
    ref = np.asarray(reference, dtype=np.float64)
    tst = np.asarray(test, dtype=np.float64)
    if ref.shape != tst.shape:
        raise ValueError(f"shape mismatch: {ref.shape} vs {tst.shape}")
    return float(np.mean((ref - tst) ** 2))


def psnr(reference: np.ndarray, test: np.ndarray, data_range: float = 255.0) -> float:
    """Peak signal-to-noise ratio in dB; returns ``inf`` for identical inputs."""
    error = mse(reference, test)
    if error == 0.0:
        return float("inf")
    return float(10.0 * np.log10(data_range**2 / error))


def iou_mask(prediction: np.ndarray, ground_truth: np.ndarray) -> float:
    """Intersection over union for two binary masks.

    Two empty masks are a perfect match (1.0); one empty mask scores 0.0.
    """
    pred = np.asarray(prediction).astype(bool)
    truth = np.asarray(ground_truth).astype(bool)
    if pred.shape != truth.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {truth.shape}")
    intersection = np.logical_and(pred, truth).sum()
    union = np.logical_or(pred, truth).sum()
    if union == 0:
        return 1.0
    return float(intersection) / float(union)


def iou_box(
    prediction: Sequence[float] | None,
    ground_truth: Sequence[float] | None,
) -> float:
    """Intersection over union for two ``x1, y1, x2, y2`` boxes."""
    if prediction is None or ground_truth is None:
        return 0.0
    px1, py1, px2, py2 = (float(value) for value in prediction[:4])
    gx1, gy1, gx2, gy2 = (float(value) for value in ground_truth[:4])
    inter_w = max(0.0, min(px2, gx2) - max(px1, gx1))
    inter_h = max(0.0, min(py2, gy2) - max(py1, gy1))
    intersection = inter_w * inter_h
    pred_area = max(0.0, px2 - px1) * max(0.0, py2 - py1)
    truth_area = max(0.0, gx2 - gx1) * max(0.0, gy2 - gy1)
    union = pred_area + truth_area - intersection
    if union <= 0.0:
        return 0.0
    return float(intersection / union)


def iou_boxes(
    prediction: Sequence[float] | None,
    ground_truth_boxes: np.ndarray,
) -> np.ndarray:
    """IoU of one box against every reference box at once.

    Same formula as :func:`iou_box`, applied with NumPy broadcasting so a
    multi-plate scene can be scored in one call.  A ``None`` prediction or an
    empty reference array gives zeros.
    """
    boxes = np.asarray(ground_truth_boxes, dtype=np.float64).reshape(-1, 4)
    if prediction is None or boxes.shape[0] == 0:
        return np.zeros(boxes.shape[0], dtype=np.float64)

    px1, py1, px2, py2 = (float(value) for value in prediction[:4])
    gx1, gy1, gx2, gy2 = boxes.T
    inter_w = np.clip(np.minimum(px2, gx2) - np.maximum(px1, gx1), 0.0, None)
    inter_h = np.clip(np.minimum(py2, gy2) - np.maximum(py1, gy1), 0.0, None)
    intersection = inter_w * inter_h
    pred_area = max(0.0, px2 - px1) * max(0.0, py2 - py1)
    truth_area = np.clip(gx2 - gx1, 0.0, None) * np.clip(gy2 - gy1, 0.0, None)
    union = pred_area + truth_area - intersection
    return np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection),
        where=union > 0.0,
    )


def best_box_iou(
    prediction: Sequence[float] | None,
    ground_truth_boxes: np.ndarray,
) -> tuple[float, int]:
    """Return the highest IoU against the reference boxes and its index."""
    values = iou_boxes(prediction, ground_truth_boxes)
    if values.shape[0] == 0:
        return 0.0, -1
    best_index = int(np.argmax(values))
    best_iou = float(values[best_index])
    if best_iou <= 0.0:
        return 0.0, -1
    return best_iou, best_index


def count_error(predicted_count: int, reference_count: int) -> int:
    """Absolute error between the predicted and reference object counts."""
    return int(abs(int(predicted_count) - int(reference_count)))
