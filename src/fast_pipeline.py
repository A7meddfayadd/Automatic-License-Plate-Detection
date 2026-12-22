"""Accelerated implementation of the frozen final Pipeline.

OpenCV implements the same median, Gaussian, Sobel and morphology operations.
The reference NumPy implementation remains in ``src.pipeline``. This path
supports the configuration in ``configs/final.yaml`` and rejects other settings.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from . import enhancement, morphology, pipeline, segmentation


def pipeline_final_fast(gray: np.ndarray, **settings) -> pipeline.PipelineResult:
    """Run the frozen final configuration with accelerated image operations."""
    expected = dict(impulse_limit=0.003, smoothing="gaussian", smooth_size=3,
                    edge="sobel_x", threshold="otsu", close_widths=[9, 15],
                    close_height=5, shape="ellipse", open_size=3,
                    fill_holes=False, pad_y=0.1)
    normalized = dict(settings or expected)
    normalized["close_widths"] = list(normalized.get("close_widths", []))
    if normalized != expected:
        raise ValueError("fast path requires the frozen configs/final.yaml settings")
    gray = pipeline._validate_gray(gray)
    rows, cols = gray.shape
    marks = [time.perf_counter()]
    extreme = (gray == 0) | (gray == 255)
    clean = gray.copy()
    if extreme.any():
        median = cv2.medianBlur(gray, 3)
        delta = np.abs(gray.astype(np.int16) - median.astype(np.int16))
        fraction = np.mean(extreme & (delta > 60))
        if fraction > normalized['impulse_limit']:
            clean = median
    marks.append(time.perf_counter())
    kernel = enhancement.gaussian_kernel(3)
    smooth = cv2.filter2D(clean, cv2.CV_64F, kernel, borderType=cv2.BORDER_REFLECT_101)
    smooth = np.clip(np.rint(smooth), 0, 255).astype(np.uint8)
    marks.append(time.perf_counter())
    gx = cv2.Sobel(smooth, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    edge = segmentation._normalise_response(gx)
    mask = segmentation.otsu_threshold(edge)[1]
    marks.append(time.perf_counter())
    found = set()
    combined = np.zeros_like(mask)
    for width in normalized['close_widths']:
        wide = morphology.ellipse_kernel(width, normalized['close_height'])
        blobs = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, wide)
        blobs = cv2.morphologyEx(blobs, cv2.MORPH_OPEN, morphology.rect_kernel(3, 3))
        combined = np.maximum(combined, blobs)
        for box in morphology.candidate_boxes(blobs, min_area=90, min_aspect=1.2,
                max_aspect=9.0, max_area=int(0.30 * rows * cols)):
            if box[2] - box[0] >= 15 and box[3] - box[1] >= 6:
                found.add(box)
    marks.append(time.perf_counter())
    candidates = sorted(found)
    table = np.zeros((rows + 1, cols + 1), dtype=np.float64)
    table[1:, 1:] = np.abs(gx).cumsum(axis=0).cumsum(axis=1)
    boxes = np.zeros((0, 4), dtype=np.int32)
    if candidates:
        best = max(candidates, key=lambda b: sum(pipeline.score_terms(b, table).values()))
        extra = int(round(normalized['pad_y'] * (best[3] - best[1])))
        boxes = np.array([[best[0], max(0, best[1] - extra), best[2],
                           min(rows, best[3] + extra)]], dtype=np.int32)
    marks.append(time.perf_counter())
    names = ('impulse check', 'smoothing', 'edges and threshold', 'morphology', 'selection')
    timings = {name: (end - begin) * 1000 for name, begin, end in zip(names, marks, marks[1:])}
    return pipeline.PipelineResult(boxes, dict(input=gray, denoised=clean, smoothed=smooth,
        edge_response=edge, threshold_mask=mask, cleaned=combined,
        candidates=np.asarray(candidates, dtype=np.int32).reshape(-1, 4)), timings)
