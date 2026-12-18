"""Baseline and complete classical pipelines for plate localization.

All pipelines accept a grayscale uint8 image and return candidate boxes in
exclusive ``(x1, y1, x2, y2)`` coordinates. Pipeline A starts with Sobel edges;
Pipeline B adds smoothing and a direction-specific Sobel mask; Pipeline C uses
LoG edges and a more selective morphology pass. Parameters are exposed so
development-set studies can tune them without changing the implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import enhancement, morphology, segmentation


@dataclass(frozen=True)
class BaselineResult:
    """Binary mask plus the selected candidate from a baseline."""

    mask: np.ndarray
    bbox: tuple[int, int, int, int] | None
    n_components: int


@dataclass(frozen=True)
class PipelineResult:
    """Candidate boxes and intermediate images from an end-to-end pipeline."""

    boxes: np.ndarray
    stages: dict[str, np.ndarray]


PIPELINE_SETTINGS = {
    "pipeline_a": {
        "close_size": (15, 3),
        "open_size": (3, 3),
        "min_component_area": 40,
        "min_aspect": 1.5,
        "max_aspect": 8.0,
        "max_area_fraction": 0.30,
        "max_candidates": 6,
    },
    "pipeline_b": {
        "smooth_size": 3,
        "close_size": (15, 3),
        "open_size": (3, 3),
        "min_component_area": 40,
        "min_aspect": 1.5,
        "max_aspect": 8.0,
        "max_area_fraction": 0.30,
        "max_candidates": 6,
    },
    "pipeline_c": {
        "smooth_size": 3,
        "log_size": 5,
        "log_sigma": 1.0,
        "close_size": (15, 3),
        "open_size": (3, 3),
        "min_component_area": 40,
        "min_aspect": 1.5,
        "max_aspect": 8.0,
        "max_area_fraction": 0.30,
        "max_candidates": 6,
    },
}


def largest_component_bbox(
    mask: np.ndarray,
    min_area: int = 100,
    connectivity: int = 8,
) -> tuple[tuple[int, int, int, int] | None, int]:
    """Return the largest foreground component's exclusive-coordinate box."""
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity)
    best_box = None
    best_area = 0
    kept = 0
    for label in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[label])
        if area < min_area:
            continue
        kept += 1
        if area > best_area:
            best_area = area
            best_box = (x, y, x + width, y + height)
    return best_box, kept


def trivial_threshold(
    gray: np.ndarray,
    threshold: int = 127,
    min_area: int = 100,
) -> BaselineResult:
    """Trivial baseline: fixed global threshold on the raw grayscale image."""
    if gray.ndim != 2:
        raise ValueError("expected a 2-D grayscale image")
    mask = (gray > threshold).astype(np.uint8)
    bbox, n_components = largest_component_bbox(mask, min_area=min_area)
    return BaselineResult(mask=mask, bbox=bbox, n_components=n_components)


def simple_otsu_opening(
    gray: np.ndarray,
    kernel_size: int = 3,
    min_area: int = 100,
) -> BaselineResult:
    """Simple baseline: Otsu threshold followed by one square opening."""
    if gray.ndim != 2:
        raise ValueError("expected a 2-D grayscale image")
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd number")
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    mask = (opened > 0).astype(np.uint8)
    bbox, n_components = largest_component_bbox(mask, min_area=min_area)
    return BaselineResult(mask=mask, bbox=bbox, n_components=n_components)


def _validate_gray(gray: np.ndarray) -> np.ndarray:
    gray = np.asarray(gray)
    if gray.ndim != 2 or gray.dtype != np.uint8 or gray.size == 0:
        raise ValueError("expected a non-empty 2-D uint8 grayscale image")
    return gray


def _threshold(edge_image: np.ndarray, method: str) -> np.ndarray:
    if method == "otsu":
        return segmentation.otsu_threshold(edge_image)[1]
    if method == "global":
        return segmentation.global_threshold(edge_image, 80)
    if method == "adaptive":
        return segmentation.adaptive_threshold(edge_image, block_size=11, c=2.0)
    raise ValueError("threshold method must be otsu, global, or adaptive")


def _box_iou(first: tuple[int, ...], second: tuple[int, ...]) -> float:
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    area_b = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def _candidate_boxes(
    mask: np.ndarray,
    min_component_area: int,
    min_aspect: float,
    max_aspect: float,
    max_area_fraction: float,
    max_candidates: int,
) -> np.ndarray:
    """Filter connected components by plate geometry and suppress duplicates."""
    if max_candidates < 1:
        raise ValueError("max_candidates must be positive")
    height, width = mask.shape
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), connectivity=8
    )
    candidates = []
    max_component_area = int(max_area_fraction * height * width)
    for label in range(1, count):
        x, y, box_width, box_height, area = (int(v) for v in stats[label])
        aspect = box_width / max(1, box_height)
        if area < min_component_area or area > max_component_area:
            continue
        if not min_aspect <= aspect <= max_aspect:
            continue
        if box_width < 12 or box_height < 5:
            continue
        candidates.append((x, y, x + box_width, y + box_height))

    candidates.sort(
        key=lambda box: (box[2] - box[0]) * (box[3] - box[1]), reverse=True
    )
    selected: list[tuple[int, int, int, int]] = []
    for candidate in candidates:
        if all(_box_iou(candidate, chosen) < 0.45 for chosen in selected):
            selected.append(candidate)
        if len(selected) >= max_candidates:
            break
    return np.asarray(selected, dtype=np.int32).reshape(-1, 4)


def _finish_pipeline(
    gray: np.ndarray,
    edge_image: np.ndarray,
    threshold_method: str,
    close_size: tuple[int, int],
    open_size: tuple[int, int],
    min_component_area: int,
    min_aspect: float,
    max_aspect: float,
    max_area_fraction: float,
    max_candidates: int,
    stages: dict[str, np.ndarray],
) -> PipelineResult:
    threshold_mask = _threshold(edge_image, threshold_method)
    closed = morphology.closing(threshold_mask, morphology.rect_kernel(*close_size))
    cleaned = morphology.opening(closed, morphology.rect_kernel(*open_size))
    boxes = _candidate_boxes(
        cleaned,
        min_component_area,
        min_aspect,
        max_aspect,
        max_area_fraction,
        max_candidates,
    )
    stages.update(
        edge_response=edge_image,
        threshold_mask=threshold_mask,
        closed=closed,
        cleaned=cleaned,
    )
    return PipelineResult(boxes=boxes, stages=stages)


def pipeline_a(
    gray: np.ndarray,
    *,
    close_size: tuple[int, int] = (15, 3),
    open_size: tuple[int, int] = (3, 3),
    min_component_area: int = 40,
    min_aspect: float = 1.5,
    max_aspect: float = 8.0,
    max_area_fraction: float = 0.30,
    max_candidates: int = 6,
) -> PipelineResult:
    """Pipeline A: Sobel magnitude, Otsu, morphology, and shaped candidates."""
    gray = _validate_gray(gray)
    edge_image = segmentation.edge_map("sobel", gray)
    return _finish_pipeline(
        gray, edge_image, "otsu", close_size, open_size, min_component_area,
        min_aspect, max_aspect, max_area_fraction, max_candidates,
        {"input": gray},
    )


def pipeline_b(
    gray: np.ndarray,
    *,
    smooth_size: int = 3,
    close_size: tuple[int, int] = (15, 3),
    open_size: tuple[int, int] = (3, 3),
    min_component_area: int = 40,
    min_aspect: float = 1.5,
    max_aspect: float = 8.0,
    max_area_fraction: float = 0.30,
    max_candidates: int = 6,
) -> PipelineResult:
    """Pipeline B: Gaussian smoothing and vertical Sobel edges before grouping."""
    gray = _validate_gray(gray)
    smoothed = enhancement.gaussian_filter(gray, smooth_size)
    gx, _ = segmentation.sobel_gradients(smoothed)
    magnitude = np.abs(gx)
    peak = float(magnitude.max())
    edge_image = (
        np.zeros(gray.shape, dtype=np.uint8)
        if peak == 0.0
        else np.rint(magnitude * (255.0 / peak)).clip(0, 255).astype(np.uint8)
    )
    return _finish_pipeline(
        gray, edge_image, "otsu", close_size, open_size, min_component_area,
        min_aspect, max_aspect, max_area_fraction, max_candidates,
        {"input": gray, "smoothed": smoothed},
    )


def pipeline_c(
    gray: np.ndarray,
    *,
    smooth_size: int = 3,
    log_size: int = 5,
    log_sigma: float = 1.0,
    close_size: tuple[int, int] = (15, 3),
    open_size: tuple[int, int] = (3, 3),
    min_component_area: int = 40,
    min_aspect: float = 1.5,
    max_aspect: float = 8.0,
    max_area_fraction: float = 0.30,
    max_candidates: int = 6,
) -> PipelineResult:
    """Pipeline C: smoothed LoG edges and morphology with geometric filtering."""
    gray = _validate_gray(gray)
    smoothed = enhancement.gaussian_filter(gray, smooth_size)
    response = segmentation.log_response(smoothed, log_size, log_sigma)
    magnitude = np.abs(response)
    peak = float(magnitude.max())
    edge_image = (
        np.zeros(gray.shape, dtype=np.uint8)
        if peak == 0.0
        else np.rint(magnitude * (255.0 / peak)).clip(0, 255).astype(np.uint8)
    )
    return _finish_pipeline(
        gray, edge_image, "otsu", close_size, open_size, min_component_area,
        min_aspect, max_aspect, max_area_fraction, max_candidates,
        {"input": gray, "smoothed": smoothed},
    )
