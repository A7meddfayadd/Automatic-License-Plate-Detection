"""Baseline and complete classical pipelines for plate localization.

All pipelines accept a grayscale uint8 image and return candidate boxes in
exclusive ``(x1, y1, x2, y2)`` coordinates. Pipeline A starts with Sobel edges;
Pipeline B adds smoothing and a direction-specific Sobel mask; Pipeline C uses
LoG edges and a more selective morphology pass. Parameters are exposed so
development-set studies can tune them without changing the implementation.

``pipeline_final`` is the pipeline selected in Week 13. It keeps the edges of
Pipeline B, groups them with closings of several widths and returns the single
candidate that looks most like a plate (aspect, size, position, edge contrast)
instead of a list of boxes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import enhancement, frequency, morphology, segmentation


@dataclass(frozen=True)
class BaselineResult:
    """Binary mask plus the selected candidate from a baseline."""

    mask: np.ndarray
    bbox: tuple[int, int, int, int] | None
    n_components: int


@dataclass(frozen=True)
class PipelineResult:
    """Candidate boxes and intermediate images from an end-to-end pipeline.

    ``timings`` holds the milliseconds of each stage (final pipeline only).
    """

    boxes: np.ndarray
    stages: dict[str, np.ndarray]
    timings: dict[str, float] = field(default_factory=dict)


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

# Typical plate in the development photos and the tolerance of each score term.
PLATE_MODEL = {
    "aspect": 3.3,  # width / height of a text row after the closing
    "aspect_tolerance": 0.45,  # natural-log units
    "relative_width": 0.22,  # box width / image width
    "width_tolerance": 0.6,  # natural-log units
    "centre": (0.5, 0.6),  # relative x, y
    "centre_tolerance": 0.25,
}
SCORE_TERMS = ("aspect", "size", "position", "contrast")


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
    """Return the image as an array or raise if it is not 2-D uint8."""
    gray = np.asarray(gray)
    if gray.ndim != 2 or gray.dtype != np.uint8 or gray.size == 0:
        raise ValueError("expected a non-empty 2-D uint8 grayscale image")
    return gray


def _threshold(edge_image: np.ndarray, method: str) -> np.ndarray:
    """Binary 0/255 mask of an edge image with the named threshold."""
    if method == "otsu":
        return segmentation.otsu_threshold(edge_image)[1]
    if method == "global":
        return segmentation.global_threshold(edge_image, 80)
    if method == "adaptive":
        # Best adaptive setting of the segmentation study. C is negative because an
        # edge must be clearly above its neighbourhood; C > 0 keeps flat areas.
        return segmentation.adaptive_threshold(edge_image, block_size=61, c=-20.0)
    raise ValueError("threshold method must be otsu, global, or adaptive")


def _box_iou(first: tuple[int, ...], second: tuple[int, ...]) -> float:
    """IoU of two x1, y1, x2, y2 boxes."""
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
    """Threshold, close, open and filter: the stages Pipelines A, B and C share."""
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


def _smooth(gray: np.ndarray, method: str, size: int) -> np.ndarray:
    """Smoothing stage of the final pipeline (Gaussian unless an ablation asks)."""
    if method == "none" or size <= 1:
        return gray
    if method == "gaussian":
        return enhancement.gaussian_filter(gray, size)
    if method == "median":
        return enhancement.median_filter(gray, size)
    if method == "mean":
        return enhancement.mean_filter(gray, size)
    if method == "frequency":
        # Gaussian low-pass with the cutoff equivalent to the 3x3 spatial kernel:
        # D0 = N / (2 pi s), s = 0.8, N = image width.
        cutoff = gray.shape[1] / (2 * np.pi * 0.8)
        return frequency.apply_frequency_filter(gray, "gaussian", cutoff)
    raise ValueError("smoothing must be none, gaussian, median, mean or frequency")


def _edges(smoothed: np.ndarray, method: str) -> np.ndarray:
    """Edge-strength image (uint8 0-255) of the final pipeline."""
    if method == "sobel_x":
        return segmentation.sobel_x_edge_map(smoothed)
    if method == "line":
        return segmentation.line_edge_map(smoothed, "vertical")
    return segmentation.edge_map(method, smoothed)


def _group(mask: np.ndarray, width: int, height: int, shape: str, open_size: int,
           grouping: str, order: str) -> np.ndarray:
    """Join the character edges into blobs with one grouping width."""
    small = morphology.rect_kernel(open_size, open_size)
    if grouping == "none":
        return mask
    if grouping == "linking":
        return morphology.opening(segmentation.link_edges(mask, width - 1), small)
    if grouping != "closing":
        raise ValueError("grouping must be closing, linking or none")
    wide = morphology.KERNEL_SHAPES[shape](width, height)
    if order == "open-close":
        return morphology.closing(morphology.opening(mask, small), wide)
    return morphology.opening(morphology.closing(mask, wide), small)


def _box_sum(table: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
    """Sum inside a box from a summed-area table (exclusive x2, y2)."""
    return float(table[y2, x2] - table[y1, x2] - table[y2, x1] + table[y1, x1])


def score_terms(box: tuple[int, int, int, int], table: np.ndarray) -> dict[str, float]:
    """How plate-like one candidate is; every term is 0 at the typical plate.

    aspect, size: squared distance in natural-log units, capped at 4.
    position: squared distance of the centre from its usual place.
    contrast: log ratio of mean ``|gx|`` inside the box to the ring around it
    (half a box height wide); dense character strokes give a high ratio.

    ``table`` is the summed-area table of ``|gx|`` with a zero first row and column.
    """
    rows, cols = table.shape[0] - 1, table.shape[1] - 1
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    model = PLATE_MODEL
    aspect = np.log(width / height / model["aspect"]) / model["aspect_tolerance"]
    size = np.log(width / cols / model["relative_width"]) / model["width_tolerance"]
    dx = ((x1 + x2) / 2 / cols - model["centre"][0]) / model["centre_tolerance"]
    dy = ((y1 + y2) / 2 / rows - model["centre"][1]) / model["centre_tolerance"]
    pad = max(4, height // 2)
    ox1, oy1 = max(0, x1 - pad), max(0, y1 - pad)
    ox2, oy2 = min(cols, x2 + pad), min(rows, y2 + pad)
    inside = _box_sum(table, x1, y1, x2, y2)
    ring_area = max(1, (ox2 - ox1) * (oy2 - oy1) - width * height)
    ring = (_box_sum(table, ox1, oy1, ox2, oy2) - inside) / ring_area
    ratio = inside / (width * height) / (ring + 5.0)
    return {
        "aspect": -min(4.0, aspect**2),
        "size": -min(4.0, size**2),
        "position": -0.5 * (dx**2 + dy**2),
        "contrast": float(np.clip(np.log(max(ratio, 1e-6)), -1.0, 2.0)),
    }


def join_row_neighbours(boxes: list[tuple[int, int, int, int]],
                        gap: float) -> list[tuple[int, int, int, int]]:
    """Unions of two boxes that look like parts of one text row.

    Both boxes have similar heights (ratio at most 1.6), share at least 60 % of the
    smaller height vertically and are at most ``gap`` box heights apart.
    """
    unions = []
    for i, (ax1, ay1, ax2, ay2) in enumerate(boxes):
        for bx1, by1, bx2, by2 in boxes[i + 1:]:
            low, high = sorted((ay2 - ay1, by2 - by1))
            shared = min(ay2, by2) - max(ay1, by1)
            distance = max(ax1, bx1) - min(ax2, bx2)
            if high <= 1.6 * low and shared >= 0.6 * low and 0 <= distance <= gap * high:
                unions.append((min(ax1, bx1), min(ay1, by1), max(ax2, bx2), max(ay2, by2)))
    return unions


def pipeline_final(
    gray: np.ndarray,
    *,
    impulse_limit: float = 0.003,
    smoothing: str = "gaussian",
    smooth_size: int = 3,
    edge: str = "sobel_x",
    threshold: str = "otsu",
    close_widths: tuple[int, ...] = (9, 15, 21),
    close_height: int = 3,
    shape: str = "rect",
    open_size: int = 3,
    grouping: str = "closing",
    order: str = "close-open",
    fill_holes: bool = False,
    min_aspect: float = 1.2,
    max_aspect: float = 9.0,
    max_area_fraction: float = 0.30,
    selection: str = "score",
    terms: tuple[str, ...] = SCORE_TERMS,
    pad_y: float = 0.0,
    join_gap: float = 0.0,
) -> PipelineResult:
    """Final pipeline: one box, the candidate that looks most like a plate.

    Stages: impulse check (median 3x3 only if salt-and-pepper noise is found) ->
    smoothing -> ``|Sobel gx|`` -> threshold -> closing with each width of
    ``close_widths`` and opening -> candidate boxes of all widths -> score.
    Several widths are used because plates are 20 to 400 px wide: a narrow closing
    keeps small plates apart from the grille, a wide one joins large characters.

    The box is extended by ``pad_y`` box heights above and below, because the
    edge mask covers the characters and not the plate margin. ``boxes`` holds one
    row, or none when nothing passes the filters. ``join_gap`` > 0 also scores pairs of
    neighbouring blobs of one text row (proposed after the failure analysis, not part
    of the saved configuration).
    """
    gray = _validate_gray(gray)
    rows, cols = gray.shape
    stages = {"input": gray}
    marks = [time.perf_counter()]
    clean = enhancement.remove_impulses(gray, impulse_limit) if impulse_limit else gray
    marks.append(time.perf_counter())
    smoothed = _smooth(clean, smoothing, smooth_size)
    marks.append(time.perf_counter())
    edge_image = _edges(smoothed, edge)
    mask = _threshold(edge_image, threshold)
    marks.append(time.perf_counter())

    found = set()
    combined = np.zeros_like(mask)
    for width in close_widths:
        blobs = _group(mask, width, close_height, shape, open_size, grouping, order)
        if fill_holes:
            blobs = morphology.fill_holes(blobs)
        combined = np.maximum(combined, blobs)
        largest = int(max_area_fraction * rows * cols)
        for box in morphology.candidate_boxes(
            blobs, min_area=90, min_aspect=min_aspect, max_aspect=max_aspect,
            max_area=largest,
        ):
            if box[2] - box[0] >= 15 and box[3] - box[1] >= 6:
                found.add(box)
        if join_gap > 0:
            parts = [(x1, y1, x2, y2) for x1, y1, x2, y2 in morphology.candidate_boxes(
                blobs, min_area=30, min_aspect=0.2, max_aspect=max_aspect,
                max_area=largest) if y2 - y1 >= 6]
            for x1, y1, x2, y2 in join_row_neighbours(parts, join_gap):
                if min_aspect <= (x2 - x1) / (y2 - y1) <= max_aspect:
                    found.add((x1, y1, x2, y2))

    marks.append(time.perf_counter())
    candidates = sorted(found)
    table = np.zeros((rows + 1, cols + 1), dtype=np.float64)
    gx, _ = segmentation.sobel_gradients(smoothed)
    table[1:, 1:] = np.abs(gx).cumsum(axis=0).cumsum(axis=1)
    best = None
    if candidates and selection == "largest":
        best = max(candidates, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    elif candidates:
        best = max(candidates, key=lambda b: sum(
            value for name, value in score_terms(b, table).items() if name in terms))
    boxes = np.zeros((0, 4), dtype=np.int32)
    if best is not None:
        extra = int(round(pad_y * (best[3] - best[1])))
        boxes = np.array([[best[0], max(0, best[1] - extra), best[2],
                           min(rows, best[3] + extra)]], dtype=np.int32)
    marks.append(time.perf_counter())
    names = ("impulse check", "smoothing", "edges and threshold", "morphology", "selection")
    timings = {name: (end - begin) * 1000.0
               for name, begin, end in zip(names, marks, marks[1:])}
    stages.update(
        denoised=clean,
        smoothed=smoothed,
        edge_response=edge_image,
        threshold_mask=mask,
        cleaned=combined,
        candidates=np.array(candidates, dtype=np.int32).reshape(-1, 4),
    )
    return PipelineResult(boxes=boxes, stages=stages, timings=timings)
