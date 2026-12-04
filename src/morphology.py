"""Morphology stage: join edge fragments into plate blobs and pick the plate.

Pipeline A position: enhancement -> restoration -> segmentation (binary edge
mask) -> **morphology** -> plate box -> IoU.

Erosion and dilation are written in NumPy and checked against ``cv2.erode`` /
``cv2.dilate`` (identical output, see ``tests/test_morphology.py``).  Opening
and closing are built from them.  Border handling is the OpenCV default: the
area outside the image never changes the result, i.e. it is treated as the
maximum value for erosion and as 0 for dilation.

All images are 2-D ``uint8`` arrays (binary masks use 0/255 or 0/1); the
output has the same size and type as the input.
"""

from __future__ import annotations

import cv2
import numpy as np


def rect_kernel(width: int, height: int) -> np.ndarray:
    """Rectangular structuring element of ones, ``height`` rows x ``width`` columns."""
    if width < 1 or height < 1:
        raise ValueError("width and height must be positive")
    return np.ones((height, width), dtype=np.uint8)


def _check_inputs(image: np.ndarray, kernel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    image = np.asarray(image)
    kernel = np.asarray(kernel)
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("expected a 2-D uint8 image")
    if kernel.ndim != 2 or not np.any(kernel):
        raise ValueError("kernel must be a non-empty 2-D array")
    return image, kernel


def _min_max_filter(
    image: np.ndarray,
    kernel: np.ndarray,
    pad_value: int,
    reduce: np.ufunc,
) -> np.ndarray:
    """Minimum (erosion) or maximum (dilation) over the kernel's nonzero cells.

    The anchor is the kernel centre ``(rows // 2, cols // 2)``, as in OpenCV.
    For every nonzero kernel cell one shifted copy of the padded image is
    combined with ``reduce`` (``np.minimum`` or ``np.maximum``).
    """
    image, kernel = _check_inputs(image, kernel)
    rows, cols = image.shape
    k_rows, k_cols = kernel.shape
    a_row, a_col = k_rows // 2, k_cols // 2
    padded = np.pad(
        image,
        ((a_row, k_rows - 1 - a_row), (a_col, k_cols - 1 - a_col)),
        mode="constant",
        constant_values=pad_value,
    )
    result = None
    for dy, dx in np.argwhere(kernel):
        window = padded[dy:dy + rows, dx:dx + cols]
        result = window.copy() if result is None else reduce(result, window)
    return result


def erode(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Erosion: each pixel becomes the minimum under the structuring element.

    A foreground pixel survives only if the whole element fits inside the
    foreground, so thin lines and isolated noise pixels disappear.
    """
    return _min_max_filter(image, kernel, pad_value=255, reduce=np.minimum)


def dilate(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Dilation: each pixel becomes the maximum under the structuring element.

    Foreground grows by the element's size, so small gaps between neighbouring
    edge fragments (e.g. plate characters) are filled.
    """
    return _min_max_filter(image, kernel, pad_value=0, reduce=np.maximum)


def opening(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Erosion then dilation: removes blobs smaller than the element, keeps the rest."""
    return dilate(erode(image, kernel), kernel)


def closing(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Dilation then erosion: fills gaps smaller than the element, keeps the outline."""
    return erode(dilate(image, kernel), kernel)


def candidate_boxes(
    mask: np.ndarray,
    min_area: int = 200,
    min_aspect: float = 1.5,
    max_aspect: float = 6.0,
    max_area: int | None = None,
) -> list[tuple[int, int, int, int]]:
    """Bounding boxes of connected components that are shaped like a plate.

    Args:
        mask: binary image, any nonzero value is foreground.
        min_area: smallest box area (pixels) kept.
        max_area: largest box area kept (``None`` = no limit); large boxes are
            usually background texture merged by the closing.
        min_aspect, max_aspect: allowed width / height ratio.  A median plate in
            the development split is 69 x 25 px (ratio 2.8).

    Returns:
        ``(x1, y1, x2, y2)`` boxes (``x2``/``y2`` exclusive, as in
        ``src.pipeline``), largest box area first.
    """
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    boxes = []
    for label in range(1, count):
        x, y, width, height = (int(value) for value in stats[label][:4])
        area = width * height
        aspect = width / height
        if max_area is not None and area > max_area:
            continue
        if area >= min_area and min_aspect <= aspect <= max_aspect:
            boxes.append((x, y, x + width, y + height))
    return sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)


def select_plate(
    mask: np.ndarray,
    close_size: tuple[int, int] = (15, 3),
    open_size: tuple[int, int] = (3, 3),
    **filters,
) -> tuple[int, int, int, int] | None:
    """Close, open, then return the largest plate-shaped box (or ``None``).

    ``close_size`` is ``(width, height)``: a wide, short element joins the
    characters of a plate horizontally without merging lines above or below.
    """
    joined = closing(mask, rect_kernel(*close_size))
    cleaned = opening(joined, rect_kernel(*open_size))
    boxes = candidate_boxes(cleaned, **filters)
    return boxes[0] if boxes else None
