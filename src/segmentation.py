"""Segmentation primitives for the license-plate localization project.

Owner: Segmentation Engineer (Week 11).

This module implements Roberts, Prewitt, Sobel, Laplacian and Laplacian of
Gaussian (LoG) edge responses, plus global, Otsu and adaptive thresholding.
The numerical operations are implemented with NumPy; OpenCV is intentionally
not required here. Inputs are 2-D grayscale uint8 images and outputs preserve
image dimensions. Edge responses are returned as float64 arrays; binary masks
are uint8 arrays containing 0 or 255.

Hough transform and edge linking are outside this Week-11 module (Week 12).
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _check_gray(image: np.ndarray) -> np.ndarray:
    """Return ``image`` as an array after checking it is a non-empty 2-D uint8 image."""
    image = np.asarray(image)
    if image.ndim != 2:
        raise ValueError(f"expected a 2-D grayscale image, got shape {image.shape}")
    if image.dtype != np.uint8:
        raise ValueError(f"expected dtype uint8, got {image.dtype}")
    if image.size == 0:
        raise ValueError("image must not be empty")
    return image


def _correlate(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """2-D correlation with reflect-101 borders, using NumPy only."""
    image = _check_gray(image)
    kernel = np.asarray(kernel, dtype=np.float64)
    if kernel.ndim != 2 or not all(k % 2 == 1 for k in kernel.shape):
        raise ValueError("kernel must be a 2-D array with odd dimensions")
    py, px = kernel.shape[0] // 2, kernel.shape[1] // 2
    padded = np.pad(image.astype(np.float64), ((py, py), (px, px)), mode="reflect")
    height, width = image.shape
    output = np.zeros((height, width), dtype=np.float64)
    # Accumulate shifted views, avoiding a large temporary 4-D window tensor.
    for row in range(kernel.shape[0]):
        for col in range(kernel.shape[1]):
            weight = kernel[row, col]
            if weight:
                output += weight * padded[row:row + height, col:col + width]
    return output


def _normalise_response(response: np.ndarray) -> np.ndarray:
    """Scale absolute response to uint8 0-255 for display/thresholding."""
    magnitude = np.abs(np.asarray(response, dtype=np.float64))
    peak = float(magnitude.max())
    if peak == 0.0:
        return np.zeros(magnitude.shape, dtype=np.uint8)
    return np.rint(magnitude * (255.0 / peak)).clip(0, 255).astype(np.uint8)


# Kernels use the conventional x (horizontal) and y (vertical) directions.
_PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
_SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
_LAPLACIAN_4 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)


def roberts_gradients(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Roberts cross responses (2x2 diagonal differences), same-size output."""
    image = _check_gray(image).astype(np.float64)
    padded = np.pad(image, ((0, 1), (0, 1)), mode="reflect")
    gx = padded[:-1, :-1] - padded[1:, 1:]
    gy = padded[:-1, 1:] - padded[1:, :-1]
    return gx, gy


def prewitt_gradients(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return NumPy Prewitt horizontal and vertical derivative responses."""
    gx = _correlate(image, _PREWITT_X)
    gy = _correlate(image, _PREWITT_X.T)
    return gx, gy


def sobel_gradients(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return NumPy Sobel horizontal and vertical derivative responses."""
    gx = _correlate(image, _SOBEL_X)
    gy = _correlate(image, _SOBEL_X.T)
    return gx, gy


def gradient_magnitude(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Euclidean gradient magnitude ``sqrt(gx**2 + gy**2)``."""
    gx, gy = np.asarray(gx, dtype=np.float64), np.asarray(gy, dtype=np.float64)
    if gx.shape != gy.shape:
        raise ValueError("gx and gy must have identical shapes")
    return np.hypot(gx, gy)


def laplacian_response(image: np.ndarray) -> np.ndarray:
    """Four-neighbour Laplacian response (second spatial derivative)."""
    return _correlate(image, _LAPLACIAN_4)


def gaussian_kernel(size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Create a normalized square 2-D Gaussian kernel.

    ``size`` must be a positive odd integer (Python or NumPy; floats such as
    ``3.0`` and ``bool`` are rejected) and ``sigma`` a finite positive number
    (NaN, infinity and ``bool`` are rejected).  Invalid values raise
    ``ValueError``.
    """
    if (isinstance(size, bool) or not isinstance(size, (int, np.integer))
            or size < 1 or size % 2 == 0):
        raise ValueError("size must be a positive odd integer")
    if isinstance(sigma, bool) or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be a finite positive number")
    axis = np.arange(size, dtype=np.float64) - size // 2
    xx, yy = np.meshgrid(axis, axis)
    kernel = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def gaussian_smooth(image: np.ndarray, size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Gaussian smoothing, computed by NumPy correlation."""
    return _correlate(image, gaussian_kernel(size, sigma))


def log_response(image: np.ndarray, size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Laplacian of Gaussian response: smooth first, then apply Laplacian."""
    smooth = gaussian_smooth(image, size=size, sigma=sigma)
    # Keep the smoothed intermediate in float precision for the second derivative.
    padded = np.pad(smooth, 1, mode="reflect")
    return (padded[:-2, 1:-1] + padded[2:, 1:-1]
            + padded[1:-1, :-2] + padded[1:-1, 2:]
            - 4.0 * padded[1:-1, 1:-1])


def edge_map(method: str, image: np.ndarray, *, log_size: int = 5,
             log_sigma: float = 1.0) -> np.ndarray:
    """Return a normalized uint8 edge-strength image for a named detector."""
    image = _check_gray(image)
    name = method.lower().replace("-", "_")
    if name == "roberts":
        gx, gy = roberts_gradients(image)
        response = gradient_magnitude(gx, gy)
    elif name == "prewitt":
        gx, gy = prewitt_gradients(image)
        response = gradient_magnitude(gx, gy)
    elif name == "sobel":
        gx, gy = sobel_gradients(image)
        response = gradient_magnitude(gx, gy)
    elif name == "laplacian":
        response = laplacian_response(image)
    elif name in {"log", "laplacian_of_gaussian"}:
        response = log_response(image, size=log_size, sigma=log_sigma)
    else:
        raise ValueError("method must be Roberts, Prewitt, Sobel, Laplacian or LoG")
    return _normalise_response(response)


def sobel_x_edge_map(image: np.ndarray) -> np.ndarray:
    """Directional edge-strength image from the absolute Sobel ``gx`` response.

    ``gx`` is the horizontal derivative (change from left to right), so it
    responds to *vertical* edges and ignores horizontal ones. Licence-plate
    characters are dense vertical strokes, while the clutter around a plate
    (bumper, grille, hood line, road edge) is mostly horizontal. Dropping
    ``gy`` keeps the first and suppresses much of the second. The full
    magnitude returned by ``edge_map("sobel", ...)`` keeps both.

    Steps:
        1. ``gx`` = Sobel x response (NumPy, reflect-101 borders).
        2. ``|gx|`` = absolute value, so dark-to-light and light-to-dark
           edges count the same.
        3. Scale so the image's own strongest response becomes 255.

    Args:
        image: 2-D grayscale ``uint8`` image (smooth it first in Pipeline A).

    Returns:
        ``uint8`` array of the same shape, 0 = no vertical edge, 255 = the
        strongest vertical edge in this image. A flat image returns all
        zeros. It can be passed directly to :func:`otsu_threshold` or
        :func:`global_threshold`.

    Example (Pipeline A segmentation stage)::

        from src import enhancement, segmentation, morphology

        smoothed = enhancement.gaussian_filter(gray, 3)       # uint8
        edges = segmentation.sobel_x_edge_map(smoothed)       # uint8 0-255
        _, mask = segmentation.otsu_threshold(edges)          # uint8 0/255
        box = morphology.select_plate(
            mask, close_size=(15, 3), open_size=(3, 3), max_area=20000)
    """
    image = _check_gray(image)
    return _normalise_response(_correlate(image, _SOBEL_X))


POINT_MASK = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float64)
LINE_MASKS = {
    "horizontal": np.array([[-1, -1, -1], [2, 2, 2], [-1, -1, -1]], dtype=np.float64),
    "vertical": np.array([[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]], dtype=np.float64),
    "+45": np.array([[-1, -1, 2], [-1, 2, -1], [2, -1, -1]], dtype=np.float64),
    "-45": np.array([[2, -1, -1], [-1, 2, -1], [-1, -1, 2]], dtype=np.float64),
}


def point_response(image: np.ndarray) -> np.ndarray:
    """Signed response of the isolated-point mask (8 in the centre, -1 around it)."""
    return _correlate(_check_gray(image), POINT_MASK)


def line_response(image: np.ndarray, direction: str = "vertical") -> np.ndarray:
    """Signed response of a 3x3 line mask: one-pixel-wide lines in one direction.

    *Hand-worked:* a bright vertical line (value 10 on 0) under the vertical mask
    gives 3 x 2 x 10 = 60 on the line and -3 x 10 = -30 beside it.
    """
    if direction not in LINE_MASKS:
        raise ValueError(f"direction must be one of {tuple(LINE_MASKS)}")
    return _correlate(_check_gray(image), LINE_MASKS[direction])


def line_edge_map(image: np.ndarray, direction: str = "vertical") -> np.ndarray:
    """``|line response|`` scaled to ``uint8`` 0-255 like the other edge maps."""
    return _normalise_response(line_response(image, direction))


def link_edges(mask: np.ndarray, max_gap: int) -> np.ndarray:
    """Edge linking along rows: fill background runs of at most ``max_gap`` pixels.

    Regional linking for horizontal structures: in every row, two edge pixels
    with ``max_gap`` or fewer background pixels between them are joined.  Runs that
    touch the image border have an edge pixel on one side only and stay empty.
    *Hand-worked:* with ``max_gap = 2`` the row ``1 0 0 1 0 0 0 1`` becomes
    ``1 1 1 1 0 0 0 1``.  Output is 0/255.
    """
    edges = np.asarray(mask) > 0
    if edges.ndim != 2 or max_gap < 0:
        raise ValueError("expected a 2-D mask and max_gap >= 0")
    width = edges.shape[1]
    position = np.arange(width)
    left = np.maximum.accumulate(np.where(edges, position, -1), axis=1)
    right = np.minimum.accumulate(
        np.where(edges, position, width)[:, ::-1], axis=1
    )[:, ::-1]
    inside = (left >= 0) & (right < width)
    linked = edges | (inside & (right - left - 1 <= max_gap))
    return linked.astype(np.uint8) * 255


def global_threshold(image: np.ndarray, threshold: int = 127) -> np.ndarray:
    """Binary global threshold: pixels strictly greater than T become 255."""
    image = _check_gray(image)
    if not 0 <= int(threshold) <= 255:
        raise ValueError("threshold must be in [0, 255]")
    return np.where(image > int(threshold), 255, 0).astype(np.uint8)


def otsu_threshold_value(image: np.ndarray) -> int:
    """Compute Otsu's threshold from a 256-bin histogram using NumPy."""
    image = _check_gray(image)
    hist = np.bincount(image.ravel(), minlength=256).astype(np.float64)
    total = image.size
    probabilities = hist / total
    levels = np.arange(256, dtype=np.float64)
    weight_background = np.cumsum(probabilities)
    mean_background = np.cumsum(probabilities * levels)
    mean_total = mean_background[-1]
    weight_foreground = 1.0 - weight_background
    numerator = (mean_total * weight_background - mean_background) ** 2
    denominator = weight_background * weight_foreground
    variance = np.divide(numerator, denominator, out=np.zeros_like(numerator),
                         where=denominator > 0)
    return int(np.argmax(variance))


def otsu_threshold(image: np.ndarray) -> tuple[int, np.ndarray]:
    """Return ``(threshold_value, binary_mask)`` using Otsu's method."""
    image = _check_gray(image)
    threshold = otsu_threshold_value(image)
    return threshold, global_threshold(image, threshold)


def adaptive_threshold(image: np.ndarray, block_size: int = 11,
                       c: float = 2.0) -> np.ndarray:
    """Adaptive mean threshold using a local odd-sized neighbourhood.

    A pixel is foreground when ``pixel > local_mean - c``. Reflect padding is
    used at image borders. ``block_size`` must be odd and at least 3.
    """
    image = _check_gray(image)
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("block_size must be an odd integer >= 3")
    pad = block_size // 2
    padded = np.pad(image.astype(np.float64), pad, mode="reflect")
    # Integral image computes every local block sum in constant time.
    integral = np.pad(padded.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    sums = (integral[block_size:, block_size:]
            - integral[:-block_size, block_size:]
            - integral[block_size:, :-block_size]
            + integral[:-block_size, :-block_size])
    local_mean = sums / float(block_size * block_size)
    return np.where(image.astype(np.float64) > local_mean - float(c), 255, 0).astype(np.uint8)


def segment(image: np.ndarray, method: str = "otsu", **kwargs) -> np.ndarray:
    """Convenience dispatcher returning a binary 0/255 segmentation mask."""
    name = method.lower().replace("-", "_")
    if name in {"global", "fixed"}:
        return global_threshold(image, **kwargs)
    if name == "otsu":
        return otsu_threshold(image)[1]
    if name in {"adaptive", "adaptive_mean"}:
        return adaptive_threshold(image, **kwargs)
    raise ValueError("method must be global, otsu or adaptive")
