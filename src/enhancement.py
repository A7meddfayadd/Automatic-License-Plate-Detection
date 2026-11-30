"""Spatial enhancement: histograms and point transformations.

Owner: Enhancement Engineer (work package 3).

Every function takes a 2-D grayscale ``uint8`` image in 0-255 (as returned by
``src.data.load_image(path, color=False)``) and returns a new ``uint8`` image
of the same shape.  The input is never modified.

Point transformations map each gray level ``r`` to a new level ``s = T(r)``
independently of its neighbours, so they are implemented with a 256-entry
look-up table (LUT): ``output = lut[image]``.

NumPy implementations checked against a library (see tests/test_enhancement.py):
    * :func:`histogram`             vs ``cv2.calcHist``
    * :func:`histogram_equalization` vs ``cv2.equalizeHist``

Smoothing and sharpening filters are added in the next step.
"""

from __future__ import annotations

import numpy as np

LEVELS = 256  # number of gray levels in a uint8 image
MAX_LEVEL = LEVELS - 1  # 255


def _check_gray(image: np.ndarray) -> np.ndarray:
    """Raise ``ValueError`` unless ``image`` is a 2-D ``uint8`` array."""
    image = np.asarray(image)
    if image.ndim != 2:
        raise ValueError(f"expected a 2-D grayscale image, got shape {image.shape}")
    if image.dtype != np.uint8:
        raise ValueError(f"expected dtype uint8, got {image.dtype}")
    return image


def _apply_lut(image: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Round, clip to 0-255 and apply a 256-entry LUT to ``image``."""
    lut = np.clip(np.rint(values), 0, MAX_LEVEL).astype(np.uint8)
    return lut[image]


# --------------------------------------------------------------------------
# Histogram
# --------------------------------------------------------------------------


def histogram(image: np.ndarray) -> np.ndarray:
    """Count how many pixels have each gray level.

    Args:
        image: 2-D ``uint8`` grayscale image.

    Returns:
        ``(256,)`` int64 array; entry ``k`` is the number of pixels equal to ``k``.
    """
    image = _check_gray(image)
    return np.bincount(image.ravel(), minlength=LEVELS)


# --------------------------------------------------------------------------
# Point transformations
# --------------------------------------------------------------------------


def negative(image: np.ndarray) -> np.ndarray:
    """Image negative: ``s = 255 - r``.

    Dark details on a bright background become bright on dark; it does not add
    contrast, it only inverts it.
    """
    image = _check_gray(image)
    levels = np.arange(LEVELS, dtype=np.float64)
    return _apply_lut(image, MAX_LEVEL - levels)


def log_transform(image: np.ndarray) -> np.ndarray:
    """Log transformation: ``s = c * log(1 + r)`` with ``c = 255 / log(256)``.

    Expands dark gray levels and compresses bright ones.  ``c`` is chosen so
    that 255 maps to 255.
    """
    image = _check_gray(image)
    levels = np.arange(LEVELS, dtype=np.float64)
    c = MAX_LEVEL / np.log(LEVELS)
    return _apply_lut(image, c * np.log1p(levels))


def gamma_transform(image: np.ndarray, gamma: float) -> np.ndarray:
    """Power-law (gamma) transformation: ``s = 255 * (r / 255) ** gamma``.

    ``gamma < 1`` brightens dark images, ``gamma > 1`` darkens bright ones and
    ``gamma = 1`` leaves the image unchanged.

    Args:
        image: 2-D ``uint8`` grayscale image.
        gamma: positive exponent.
    """
    image = _check_gray(image)
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    levels = np.arange(LEVELS, dtype=np.float64)
    return _apply_lut(image, MAX_LEVEL * (levels / MAX_LEVEL) ** gamma)


def contrast_stretch(
    image: np.ndarray,
    low_percentile: float = 2.0,
    high_percentile: float = 98.0,
) -> np.ndarray:
    """Linear contrast stretching between two percentiles.

    Gray level ``a`` (the low percentile) maps to 0, ``b`` (the high
    percentile) maps to 255, and levels in between are scaled linearly:
    ``s = 255 * (r - a) / (b - a)``, clipped to 0-255.  Using percentiles
    instead of the exact min and max keeps a few extreme pixels from
    cancelling the stretch.

    Args:
        image: 2-D ``uint8`` grayscale image.
        low_percentile: percentile mapped to 0.
        high_percentile: percentile mapped to 255.
    """
    image = _check_gray(image)
    if not 0.0 <= low_percentile < high_percentile <= 100.0:
        raise ValueError("need 0 <= low_percentile < high_percentile <= 100")
    a, b = np.percentile(image, [low_percentile, high_percentile])
    if b <= a:  # flat image: nothing to stretch
        return image.copy()
    levels = np.arange(LEVELS, dtype=np.float64)
    return _apply_lut(image, MAX_LEVEL * (levels - a) / (b - a))


def histogram_equalization(image: np.ndarray) -> np.ndarray:
    """Global histogram equalization, written to match ``cv2.equalizeHist``.

    Steps:
        1. ``h = histogram(image)``; ``k0`` is the first level with ``h > 0``.
        2. ``cdf[k] = h[0] + ... + h[k]`` (cumulative count).
        3. ``s_k = round((cdf[k] - h[k0]) * 255 / (N - h[k0]))`` where ``N`` is
           the number of pixels.  Subtracting ``h[k0]`` makes the darkest
           level present map to 0, so the output always uses the full 0-255
           range.

    OpenCV computes the scale factor in 32-bit float and rounds half to even;
    this function does the same so the two outputs are identical.

    Args:
        image: 2-D ``uint8`` grayscale image.

    Returns:
        Equalized ``uint8`` image of the same shape.
    """
    image = _check_gray(image)
    hist = histogram(image)
    total = image.size
    k0 = int(np.flatnonzero(hist)[0])  # darkest level present
    if hist[k0] == total:  # single gray level: OpenCV returns it unchanged
        return image.copy()

    cdf = np.cumsum(hist)
    scale = np.float32(MAX_LEVEL) / np.float32(total - hist[k0])
    values = (cdf - hist[k0]).astype(np.float32) * scale
    values[:k0] = 0  # levels darker than k0 never occur
    return _apply_lut(image, values)
