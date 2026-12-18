"""Spatial enhancement: grayscale conversion, histograms, point transformations,
smoothing and sharpening.

Owner: Enhancement Engineer (work package 3).

Every function takes a 2-D grayscale ``uint8`` image in 0-255 (as returned by
``src.data.load_image(path, color=False)``) and returns a new ``uint8`` image
of the same shape.  The input is never modified.

Point transformations map each gray level ``r`` to a new level ``s = T(r)``
independently of its neighbours, so they are implemented with a 256-entry
look-up table (LUT): ``output = lut[image]``.

Neighbourhood filters (smoothing) slide a ``k x k`` window over the image.
Pixels outside the border are filled by reflection without repeating the edge
(``dcb|abcd|cba``), which is OpenCV's default ``BORDER_REFLECT_101`` and NumPy's
``np.pad(mode="reflect")``.  The median filter is the exception: it uses
replication (``aaa|abcd|ddd``) because that is what ``cv2.medianBlur`` does.

NumPy implementations checked against a library (see tests/test_enhancement.py):
    * :func:`to_grayscale`          vs ``cv2.cvtColor(..., COLOR_RGB2GRAY)``
    * :func:`histogram`             vs ``cv2.calcHist``
    * :func:`histogram_equalization` vs ``cv2.equalizeHist``
    * :func:`filter2d`              vs ``cv2.filter2D``
    * :func:`median_filter`         vs ``cv2.medianBlur``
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
# Colour to grayscale
# --------------------------------------------------------------------------

# ITU-R BT.601 luma weights, the ones OpenCV uses for RGB -> GRAY.  Green gets
# the largest weight because the eye is most sensitive to it.
GRAY_WEIGHTS = (0.299, 0.587, 0.114)


def to_grayscale(rgb: np.ndarray) -> np.ndarray:
    """Convert an RGB ``uint8`` image to grayscale: ``Y = 0.299 R + 0.587 G + 0.114 B``.

    The weighted sum is rounded to the nearest integer.  OpenCV computes the
    same formula in 14-bit fixed point, so the two can differ by at most one
    gray level when the exact value lies very close to ``x.5``.

    Args:
        rgb: ``(H, W, 3)`` ``uint8`` image in R, G, B channel order (as returned
            by ``src.data.load_image(path, color=True)``).

    Returns:
        ``(H, W)`` ``uint8`` grayscale image.
    """
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) RGB image, got shape {rgb.shape}")
    if rgb.dtype != np.uint8:
        raise ValueError(f"expected dtype uint8, got {rgb.dtype}")
    weights = np.asarray(GRAY_WEIGHTS, dtype=np.float64)
    return _to_uint8(rgb.astype(np.float64) @ weights)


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


# --------------------------------------------------------------------------
# Spatial filtering (smoothing)
# --------------------------------------------------------------------------


def _check_ksize(ksize: int) -> int:
    """Raise ``ValueError`` unless ``ksize`` is a positive odd integer."""
    if int(ksize) != ksize or ksize < 1 or ksize % 2 == 0:
        raise ValueError(f"kernel size must be a positive odd integer, got {ksize}")
    return int(ksize)


def _to_uint8(values: np.ndarray) -> np.ndarray:
    """Round to the nearest integer and clip to 0-255."""
    return np.clip(np.rint(values), 0, MAX_LEVEL).astype(np.uint8)


def filter2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Slide ``kernel`` over ``image`` and return the float64 response.

    For every pixel ``(y, x)`` the output is

        ``g(y, x) = sum_i sum_j w(i, j) * f(y + i - r, x + j - r)``

    where ``r = k // 2`` is the kernel radius.  This is correlation, exactly
    what ``cv2.filter2D`` computes; for the symmetric kernels used here
    (mean, Gaussian, Laplacian) it equals convolution.

    Instead of looping over the pixels, the code loops over the ``k * k``
    kernel weights and adds one shifted copy of the padded image per weight.
    The output has the same size as the input because the image is padded by
    ``r`` pixels on each side: ``(N - k + 2r) / 1 + 1 = N``.

    Args:
        image: 2-D ``uint8`` grayscale image.
        kernel: 2-D array with odd height and width.

    Returns:
        float64 array of the same shape as ``image`` (not rounded or clipped).
    """
    image = _check_gray(image)
    kernel = np.asarray(kernel, dtype=np.float64)
    if kernel.ndim != 2:
        raise ValueError("kernel must be 2-D")
    k_h, k_w = kernel.shape
    _check_ksize(k_h)
    _check_ksize(k_w)
    r_y, r_x = k_h // 2, k_w // 2
    padded = np.pad(image.astype(np.float64), ((r_y, r_y), (r_x, r_x)), mode="reflect")

    height, width = image.shape
    output = np.zeros((height, width), dtype=np.float64)
    for i in range(k_h):
        for j in range(k_w):
            output += kernel[i, j] * padded[i : i + height, j : j + width]
    return output


def mean_filter(image: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Box (mean) filter: every pixel becomes the average of its ``k x k`` window.

    Kernel: ``ones((k, k)) / k**2``.  Removes Gaussian-like noise but blurs
    edges, and one extreme (salt-and-pepper) pixel still moves the average.

    Args:
        image: 2-D ``uint8`` grayscale image.
        ksize: odd window size (3, 5, 7, ...).
    """
    ksize = _check_ksize(ksize)
    kernel = np.ones((ksize, ksize), dtype=np.float64) / ksize**2
    return _to_uint8(filter2d(image, kernel))


def gaussian_kernel(ksize: int, sigma: float | None = None) -> np.ndarray:
    """Build a normalised ``k x k`` Gaussian kernel.

    1-D weights: ``g(x) = exp(-x**2 / (2 * sigma**2))`` for ``x = -r .. r``,
    divided by their sum so the kernel adds up to 1 (flat regions keep their
    brightness).  The 2-D kernel is the outer product ``g g^T``.

    If ``sigma`` is not given, OpenCV's rule of thumb is used:
    ``sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8`` (0.8 for 3 x 3, 1.1 for 5 x 5).

    Args:
        ksize: odd kernel size.
        sigma: standard deviation in pixels; must be positive if given.
    """
    ksize = _check_ksize(ksize)
    if sigma is None:
        sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    x = np.arange(ksize, dtype=np.float64) - ksize // 2
    g = np.exp(-(x**2) / (2.0 * sigma**2))
    g /= g.sum()
    return np.outer(g, g)


def gaussian_filter(
    image: np.ndarray,
    ksize: int = 3,
    sigma: float | None = None,
) -> np.ndarray:
    """Gaussian smoothing: weighted average with weights falling off with distance.

    Close neighbours count more than far ones, so it blurs edges less than a
    mean filter of the same size and has no ringing.

    Args:
        image: 2-D ``uint8`` grayscale image.
        ksize: odd window size.
        sigma: standard deviation; ``None`` uses the OpenCV rule of thumb.
    """
    return _to_uint8(filter2d(image, gaussian_kernel(ksize, sigma)))


def median_filter(image: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Median filter: every pixel becomes the median of its ``k x k`` window.

    The median ignores a minority of extreme values, so isolated
    salt-and-pepper pixels disappear while step edges stay sharp.  It is not a
    weighted sum, so it cannot be written as a convolution.

    Border: replication (``aaa|abcd|ddd``), the same as ``cv2.medianBlur``.

    Args:
        image: 2-D ``uint8`` grayscale image.
        ksize: odd window size.
    """
    image = _check_gray(image)
    ksize = _check_ksize(ksize)
    r = ksize // 2
    padded = np.pad(image, r, mode="edge")
    # windows[y, x] is the k x k neighbourhood centred on pixel (y, x).
    windows = np.lib.stride_tricks.sliding_window_view(padded, (ksize, ksize))
    # An odd number of values has a single middle value, so the median is
    # always an existing integer gray level.
    return np.median(windows, axis=(-2, -1)).astype(np.uint8)


# --------------------------------------------------------------------------
# Sharpening
# --------------------------------------------------------------------------

LAPLACIAN_KERNEL = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = SOBEL_X.T  # [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]


def laplacian(image: np.ndarray) -> np.ndarray:
    """Second derivative ``f(x+1) + f(x-1) + f(y+1) + f(y-1) - 4 f(x, y)``.

    Zero in flat regions and on constant slopes, large on both sides of an
    edge.  Returns the signed float64 response (not clipped), which equals
    ``cv2.Laplacian(image, cv2.CV_64F, ksize=1)``.
    """
    return filter2d(image, LAPLACIAN_KERNEL)


def laplacian_sharpen(image: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Laplacian sharpening: ``g = f - strength * laplacian(f)``.

    The kernel centre is negative, so the Laplacian is subtracted: a pixel
    brighter than its neighbours gets brighter, a darker one gets darker, which
    raises contrast across edges.  Noise is amplified as well.

    Args:
        image: 2-D ``uint8`` grayscale image.
        strength: how much of the Laplacian to subtract (1.0 = classic form).
    """
    image = _check_gray(image)
    return _to_uint8(image.astype(np.float64) - strength * laplacian(image))


def sobel_gradients(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sobel first derivatives ``(gx, gy)`` as signed float64 arrays.

    ``gx`` responds to vertical edges (change from left to right) and ``gy``
    to horizontal edges.  The 1-2-1 weights smooth across the edge direction.
    """
    return filter2d(image, SOBEL_X), filter2d(image, SOBEL_Y)


def gradient_magnitude(image: np.ndarray) -> np.ndarray:
    """Gradient magnitude ``sqrt(gx**2 + gy**2)`` as float64."""
    gx, gy = sobel_gradients(image)
    return np.hypot(gx, gy)


def gradient_sharpen(image: np.ndarray, weight: float = 0.25) -> np.ndarray:
    """Gradient sharpening: ``g = f + weight * |grad f|``.

    Adds the edge strength back to the image so that edges stand out and flat
    areas (where the gradient is zero) are untouched.  Unlike the Laplacian,
    it does not create dark/bright double lines and is less sensitive to
    single-pixel noise.

    Args:
        image: 2-D ``uint8`` grayscale image.
        weight: scale of the added gradient magnitude.
    """
    image = _check_gray(image)
    return _to_uint8(image.astype(np.float64) + weight * gradient_magnitude(image))


def impulse_fraction(image: np.ndarray, jump: int = 60) -> float:
    """Share of pixels that look like salt-and-pepper impulses.

    An impulse is a pixel at 0 or 255 that differs from its 3x3 median by more
    than ``jump`` levels.  Saturated sky or black bumpers have a median near the
    same level, so they are not counted.
    """
    image = _check_gray(image)
    extreme = (image == 0) | (image == MAX_LEVEL)
    if not extreme.any():
        return 0.0
    middle = median_filter(image, 3).astype(np.int16)
    return float(np.mean(extreme & (np.abs(image.astype(np.int16) - middle) > jump)))


def remove_impulses(image: np.ndarray, limit: float = 0.003) -> np.ndarray:
    """Median 3x3 only when more than ``limit`` of the pixels are impulses."""
    return median_filter(image, 3) if impulse_fraction(image) > limit else image.copy()
