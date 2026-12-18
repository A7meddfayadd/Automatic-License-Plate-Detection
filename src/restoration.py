"""Spatial restoration filters written in NumPy (sliding windows, reflect-101 borders).

Mean-type filters (mean, midpoint, alpha-trimmed) and order-statistic filters
(median, max, min). All keep the size and data type of the input image.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import metrics


def _prepare_image(image: np.ndarray) -> tuple[np.ndarray, np.dtype]:
    """Convert input image to float64 and preserve original dtype."""
    orig_dtype = image.dtype
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")
    return arr, orig_dtype


def _finalize_image(arr: np.ndarray, orig_dtype: np.dtype) -> np.ndarray:
    """Clip and cast back to original dtype."""
    if np.issubdtype(orig_dtype, np.integer):
        info = np.iinfo(orig_dtype)
        return np.clip(np.rint(arr), info.min, info.max).astype(orig_dtype)
    return arr.astype(orig_dtype)


def _window_reduce(
    image: np.ndarray, kernel_size: int, reducer, return_dtype=None
) -> np.ndarray:
    """Apply ``reducer`` to the flattened ``k x k`` window around every pixel."""
    if kernel_size % 2 == 0 or kernel_size < 1:
        raise ValueError("kernel_size must be a positive odd integer.")
    arr, orig_dtype = _prepare_image(image)
    out_dtype = return_dtype if return_dtype is not None else orig_dtype
    pad = kernel_size // 2

    if arr.ndim == 2:
        padded = np.pad(arr, ((pad, pad), (pad, pad)), mode="reflect")
        windows = sliding_window_view(padded, (kernel_size, kernel_size))
        flat = windows.reshape(arr.shape[0], arr.shape[1], -1)
        res = reducer(flat)
        return _finalize_image(res, out_dtype)

    channels = []
    for c in range(arr.shape[2]):
        padded_c = np.pad(arr[:, :, c], ((pad, pad), (pad, pad)), mode="reflect")
        win_c = sliding_window_view(padded_c, (kernel_size, kernel_size))
        flat_c = win_c.reshape(arr.shape[0], arr.shape[1], -1)
        channels.append(reducer(flat_c))
    res = np.stack(channels, axis=2)
    return _finalize_image(res, out_dtype)


def mean_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Spatial arithmetic mean filter."""
    return _window_reduce(image, kernel_size, lambda w: np.mean(w, axis=-1))


def median_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Spatial median filter."""
    return _window_reduce(image, kernel_size, lambda w: np.median(w, axis=-1))


def max_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Spatial max filter."""
    return _window_reduce(image, kernel_size, lambda w: np.max(w, axis=-1))


def min_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Spatial min filter."""
    return _window_reduce(image, kernel_size, lambda w: np.min(w, axis=-1))


def midpoint_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Spatial midpoint filter: 0.5 * (min + max) within each window."""
    def _midpoint(w: np.ndarray) -> np.ndarray:
        return 0.5 * (np.min(w, axis=-1) + np.max(w, axis=-1))
    return _window_reduce(image, kernel_size, _midpoint)


def alpha_trimmed_mean_filter(
    image: np.ndarray, kernel_size: int = 3, d: int = 2
) -> np.ndarray:
    """
    Alpha-trimmed mean filter implemented with NumPy.
    Removes `d` lowest and `d` highest values in each window,
    then averages the remaining entries.
    """
    if kernel_size % 2 == 0 or kernel_size < 1:
        raise ValueError("kernel_size must be a positive odd integer.")
    n_elems = kernel_size * kernel_size
    if d < 0 or 2 * d >= n_elems:
        raise ValueError(f"Trim parameter d={d} must satisfy 0 <= 2*d < {n_elems}.")

    def _alpha_trim(w: np.ndarray) -> np.ndarray:
        sorted_w = np.sort(w, axis=-1)
        trimmed = sorted_w[..., d : n_elems - d]
        return np.mean(trimmed, axis=-1)

    return _window_reduce(image, kernel_size, _alpha_trim)


# One implementation for the whole project: these names are kept for the tests.
compute_mse = metrics.mse
compute_psnr = metrics.psnr
