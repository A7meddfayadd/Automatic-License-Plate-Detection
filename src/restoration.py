import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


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


def _window_reduce(image: np.ndarray, kernel_size: int, reducer, return_dtype=None) -> np.ndarray:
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


def alpha_trimmed_mean_filter(image: np.ndarray, kernel_size: int = 3, d: int = 2) -> np.ndarray:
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


def compute_mse(reference: np.ndarray, restored: np.ndarray) -> float:
    """Mean Squared Error between reference and restored images."""
    ref = np.asarray(reference, dtype=np.float64)
    res = np.asarray(restored, dtype=np.float64)
    if ref.shape != res.shape:
        raise ValueError(f"Shape mismatch: {ref.shape} vs {res.shape}")
    return float(np.mean((ref - res) ** 2))


def compute_psnr(reference: np.ndarray, restored: np.ndarray, max_val: float = 255.0) -> float:
    """Peak Signal-to-Noise Ratio (dB)."""
    mse = compute_mse(reference, restored)
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((max_val ** 2) / mse))
