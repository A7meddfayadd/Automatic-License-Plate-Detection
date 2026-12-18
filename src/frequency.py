"""Frequency-domain filtering with NumPy: centred DFT, low-pass filters, cutoff study.

The spectrum is shifted so that the zero frequency is at ``(rows // 2, cols // 2)``;
D(u, v) is the distance from that point, in frequency samples.
"""

from __future__ import annotations

import numpy as np


def centered_dft_2d(image: np.ndarray) -> np.ndarray:
    """Compute centered 2D Discrete Fourier Transform using NumPy FFT."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale array, got shape {arr.shape}")
    return np.fft.fftshift(np.fft.fft2(arr))


def inverse_centered_dft_2d(shifted_spectrum: np.ndarray, output_dtype=np.uint8) -> np.ndarray:
    """Invert a centered 2D DFT spectrum back to the spatial domain."""
    unshifted = np.fft.ifftshift(shifted_spectrum)
    spatial = np.real(np.fft.ifft2(unshifted))
    if np.issubdtype(np.dtype(output_dtype), np.integer):
        info = np.iinfo(np.dtype(output_dtype))
        return np.clip(np.rint(spatial), info.min, info.max).astype(output_dtype)
    return spatial.astype(output_dtype)


def _distance_grid(shape: tuple[int, int]) -> np.ndarray:
    """Distance D(u, v) from the center (M // 2, N // 2) of a (M, N) frequency grid."""
    rows, cols = shape
    u = np.arange(rows, dtype=np.float64) - (rows // 2)
    v = np.arange(cols, dtype=np.float64) - (cols // 2)
    vv, uu = np.meshgrid(v, u)
    return np.sqrt(uu ** 2 + vv ** 2)


def ideal_lowpass_filter(shape: tuple[int, int], d0: float) -> np.ndarray:
    """Ideal low-pass transfer function H(u, v) with cutoff radius D0."""
    if d0 <= 0:
        raise ValueError("Cutoff frequency d0 must be positive.")
    dist = _distance_grid(shape)
    return (dist <= d0).astype(np.float64)


def butterworth_lowpass_filter(
    shape: tuple[int, int], d0: float, order: int = 2
) -> np.ndarray:
    """Butterworth low-pass transfer function H(u, v) = 1 / (1 + (D(u,v)/D0)^(2*n))."""
    if d0 <= 0:
        raise ValueError("Cutoff frequency d0 must be positive.")
    if order < 1:
        raise ValueError("Filter order must be >= 1.")
    dist = _distance_grid(shape)
    return 1.0 / (1.0 + (dist / float(d0)) ** (2 * order))


def gaussian_lowpass_filter(shape: tuple[int, int], d0: float) -> np.ndarray:
    """Gaussian low-pass transfer function H(u, v) = exp(-D(u,v)^2 / (2 * D0^2))."""
    if d0 <= 0:
        raise ValueError("Cutoff frequency d0 must be positive.")
    dist = _distance_grid(shape)
    return np.exp(-(dist ** 2) / (2.0 * (float(d0) ** 2)))


def apply_frequency_filter(
    image: np.ndarray,
    filter_type: str,
    d0: float,
    order: int = 2,
) -> np.ndarray:
    """Apply ideal, butterworth, or gaussian low-pass filter to a 2D image."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale array, got shape {arr.shape}")

    spectrum = centered_dft_2d(arr)
    kind = filter_type.lower()
    if kind == "ideal":
        h = ideal_lowpass_filter(arr.shape, d0)
    elif kind == "butterworth":
        h = butterworth_lowpass_filter(arr.shape, d0, order=order)
    elif kind == "gaussian":
        h = gaussian_lowpass_filter(arr.shape, d0)
    else:
        raise ValueError(
            f"Unsupported filter_type '{filter_type}'. "
            "Use 'ideal', 'butterworth', or 'gaussian'."
        )

    filtered_spectrum = spectrum * h
    return inverse_centered_dft_2d(filtered_spectrum, output_dtype=image.dtype)


def cutoff_study(
    image: np.ndarray,
    reference: np.ndarray,
    filter_type: str = "butterworth",
    d0_values: tuple[float, float, float] = (15.0, 30.0, 60.0),
    order: int = 2,
) -> list[dict]:
    """Run D0 study across 3 cutoff values and return MSE and PSNR metrics."""
    from .restoration import compute_mse, compute_psnr

    results = []
    for d0 in d0_values:
        restored = apply_frequency_filter(image, filter_type=filter_type, d0=d0, order=order)
        results.append({
            "filter_type": filter_type,
            "d0": d0,
            "mse": compute_mse(reference, restored),
            "psnr": compute_psnr(reference, restored),
        })
    return results
