import unittest

import numpy as np
from src.restoration import (
    mean_filter,
    median_filter,
    max_filter,
    min_filter,
    midpoint_filter,
    alpha_trimmed_mean_filter,
    compute_mse,
    compute_psnr,
)
from src.frequency import (
    centered_dft_2d,
    inverse_centered_dft_2d,
    ideal_lowpass_filter,
    butterworth_lowpass_filter,
    gaussian_lowpass_filter,
    apply_frequency_filter,
    cutoff_study,
)


def test_spatial_filters_shapes_and_types():
    img = np.arange(64, dtype=np.uint8).reshape(8, 8)
    for fn in [mean_filter, median_filter, max_filter, min_filter, midpoint_filter]:
        out = fn(img, kernel_size=3)
        assert out.shape == img.shape
        assert out.dtype == np.uint8

    trimmed = alpha_trimmed_mean_filter(img, kernel_size=3, d=2)
    assert trimmed.shape == img.shape
    assert trimmed.dtype == np.uint8


def test_alpha_trimmed_hand_example():
    # Hand-checked 3x3 patch with 1 salt (255) and 1 pepper (0) outlier
    patch = np.array([
        [0,   100, 102],
        [98,  100, 101],
        [99,  103, 255],
    ], dtype=np.uint8)
    # Sorted: [0, 98, 99, 100, 100, 101, 102, 103, 255]
    # Trimming d=1 from each end leaves 7 values: sum = 703 -> 703/7 = 100.43 -> 100
    out = alpha_trimmed_mean_filter(patch, kernel_size=3, d=1)
    assert out[1, 1] == 100


def test_butterworth_hand_examples():
    # 3x3 and 5x5 hand-checked transfer functions
    h3 = butterworth_lowpass_filter((3, 3), d0=1.0, order=1)
    assert h3.shape == (3, 3)
    # Center (1,1) has D=0 -> H=1.0; adjacent (1,2) has D=1.0 -> H=1/(1+1)=0.5
    assert np.isclose(h3[1, 1], 1.0)
    assert np.isclose(h3[1, 2], 0.5)

    h5 = butterworth_lowpass_filter((5, 5), d0=2.0, order=2)
    assert h5.shape == (5, 5)
    assert np.isclose(h5[2, 2], 1.0)
    assert np.isclose(h5[2, 4], 0.5)


def test_dft_roundtrip():
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)
    spec = centered_dft_2d(img)
    recon = inverse_centered_dft_2d(spec, output_dtype=np.uint8)
    assert compute_mse(img, recon) < 1e-6
    assert np.isinf(compute_psnr(img, recon))


def test_lowpass_filters_and_d0_study():
    rng = np.random.default_rng(0)
    clean = rng.integers(50, 200, size=(32, 32), dtype=np.uint8)
    noise = rng.normal(0, 15, size=(32, 32))
    noisy = np.clip(clean.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    for ftype in ["ideal", "butterworth", "gaussian"]:
        filtered = apply_frequency_filter(noisy, filter_type=ftype, d0=10.0, order=2)
        assert filtered.shape == noisy.shape
        assert filtered.dtype == np.uint8

    assert ideal_lowpass_filter((16, 16), 4.0).shape == (16, 16)
    assert butterworth_lowpass_filter((16, 16), 4.0, order=2).shape == (16, 16)
    assert gaussian_lowpass_filter((16, 16), 4.0).shape == (16, 16)

    study = cutoff_study(noisy, clean, filter_type="butterworth", d0_values=(5.0, 10.0, 20.0))
    assert len(study) == 3
    for row in study:
        assert "mse" in row and "psnr" in row


def load_tests(loader, tests, pattern):
    """Let ``python -m unittest`` run the plain test functions of this file."""
    functions = [value for name, value in globals().items() if name.startswith("test_")]
    return unittest.TestSuite(unittest.FunctionTestCase(f) for f in functions)
