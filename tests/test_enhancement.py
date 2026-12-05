"""Checks for src/enhancement.py.

Each NumPy implementation is (1) compared with a hand-worked 3 x 3 example and
(2) compared with the OpenCV function using ``np.array_equal``.

Run with ``python -m unittest discover -s tests -v``.
"""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from src import enhancement as enh

# Hand-worked 3 x 3 patch used by several tests.
PATCH = np.array(
    [
        [1, 1, 2],
        [2, 2, 3],
        [3, 3, 3],
    ],
    dtype=np.uint8,
)


class HistogramTests(unittest.TestCase):
    """Histogram counts: hand-worked patch and cv2.calcHist."""

    def test_hand_worked_patch(self):
        # Level 1 appears 2 times, level 2 appears 3 times, level 3 appears 4 times.
        hist = enh.histogram(PATCH)
        self.assertEqual(hist.shape, (256,))
        self.assertEqual(hist[1], 2)
        self.assertEqual(hist[2], 3)
        self.assertEqual(hist[3], 4)
        self.assertEqual(hist.sum(), 9)

    def test_matches_opencv(self):
        rng = np.random.default_rng(42)
        image = rng.integers(0, 256, size=(60, 80), dtype=np.uint8)
        reference = cv2.calcHist([image], [0], None, [256], [0, 256]).ravel()
        self.assertTrue(np.array_equal(enh.histogram(image), reference.astype(np.int64)))


class HistogramEqualizationTests(unittest.TestCase):
    """Equalization: hand-worked patch and cv2.equalizeHist."""

    def test_hand_worked_patch(self):
        # N = 9, darkest level k0 = 1 with h[k0] = 2, scale = 255 / (9 - 2) = 36.43
        #   level 1: cdf 2 -> (2 - 2) * 36.43 = 0
        #   level 2: cdf 5 -> (5 - 2) * 36.43 = 109.29 -> 109
        #   level 3: cdf 9 -> (9 - 2) * 36.43 = 255
        expected = np.array(
            [
                [0, 0, 109],
                [109, 109, 255],
                [255, 255, 255],
            ],
            dtype=np.uint8,
        )
        result = enh.histogram_equalization(PATCH)
        print("\nhistogram_equalization(PATCH) =\n", result)
        self.assertTrue(np.array_equal(result, expected))

    def test_matches_opencv_on_random_images(self):
        rng = np.random.default_rng(42)
        for _ in range(20):
            low, high = sorted(rng.integers(0, 256, size=2))
            image = rng.integers(low, high + 1, size=(50, 70), dtype=np.uint8)
            self.assertTrue(
                np.array_equal(enh.histogram_equalization(image), cv2.equalizeHist(image))
            )

    def test_single_level_image_unchanged(self):
        image = np.full((4, 4), 77, dtype=np.uint8)
        self.assertTrue(np.array_equal(enh.histogram_equalization(image), image))


class PointTransformTests(unittest.TestCase):
    """Negative, log, gamma and contrast stretching look-up tables."""

    def test_negative(self):
        self.assertTrue(np.array_equal(enh.negative(PATCH), 255 - PATCH))
        self.assertTrue(np.array_equal(enh.negative(PATCH), cv2.bitwise_not(PATCH)))

    def test_gamma_hand_worked(self):
        image = np.array([[0, 64, 255]], dtype=np.uint8)
        # gamma 0.5: 255 * sqrt(64 / 255) = 127.75 -> 128; 0 and 255 are fixed points.
        self.assertTrue(
            np.array_equal(enh.gamma_transform(image, 0.5), np.array([[0, 128, 255]]))
        )
        # gamma 1 is the identity.
        self.assertTrue(np.array_equal(enh.gamma_transform(PATCH, 1.0), PATCH))

    def test_log_endpoints(self):
        image = np.array([[0, 255]], dtype=np.uint8)
        self.assertTrue(np.array_equal(enh.log_transform(image), image))

    def test_contrast_stretch_full_range(self):
        image = np.array([[100, 110], [120, 130]], dtype=np.uint8)
        result = enh.contrast_stretch(image, 0, 100)
        # 100 -> 0, 130 -> 255, 110 -> 85, 120 -> 170
        self.assertTrue(np.array_equal(result, np.array([[0, 85], [170, 255]])))

    def test_rejects_color_image(self):
        with self.assertRaises(ValueError):
            enh.negative(np.zeros((4, 4, 3), dtype=np.uint8))


def random_image(seed: int = 42, shape: tuple[int, int] = (40, 55)) -> np.ndarray:
    """Reproducible random uint8 test image."""
    return np.random.default_rng(seed).integers(0, 256, size=shape, dtype=np.uint8)


class ConvolutionTests(unittest.TestCase):
    """filter2d and the mean filter: hand-worked centre, cv2.filter2D, cv2.blur."""

    def test_mean_hand_worked_centre(self):
        # Centre pixel of PATCH with a 3 x 3 mean kernel:
        # (1 + 1 + 2 + 2 + 2 + 3 + 3 + 3 + 3) / 9 = 20 / 9 = 2.22 -> rounds to 2
        kernel = np.ones((3, 3)) / 9.0
        response = enh.filter2d(PATCH, kernel)
        print(f"\nfilter2d(PATCH, mean 3x3) centre = {response[1, 1]:.4f}")
        self.assertAlmostEqual(response[1, 1], 20 / 9)
        self.assertEqual(enh.mean_filter(PATCH, 3)[1, 1], 2)

    def test_filter2d_matches_opencv(self):
        # Same border rule (reflect-101) and float output, so the values agree
        # to floating-point precision.
        image = random_image()
        rng = np.random.default_rng(7)
        for ksize in (3, 5, 7):
            kernel = rng.normal(size=(ksize, ksize))
            ours = enh.filter2d(image, kernel)
            reference = cv2.filter2D(
                image.astype(np.float64), cv2.CV_64F, kernel,
                borderType=cv2.BORDER_REFLECT_101,
            )
            self.assertLess(np.max(np.abs(ours - reference)), 1e-9)

    def test_output_size_equals_input_size(self):
        # (N - F + 2P) / S + 1 with N = 40, F = 5, P = 2, S = 1 gives 40.
        image = random_image(shape=(40, 55))
        self.assertEqual(enh.filter2d(image, np.ones((5, 5))).shape, (40, 55))

    def test_mean_filter_matches_opencv(self):
        # cv2.blur rounds in fixed point on uint8, so allow a difference of 1 level.
        image = random_image()
        for ksize in (3, 5, 7):
            diff = np.abs(
                enh.mean_filter(image, ksize).astype(int)
                - cv2.blur(image, (ksize, ksize)).astype(int)
            )
            self.assertLessEqual(diff.max(), 1)

    def test_rejects_even_kernel(self):
        with self.assertRaises(ValueError):
            enh.mean_filter(PATCH, 4)


class GaussianTests(unittest.TestCase):
    """Gaussian kernel weights and filter against cv2.GaussianBlur."""

    def test_kernel_hand_worked(self):
        # ksize 3 -> sigma 0.8; exp(-1 / (2 * 0.64)) = 0.4578
        # 1-D weights [0.4578, 1, 0.4578] / 1.9156 = [0.2390, 0.5220, 0.2390]
        kernel = enh.gaussian_kernel(3)
        print("\ngaussian_kernel(3) =\n", np.round(kernel, 4))
        self.assertAlmostEqual(kernel.sum(), 1.0)
        self.assertAlmostEqual(kernel[1, 1], 0.5220**2, places=3)
        self.assertAlmostEqual(kernel[0, 1], 0.2390 * 0.5220, places=3)

    def test_kernel_matches_opencv(self):
        for ksize, sigma in ((3, 0.8), (5, 1.1), (7, 2.0)):
            g = cv2.getGaussianKernel(ksize, sigma)
            self.assertLess(np.max(np.abs(enh.gaussian_kernel(ksize, sigma) - g @ g.T)), 1e-12)

    def test_filter_matches_opencv(self):
        # cv2.GaussianBlur uses fixed-point arithmetic on uint8: allow 1 level.
        image = random_image()
        for ksize, sigma in ((3, 0.8), (5, 1.1), (7, 2.0)):
            ours = enh.gaussian_filter(image, ksize, sigma)
            reference = cv2.GaussianBlur(
                image, (ksize, ksize), sigma, borderType=cv2.BORDER_REFLECT_101
            )
            self.assertLessEqual(np.abs(ours.astype(int) - reference.astype(int)).max(), 1)


class MedianTests(unittest.TestCase):
    """Median filter: hand-worked centre, cv2.medianBlur, salt noise."""

    def test_hand_worked_centre(self):
        # Centre window of PATCH sorted: 1 1 2 2 [2] 3 3 3 3 -> median 2
        self.assertEqual(enh.median_filter(PATCH, 3)[1, 1], 2)

    def test_matches_opencv_exactly(self):
        image = random_image()
        for ksize in (3, 5, 7):
            self.assertTrue(
                np.array_equal(enh.median_filter(image, ksize), cv2.medianBlur(image, ksize))
            )

    def test_removes_salt_noise_where_mean_does_not(self):
        image = np.zeros((5, 5), dtype=np.uint8)
        image[2, 2] = 255  # one "salt" pixel
        self.assertEqual(enh.median_filter(image, 3).max(), 0)
        self.assertEqual(enh.mean_filter(image, 3)[2, 2], 28)  # 255 / 9 = 28.3


class SharpeningTests(unittest.TestCase):
    """Laplacian and Sobel: hand-worked centre and OpenCV."""

    def test_laplacian_hand_worked_centre(self):
        # Centre of PATCH: up 1 + down 3 + left 2 + right 3 - 4 * 2 = 1
        self.assertAlmostEqual(enh.laplacian(PATCH)[1, 1], 1.0)
        # Sharpened centre: 2 - 1 * 1 = 1
        self.assertEqual(enh.laplacian_sharpen(PATCH)[1, 1], 1)

    def test_sobel_hand_worked_centre(self):
        # gx = (2 - 1) + 2 * (3 - 2) + (3 - 3) = 3
        # gy = (3 + 2 * 3 + 3) - (1 + 2 * 1 + 2) = 7
        # |grad| = sqrt(3**2 + 7**2) = 7.6158
        gx, gy = enh.sobel_gradients(PATCH)
        self.assertAlmostEqual(gx[1, 1], 3.0)
        self.assertAlmostEqual(gy[1, 1], 7.0)
        self.assertAlmostEqual(enh.gradient_magnitude(PATCH)[1, 1], np.sqrt(58))

    def test_laplacian_matches_opencv(self):
        image = random_image()
        reference = cv2.Laplacian(image, cv2.CV_64F, ksize=1)
        self.assertLess(np.max(np.abs(enh.laplacian(image) - reference)), 1e-9)

    def test_sobel_matches_opencv(self):
        image = random_image()
        gx, gy = enh.sobel_gradients(image)
        self.assertLess(np.max(np.abs(gx - cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3))), 1e-9)
        self.assertLess(np.max(np.abs(gy - cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3))), 1e-9)

    def test_flat_image_unchanged(self):
        image = np.full((6, 6), 90, dtype=np.uint8)
        self.assertTrue(np.array_equal(enh.laplacian_sharpen(image), image))
        self.assertTrue(np.array_equal(enh.gradient_sharpen(image), image))


class GrayscaleTests(unittest.TestCase):
    """RGB to gray: hand-worked pixel and cv2.cvtColor."""

    def test_hand_worked_pixel(self):
        # (R, G, B) = (100, 150, 200):
        # 0.299 * 100 + 0.587 * 150 + 0.114 * 200 = 29.9 + 88.05 + 22.8 = 140.75 -> 141
        rgb = np.array([[[100, 150, 200], [0, 0, 0], [255, 255, 255]]], dtype=np.uint8)
        self.assertTrue(np.array_equal(enh.to_grayscale(rgb), np.array([[141, 0, 255]])))

    def test_matches_opencv(self):
        # OpenCV rounds in 14-bit fixed point: allow a difference of 1 level.
        rgb = np.random.default_rng(3).integers(0, 256, size=(40, 55, 3), dtype=np.uint8)
        diff = np.abs(
            enh.to_grayscale(rgb).astype(int)
            - cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(int)
        )
        self.assertLessEqual(diff.max(), 1)

    def test_rejects_gray_input(self):
        with self.assertRaises(ValueError):
            enh.to_grayscale(PATCH)


if __name__ == "__main__":
    unittest.main()
