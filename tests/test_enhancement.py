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


if __name__ == "__main__":
    unittest.main()
