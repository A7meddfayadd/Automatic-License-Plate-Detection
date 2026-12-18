"""Library checks for restoration filters, Roberts and adaptive thresholding.

Every result is compared on the whole image, borders included. ``P`` is the 3x3
patch used for the hand-worked examples of the report.
"""

from __future__ import annotations

import unittest

import cv2
import numpy as np
from scipy import ndimage

from src import frequency, restoration, segmentation

P = np.array([[1, 1, 2], [2, 2, 3], [3, 3, 3]], dtype=np.uint8)
BORDER = "mirror"  # SciPy name of the reflect-101 border used by the project
IMAGE = np.random.default_rng(42).integers(0, 256, (31, 44), dtype=np.uint8)


class RestorationLibraryTests(unittest.TestCase):
    """Order-statistic filters against SciPy with the same reflected border."""

    def test_order_statistics_hand_worked_centre(self):
        self.assertEqual(restoration.max_filter(P, 3)[1, 1], 3)
        self.assertEqual(restoration.min_filter(P, 3)[1, 1], 1)
        self.assertEqual(restoration.midpoint_filter(P, 3)[1, 1], 2)

    def test_max_min_median_match_scipy(self):
        pairs = ((restoration.max_filter, ndimage.maximum_filter),
                 (restoration.min_filter, ndimage.minimum_filter),
                 (restoration.median_filter, ndimage.median_filter))
        for size in (3, 5):
            for ours, library in pairs:
                expected = library(IMAGE, size=size, mode=BORDER)
                self.assertTrue(np.array_equal(ours(IMAGE, size), expected))

    def test_midpoint_matches_scipy(self):
        high = ndimage.maximum_filter(IMAGE, size=3, mode=BORDER).astype(np.float64)
        low = ndimage.minimum_filter(IMAGE, size=3, mode=BORDER).astype(np.float64)
        difference = restoration.midpoint_filter(IMAGE, 3) - (high + low) / 2
        self.assertLessEqual(np.max(np.abs(difference)), 0.5)  # uint8 rounding

    def test_alpha_trimmed_matches_scipy_rank_filters(self):
        # d = 2 of 9 values: the mean of the sorted values with rank 2 to 6.
        ranks = [ndimage.rank_filter(IMAGE, rank, size=3, mode=BORDER).astype(np.float64)
                 for rank in range(2, 7)]
        difference = restoration.alpha_trimmed_mean_filter(IMAGE, 3, 2) - np.mean(ranks, 0)
        self.assertLessEqual(np.max(np.abs(difference)), 0.5 + 1e-9)


class SegmentationLibraryTests(unittest.TestCase):
    """Roberts and adaptive thresholding against OpenCV."""

    def test_roberts_hand_worked_centre(self):
        gx, gy = segmentation.roberts_gradients(P)
        self.assertEqual((gx[1, 1], gy[1, 1]), (2 - 3, 3 - 3))

    def test_roberts_matches_filter2d(self):
        gx, gy = segmentation.roberts_gradients(IMAGE)
        for ours, kernel in ((gx, [[1, 0], [0, -1]]), (gy, [[0, 1], [-1, 0]])):
            expected = cv2.filter2D(IMAGE, cv2.CV_64F, np.array(kernel, np.float64),
                                    anchor=(0, 0), borderType=cv2.BORDER_REFLECT_101)
            self.assertTrue(np.array_equal(ours, expected))

    def test_adaptive_matches_local_mean(self):
        for block, c in ((11, 2), (21, -20)):
            mean = cv2.blur(IMAGE.astype(np.float64), (block, block),
                            borderType=cv2.BORDER_REFLECT_101)
            expected = np.where(IMAGE > mean - c, 255, 0)
            result = segmentation.adaptive_threshold(IMAGE, block, c)
            self.assertTrue(np.array_equal(result, expected))


class FrequencyLibraryTests(unittest.TestCase):
    """A Gaussian low-pass filter is the same as circular spatial smoothing."""

    def test_gaussian_low_pass_matches_spatial_gaussian(self):
        image = IMAGE[:31, :31].astype(np.float64)
        cutoff = 5.0
        sigma = 31 / (2 * np.pi * cutoff)
        ours = frequency.apply_frequency_filter(image, "gaussian", cutoff)
        expected = ndimage.gaussian_filter(image, sigma, mode="wrap", truncate=8)
        self.assertLess(np.max(np.abs(ours - expected)), 0.5)


if __name__ == "__main__":
    unittest.main()
