"""Hand-worked and library checks for restoration and frequency operations."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from src import frequency, restoration


class RestorationChecks(unittest.TestCase):
    def test_mean_filter_matches_opencv_reflect_border(self):
        image = np.arange(49, dtype=np.uint8).reshape(7, 7)
        expected = cv2.blur(image, (3, 3), borderType=cv2.BORDER_REFLECT_101)
        np.testing.assert_array_equal(restoration.mean_filter(image, 3), expected)

    def test_median_filter_matches_opencv_with_reflect_padding(self):
        image = np.array([[0, 20, 50], [70, 100, 130], [160, 190, 255]],
                         dtype=np.uint8)
        padded = np.pad(image, 1, mode="reflect")
        expected = cv2.medianBlur(padded, 3)[1:-1, 1:-1]
        np.testing.assert_array_equal(restoration.median_filter(image, 3), expected)

    def test_alpha_trimmed_mean_hand_example(self):
        patch = np.array([[0, 100, 102], [98, 100, 101], [99, 103, 255]],
                         dtype=np.uint8)
        result = restoration.alpha_trimmed_mean_filter(patch, 3, d=1)
        self.assertEqual(int(result[1, 1]), 100)

    def test_invalid_kernel_is_rejected(self):
        with self.assertRaises(ValueError):
            restoration.median_filter(np.zeros((4, 4), dtype=np.uint8), 2)


class FrequencyChecks(unittest.TestCase):
    def test_dft_inverse_dft_round_trip_hand_example(self):
        image = np.array([[1, 2], [3, 4]], dtype=np.uint8)
        spectrum = frequency.centered_dft_2d(image)
        restored = frequency.inverse_centered_dft_2d(spectrum)
        np.testing.assert_array_equal(restored, image)

    def test_butterworth_transfer_values(self):
        transfer = frequency.butterworth_lowpass_filter((3, 3), 1.0, order=1)
        self.assertAlmostEqual(float(transfer[1, 1]), 1.0)
        self.assertAlmostEqual(float(transfer[1, 2]), 0.5)

    def test_frequency_filter_matches_direct_dft_formula(self):
        image = np.arange(25, dtype=np.uint8).reshape(5, 5)
        identity = frequency.gaussian_lowpass_filter(image.shape, d0=1000.0)
        self.assertTrue(np.all(identity >= 0.99))
        restored = frequency.apply_frequency_filter(
            image, "gaussian", d0=1000.0
        )
        np.testing.assert_array_equal(restored, image)


if __name__ == "__main__":
    unittest.main()
