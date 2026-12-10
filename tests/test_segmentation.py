"""Hand-worked and OpenCV-reference tests for segmentation primitives."""
from __future__ import annotations

import unittest

import cv2
import numpy as np

from src import segmentation as seg


class GradientOperators(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((9, 11), dtype=np.uint8)
        self.image[:, 5:] = 200

    def test_sobel_matches_opencv(self):
        gx, gy = seg.sobel_gradients(self.image)
        expected_x = cv2.Sobel(self.image, cv2.CV_64F, 1, 0, ksize=3,
                               borderType=cv2.BORDER_REFLECT_101)
        expected_y = cv2.Sobel(self.image, cv2.CV_64F, 0, 1, ksize=3,
                               borderType=cv2.BORDER_REFLECT_101)
        np.testing.assert_array_equal(gx, expected_x)
        np.testing.assert_array_equal(gy, expected_y)

    def test_prewitt_matches_filter2d(self):
        gx, gy = seg.prewitt_gradients(self.image)
        kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], np.float64)
        np.testing.assert_array_equal(
            gx, cv2.filter2D(self.image, cv2.CV_64F, kx,
                             borderType=cv2.BORDER_REFLECT_101))
        np.testing.assert_array_equal(
            gy, cv2.filter2D(self.image, cv2.CV_64F, kx.T,
                             borderType=cv2.BORDER_REFLECT_101))

    def test_gradient_magnitude(self):
        result = seg.gradient_magnitude(np.array([[3.0]]), np.array([[4.0]]))
        self.assertEqual(result[0, 0], 5.0)

    def test_laplacian_matches_opencv(self):
        expected = cv2.Laplacian(self.image, cv2.CV_64F, ksize=1,
                                 borderType=cv2.BORDER_REFLECT_101)
        np.testing.assert_array_equal(seg.laplacian_response(self.image), expected)

    def test_log_output_shape_and_dtype(self):
        response = seg.log_response(self.image, size=5, sigma=1.0)
        self.assertEqual(response.shape, self.image.shape)
        self.assertEqual(response.dtype, np.float64)

    def test_all_edge_maps_are_uint8_same_shape(self):
        for method in ("roberts", "prewitt", "sobel", "laplacian", "log"):
            result = seg.edge_map(method, self.image)
            self.assertEqual(result.shape, self.image.shape)
            self.assertEqual(result.dtype, np.uint8)
            self.assertGreaterEqual(int(result.min()), 0)
            self.assertLessEqual(int(result.max()), 255)


class Thresholding(unittest.TestCase):
    def test_global_threshold_hand_worked(self):
        image = np.array([[0, 100, 127, 128, 255]], dtype=np.uint8)
        expected = np.array([[0, 0, 0, 255, 255]], dtype=np.uint8)
        np.testing.assert_array_equal(seg.global_threshold(image, 127), expected)

    def test_otsu_separates_two_levels(self):
        # Hand-worked 2x3 histogram: three pixels at 10 and three at 200.
        image = np.array([[10, 10, 10], [200, 200, 200]], dtype=np.uint8)
        threshold, mask = seg.otsu_threshold(image)
        self.assertGreaterEqual(threshold, 10)
        self.assertLess(threshold, 200)
        np.testing.assert_array_equal(mask, [[0, 0, 0], [255, 255, 255]])

    def test_otsu_matches_opencv_threshold_value(self):
        image = np.random.default_rng(12).integers(0, 256, (50, 60), dtype=np.uint8)
        expected, _ = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        self.assertEqual(seg.otsu_threshold_value(image), int(expected))

    def test_adaptive_threshold_shape_and_binary_values(self):
        image = np.tile(np.arange(31, dtype=np.uint8), (25, 1))
        result = seg.adaptive_threshold(image, block_size=11, c=2)
        self.assertEqual(result.shape, image.shape)
        self.assertTrue(set(np.unique(result)).issubset({0, 255}))

    def test_flat_image_otsu_is_valid(self):
        image = np.full((8, 8), 90, dtype=np.uint8)
        threshold, mask = seg.otsu_threshold(image)
        self.assertEqual(threshold, 0)
        self.assertTrue(np.all(mask == 255))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            seg.global_threshold(np.zeros((3, 3), np.uint8), 300)
        with self.assertRaises(ValueError):
            seg.adaptive_threshold(np.zeros((3, 3), np.uint8), block_size=4)
        with self.assertRaises(ValueError):
            seg.edge_map("canny", np.zeros((3, 3), np.uint8))


if __name__ == "__main__":
    unittest.main()
