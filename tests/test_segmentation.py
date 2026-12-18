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


class SobelXEdgeMap(unittest.TestCase):
    """Directional edge map: absolute Sobel gx, scaled to 0-255 by its own peak."""

    def setUp(self):
        # Vertical step: left 5 columns 0, right 6 columns 200.
        self.vertical_step = np.zeros((9, 11), dtype=np.uint8)
        self.vertical_step[:, 5:] = 200
        # Horizontal step: top 4 rows 0, bottom 5 rows 200.
        self.horizontal_step = np.zeros((9, 11), dtype=np.uint8)
        self.horizontal_step[4:, :] = 200
        self.random_image = np.random.default_rng(7).integers(
            0, 256, (40, 50), dtype=np.uint8)

    @staticmethod
    def _step_columns(shape=(9, 11), columns=(4, 5)):
        """Expected map of a vertical step: 255 in ``columns``, 0 elsewhere."""
        expected = np.zeros(shape, dtype=np.uint8)
        expected[:, list(columns)] = 255
        return expected

    # 1. Output shape and dtype -------------------------------------------

    def test_output_shape_and_dtype(self):
        result = seg.sobel_x_edge_map(self.vertical_step)
        self.assertEqual(result.shape, self.vertical_step.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_output_is_scaled_to_its_own_peak(self):
        result = seg.sobel_x_edge_map(self.random_image)
        self.assertEqual(result.shape, self.random_image.shape)
        self.assertGreaterEqual(int(result.min()), 0)
        self.assertEqual(int(result.max()), 255)

    def test_input_is_not_modified(self):
        original = self.random_image.copy()
        seg.sobel_x_edge_map(self.random_image)
        np.testing.assert_array_equal(self.random_image, original)

    # 2. Response to vertical edges ---------------------------------------

    def test_vertical_step_hand_worked(self):
        # Sobel weights 1-2-1 sum to 4, so gx = 4 * 200 = 800 in columns 4 and 5
        # and 0 elsewhere (reflected borders see a constant row). The peak 800
        # scales to 255.
        np.testing.assert_array_equal(
            seg.sobel_x_edge_map(self.vertical_step), self._step_columns())

    def test_light_to_dark_edge_gives_same_map(self):
        # The sign of gx flips; the absolute value does not.
        np.testing.assert_array_equal(
            seg.sobel_x_edge_map(255 - self.vertical_step),
            seg.sobel_x_edge_map(self.vertical_step))

    def test_low_contrast_step_is_scaled_up_to_255(self):
        # gx = 4 * 20 = 80 is far below 255, yet the strongest edge of the image
        # must still map to 255: the scaling uses the image's own peak.
        faint = np.zeros((9, 11), dtype=np.uint8)
        faint[:, 5:] = 20
        np.testing.assert_array_equal(
            seg.sobel_x_edge_map(faint), self._step_columns())

    def test_vertical_stripes_respond_strongly(self):
        columns = (np.arange(50) // 4) % 2 * 200
        stripes = np.tile(columns.astype(np.uint8), (40, 1))
        result = seg.sobel_x_edge_map(stripes)
        self.assertEqual(int(result.max()), 255)
        self.assertGreater(float(np.mean(result > 0)), 0.3)

    def test_matches_normalised_opencv_sobel_x(self):
        gx = cv2.Sobel(self.random_image, cv2.CV_64F, 1, 0, ksize=3,
                       borderType=cv2.BORDER_REFLECT_101)
        magnitude = np.abs(gx)
        expected = np.rint(magnitude * (255.0 / magnitude.max())).astype(np.uint8)
        np.testing.assert_array_equal(seg.sobel_x_edge_map(self.random_image), expected)

    # 3. Zero response to horizontal edges --------------------------------

    def test_horizontal_step_gives_zero(self):
        # Every row is constant, so the left-to-right derivative is 0 everywhere,
        # including the reflected borders.
        result = seg.sobel_x_edge_map(self.horizontal_step)
        np.testing.assert_array_equal(result, np.zeros_like(self.horizontal_step))

    def test_horizontal_stripes_give_zero(self):
        rows = (np.arange(40) // 4) % 2 * 200
        stripes = np.tile(rows.astype(np.uint8)[:, None], (1, 50))
        self.assertEqual(int(seg.sobel_x_edge_map(stripes).max()), 0)

    def test_full_magnitude_responds_to_horizontal_edge_but_sobel_x_does_not(self):
        # Documents why the directional map exists.
        self.assertEqual(int(seg.edge_map("sobel", self.horizontal_step).max()), 255)
        self.assertEqual(int(seg.sobel_x_edge_map(self.horizontal_step).max()), 0)

    # 4. Flat image behaviour ---------------------------------------------

    def test_flat_image_gives_all_zeros(self):
        for level in (0, 90, 255):
            with self.subTest(level=level):
                result = seg.sobel_x_edge_map(np.full((8, 12), level, dtype=np.uint8))
                self.assertEqual(result.dtype, np.uint8)
                self.assertEqual(result.shape, (8, 12))
                self.assertEqual(int(result.max()), 0)

    # 5. Invalid input -----------------------------------------------------

    def test_invalid_inputs_raise_value_error(self):
        invalid = {
            "float64 image": self.random_image.astype(np.float64),
            "int64 image": self.random_image.astype(np.int64),
            "3-D image": np.dstack([self.random_image] * 3),
            "1-D array": np.arange(10, dtype=np.uint8),
            "empty image": np.zeros((0, 0), dtype=np.uint8),
        }
        for label, image in invalid.items():
            with self.subTest(label):
                with self.assertRaises(ValueError):
                    seg.sobel_x_edge_map(image)

    # 6. Compatibility with otsu_threshold --------------------------------

    def test_otsu_marks_the_edge_columns(self):
        edges = seg.sobel_x_edge_map(self.vertical_step)
        threshold, mask = seg.otsu_threshold(edges)
        self.assertGreaterEqual(threshold, 0)
        self.assertLess(threshold, 255)
        self.assertEqual(mask.dtype, np.uint8)
        np.testing.assert_array_equal(mask, self._step_columns())

    def test_otsu_threshold_matches_opencv_on_edge_map(self):
        edges = seg.sobel_x_edge_map(self.random_image)
        expected, _ = cv2.threshold(edges, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        threshold, mask = seg.otsu_threshold(edges)
        self.assertEqual(threshold, int(expected))
        self.assertEqual(mask.shape, edges.shape)
        self.assertTrue(set(np.unique(mask)).issubset({0, 255}))

    def test_otsu_on_flat_edge_map_gives_empty_mask(self):
        edges = seg.sobel_x_edge_map(np.full((8, 12), 90, dtype=np.uint8))
        threshold, mask = seg.otsu_threshold(edges)
        self.assertEqual(threshold, 0)
        np.testing.assert_array_equal(mask, np.zeros_like(edges))

    def test_global_threshold_accepts_edge_map(self):
        edges = seg.sobel_x_edge_map(self.vertical_step)
        np.testing.assert_array_equal(
            seg.global_threshold(edges, 127), self._step_columns())


if __name__ == "__main__":
    unittest.main()
