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


def _kernel_3x3_sigma1() -> tuple[float, float, float]:
    """Hand-derived 3x3, sigma=1 Gaussian weights as (centre, edge, corner).

    Unnormalised weights are exp(-d^2 / 2): centre 1, edge e^-0.5, corner e^-1.
    The kernel sums 1 + 4 e^-0.5 + 4 e^-1, which normalises them.
    """
    edge, corner = np.exp(-0.5), np.exp(-1.0)
    total = 1.0 + 4.0 * edge + 4.0 * corner
    return 1.0 / total, edge / total, corner / total


class GaussianKernel(unittest.TestCase):
    SIZES_SIGMAS = [(3, 0.8), (3, 1.0), (5, 1.0), (5, 2.0), (7, 1.5), (9, 3.0)]

    def test_shape_and_dtype(self):
        for size in (1, 3, 5, 7):
            kernel = seg.gaussian_kernel(size, 1.0)
            self.assertEqual(kernel.shape, (size, size))
            self.assertEqual(kernel.dtype, np.float64)

    def test_default_arguments_are_5x5_sigma_1(self):
        np.testing.assert_array_equal(
            seg.gaussian_kernel(), seg.gaussian_kernel(5, 1.0))

    def test_sums_to_one(self):
        for size, sigma in self.SIZES_SIGMAS:
            self.assertAlmostEqual(
                float(seg.gaussian_kernel(size, sigma).sum()), 1.0, places=12)

    def test_size_one_is_identity(self):
        np.testing.assert_array_equal(seg.gaussian_kernel(1, 2.5), [[1.0]])

    def test_symmetric(self):
        kernel = seg.gaussian_kernel(7, 1.5)
        np.testing.assert_allclose(kernel, kernel.T, atol=1e-15)
        np.testing.assert_allclose(kernel, kernel[::-1, ::-1], atol=1e-15)

    def test_peak_at_centre_and_decreases_with_distance(self):
        kernel = seg.gaussian_kernel(7, 1.5)
        centre = 3
        self.assertEqual(np.unravel_index(kernel.argmax(), kernel.shape),
                         (centre, centre))
        # Along the middle row and column, weights fall away from the centre.
        for profile in (kernel[centre, centre:], kernel[centre:, centre]):
            self.assertTrue(np.all(np.diff(profile) < 0))

    def test_hand_worked_3x3_sigma_1(self):
        centre, edge, corner = _kernel_3x3_sigma1()
        expected = np.array([[corner, edge, corner],
                             [edge, centre, edge],
                             [corner, edge, corner]])
        np.testing.assert_allclose(
            seg.gaussian_kernel(3, 1.0), expected, rtol=0, atol=1e-15)
        # Literal values to six places, so the derivation above is checked too.
        np.testing.assert_allclose(
            seg.gaussian_kernel(3, 1.0),
            [[0.075114, 0.123841, 0.075114],
             [0.123841, 0.204180, 0.123841],
             [0.075114, 0.123841, 0.075114]], atol=5e-7)

    def test_separable(self):
        kernel = seg.gaussian_kernel(7, 1.5)
        profile = kernel[3, :] / np.sqrt(kernel[3, 3])
        np.testing.assert_allclose(kernel, np.outer(profile, profile), atol=1e-15)

    def test_sigma_controls_width(self):
        narrow = seg.gaussian_kernel(7, 0.5)
        wide = seg.gaussian_kernel(7, 3.0)
        self.assertGreater(narrow[3, 3], wide[3, 3])
        self.assertGreater(narrow[3, 3], 0.6)          # nearly a delta
        self.assertLess(wide[3, 3], 0.05)              # nearly flat
        self.assertLess(narrow[0, 0], wide[0, 0])

    def test_matches_opencv(self):
        for size, sigma in self.SIZES_SIGMAS:
            column = cv2.getGaussianKernel(size, sigma, cv2.CV_64F)
            np.testing.assert_allclose(
                seg.gaussian_kernel(size, sigma), column @ column.T,
                rtol=0, atol=1e-12, err_msg=f"size={size} sigma={sigma}")

    def test_invalid_arguments(self):
        for size in (0, -1, 2, 4):
            with self.assertRaises(ValueError, msg=f"size={size}"):
                seg.gaussian_kernel(size, 1.0)
        for sigma in (0.0, -1.0):
            with self.assertRaises(ValueError, msg=f"sigma={sigma}"):
                seg.gaussian_kernel(3, sigma)

    def test_rejects_float_size(self):
        for size in (3.0, 5.0, np.float64(3)):
            with self.assertRaises(ValueError, msg=f"size={size!r}"):
                seg.gaussian_kernel(size, 1.0)

    def test_rejects_bool_size(self):
        for size in (True, False):
            with self.assertRaises(ValueError, msg=f"size={size!r}"):
                seg.gaussian_kernel(size, 1.0)

    def test_accepts_numpy_integer_size(self):
        for size in (np.int64(3), np.int32(5)):
            np.testing.assert_array_equal(
                seg.gaussian_kernel(size, 1.0), seg.gaussian_kernel(int(size), 1.0))

    def test_rejects_non_finite_sigma(self):
        # A non-numeric sigma (str, None) raises TypeError from np.isfinite,
        # which is the right exception for a wrong type and is left as is.
        for sigma in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError, msg=f"sigma={sigma}"):
                seg.gaussian_kernel(3, sigma)

    def test_rejects_bool_sigma(self):
        with self.assertRaises(ValueError):
            seg.gaussian_kernel(3, True)

    def test_accepts_numeric_sigma_types(self):
        expected = seg.gaussian_kernel(3, 1.0)
        for sigma in (1, np.float32(1.0), np.float64(1.0)):
            np.testing.assert_array_equal(seg.gaussian_kernel(3, sigma), expected)


class GaussianSmooth(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(281)
        self.noisy = rng.integers(0, 256, size=(23, 31), dtype=np.uint8)

    def test_shape_and_dtype(self):
        for shape in ((9, 9), (23, 31), (31, 23)):
            image = np.zeros(shape, dtype=np.uint8)
            out = seg.gaussian_smooth(image, 5, 1.0)
            self.assertEqual(out.shape, shape)
            self.assertEqual(out.dtype, np.float64)

    def test_output_is_not_rounded(self):
        # Unrounded float output is what lets LoG differentiate without
        # quantisation error, so a fractional result must be preserved.
        image = np.zeros((9, 9), dtype=np.uint8)
        image[4, 4] = 255
        out = seg.gaussian_smooth(image, 3, 1.0)
        self.assertNotEqual(out[4, 4], np.round(out[4, 4]))

    def test_flat_image_unchanged_including_borders(self):
        for level in (0, 77, 255):
            image = np.full((8, 10), level, dtype=np.uint8)
            np.testing.assert_allclose(
                seg.gaussian_smooth(image, 5, 1.0), np.full((8, 10), float(level)),
                rtol=0, atol=1e-12)

    def test_input_not_modified(self):
        image = self.noisy.copy()
        seg.gaussian_smooth(image, 5, 1.0)
        np.testing.assert_array_equal(image, self.noisy)
        self.assertEqual(image.dtype, np.uint8)

    def test_impulse_response_is_scaled_kernel(self):
        image = np.zeros((11, 11), dtype=np.uint8)
        image[5, 5] = 255
        out = seg.gaussian_smooth(image, 5, 1.0)
        expected = np.zeros((11, 11))
        expected[3:8, 3:8] = 255.0 * seg.gaussian_kernel(5, 1.0)
        np.testing.assert_allclose(out, expected, rtol=0, atol=1e-12)

    def test_hand_worked_3x3_centre_and_reflect101_corner(self):
        centre, edge, corner = _kernel_3x3_sigma1()
        image = np.zeros((3, 3), dtype=np.uint8)
        image[1, 1] = 255
        out = seg.gaussian_smooth(image, 3, 1.0)
        # Centre pixel: only the kernel centre meets the impulse.
        self.assertAlmostEqual(out[1, 1], 255.0 * centre, places=10)
        # Edge pixel (0, 1), reflect-101: rows -1 and 1 both read row 1, so the
        # impulse is seen by the kernel's top and bottom edge weights.
        self.assertAlmostEqual(out[0, 1], 255.0 * 2.0 * edge, places=10)
        # Corner pixel (0, 0), reflect-101: rows -1 and 1 and columns -1 and 1
        # all map onto index 1, so the impulse is seen by four kernel corners.
        self.assertAlmostEqual(out[0, 0], 255.0 * 4.0 * corner, places=10)

    def test_border_reflect101_on_horizontal_ramp(self):
        centre, edge, corner = _kernel_3x3_sigma1()
        ramp = np.tile(np.arange(0, 50, 10, dtype=np.uint8), (5, 1))  # 0,10,..,40
        out = seg.gaussian_smooth(ramp, 3, 1.0)
        # Left border, reflect-101: column -1 reads column 1 (value 10).
        # Each kernel column sums to (2*corner + edge) on the sides and
        # (2*edge + centre) in the middle, so out = 10*side + 0*mid + 10*side.
        side = 2.0 * corner + edge
        np.testing.assert_allclose(out[:, 0], 20.0 * side, atol=1e-10)
        # Right border: column 5 reads column 3 (30) and column 4 is 40.
        np.testing.assert_allclose(
            out[:, -1], 30.0 * side + 40.0 * (2 * edge + centre) + 30.0 * side,
            atol=1e-10)

    def test_linear_ramp_preserved_in_interior(self):
        ramp = np.tile(np.arange(0, 100, 10, dtype=np.uint8), (7, 1))
        out = seg.gaussian_smooth(ramp, 5, 1.0)
        # A symmetric kernel reproduces a linear ramp away from the border.
        np.testing.assert_allclose(out[:, 2:-2], ramp[:, 2:-2], atol=1e-10)

    def test_smoothing_reduces_variance(self):
        out = seg.gaussian_smooth(self.noisy, 5, 1.0)
        self.assertLess(out.var(), 0.5 * self.noisy.astype(np.float64).var())

    def test_output_stays_within_input_range(self):
        out = seg.gaussian_smooth(self.noisy, 5, 1.0)
        self.assertGreaterEqual(out.min(), float(self.noisy.min()) - 1e-9)
        self.assertLessEqual(out.max(), float(self.noisy.max()) + 1e-9)

    def test_step_edge_becomes_monotone_ramp(self):
        image = np.zeros((7, 21), dtype=np.uint8)
        image[:, 10:] = 200
        out = seg.gaussian_smooth(image, 7, 2.0)
        row = out[3]
        self.assertTrue(np.all(np.diff(row) >= -1e-12))
        self.assertGreater(row[9], 0.0)          # blur leaks across the edge
        self.assertLess(row[10], 200.0)
        self.assertAlmostEqual(row[0], 0.0, places=6)
        self.assertAlmostEqual(row[-1], 200.0, places=6)

    def test_matches_opencv_on_float64(self):
        # float64 input avoids OpenCV's 8-bit rounding, so agreement is ~1e-13.
        as_float = self.noisy.astype(np.float64)
        for size, sigma in ((3, 0.8), (3, 1.0), (5, 1.0), (7, 2.0), (9, 3.0)):
            expected = cv2.GaussianBlur(as_float, (size, size), sigma,
                                        borderType=cv2.BORDER_REFLECT_101)
            np.testing.assert_allclose(
                seg.gaussian_smooth(self.noisy, size, sigma), expected,
                rtol=0, atol=1e-9, err_msg=f"size={size} sigma={sigma}")

    def test_close_to_opencv_uint8_but_not_equal(self):
        # OpenCV rounds uint8 results to integers (fixed-point arithmetic);
        # this module keeps float64, so the two differ by rounding only:
        # about 1.2 gray levels at most on random noise.  Do not tighten this
        # bound to compare against the uint8 OpenCV path.
        for size, sigma in ((3, 1.0), (5, 1.0), (7, 2.0)):
            expected = cv2.GaussianBlur(self.noisy, (size, size), sigma,
                                        borderType=cv2.BORDER_REFLECT_101)
            out = seg.gaussian_smooth(self.noisy, size, sigma)
            self.assertLess(np.abs(out - expected.astype(np.float64)).max(), 1.5)
        self.assertFalse(np.array_equal(
            out, cv2.GaussianBlur(self.noisy, (7, 7), 2.0,
                                  borderType=cv2.BORDER_REFLECT_101)))

    def test_tiny_images(self):
        one = np.array([[200]], dtype=np.uint8)
        np.testing.assert_allclose(seg.gaussian_smooth(one, 5, 1.0), [[200.0]],
                                   atol=1e-12)
        for shape in ((2, 2), (1, 9), (9, 1), (3, 3)):
            image = np.full(shape, 90, dtype=np.uint8)
            out = seg.gaussian_smooth(image, 5, 1.0)
            self.assertEqual(out.shape, shape)
            np.testing.assert_allclose(out, np.full(shape, 90.0), atol=1e-12)
        varied = np.array([[0, 255], [255, 0]], dtype=np.uint8)
        out = seg.gaussian_smooth(varied, 5, 1.0)
        self.assertEqual(out.shape, (2, 2))
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertGreaterEqual(out.min(), -1e-9)
        self.assertLessEqual(out.max(), 255.0 + 1e-9)

    def test_tiny_3x3_matches_opencv_float64(self):
        image = np.array([[10, 50, 90], [30, 200, 20], [255, 0, 60]], dtype=np.uint8)
        expected = cv2.GaussianBlur(image.astype(np.float64), (3, 3), 1.0,
                                    borderType=cv2.BORDER_REFLECT_101)
        np.testing.assert_allclose(seg.gaussian_smooth(image, 3, 1.0), expected,
                                   rtol=0, atol=1e-9)

    def test_invalid_images_raise(self):
        good = np.zeros((5, 5), dtype=np.uint8)
        for bad in (good.astype(np.float64), good.astype(np.int64),
                    np.zeros((5, 5, 3), dtype=np.uint8),
                    np.zeros(5, dtype=np.uint8),
                    np.zeros((0, 5), dtype=np.uint8)):
            with self.assertRaises(ValueError, msg=f"{bad.dtype} {bad.shape}"):
                seg.gaussian_smooth(bad, 3, 1.0)

    def test_invalid_size_and_sigma_raise(self):
        image = np.zeros((5, 5), dtype=np.uint8)
        for size in (0, -1, 2, 4):
            with self.assertRaises(ValueError, msg=f"size={size}"):
                seg.gaussian_smooth(image, size, 1.0)
        for sigma in (0.0, -1.0):
            with self.assertRaises(ValueError, msg=f"sigma={sigma}"):
                seg.gaussian_smooth(image, 3, sigma)

    def test_rejects_float_size_and_nan_sigma(self):
        image = np.zeros((5, 5), dtype=np.uint8)
        with self.assertRaises(ValueError):
            seg.gaussian_smooth(image, 3.0, 1.0)
        with self.assertRaises(ValueError):
            seg.gaussian_smooth(image, 3, float("nan"))


if __name__ == "__main__":
    unittest.main()
