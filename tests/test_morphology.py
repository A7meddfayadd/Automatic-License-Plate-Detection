"""Checks for src/morphology.py.

Each NumPy operation is (1) compared with a hand-worked example and (2)
compared with OpenCV using ``np.array_equal``.

Run with ``python -m unittest discover -s tests -v``.
"""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from src import morphology as morph

SQUARE_3 = morph.rect_kernel(3, 3)


def random_mask(seed: int = 42, shape: tuple[int, int] = (40, 55)) -> np.ndarray:
    """Reproducible random 0/255 mask."""
    rng = np.random.default_rng(seed)
    return (rng.random(shape) > 0.6).astype(np.uint8) * 255


class ErosionDilationHandWorked(unittest.TestCase):
    def test_erosion_keeps_only_centre_of_3x3_block(self):
        # A 3 x 3 block of ones; a 3 x 3 element fits completely only when it
        # is centred on (2, 2), so that is the only pixel left.
        image = np.zeros((5, 5), dtype=np.uint8)
        image[1:4, 1:4] = 1
        expected = np.zeros((5, 5), dtype=np.uint8)
        expected[2, 2] = 1
        self.assertTrue(np.array_equal(morph.erode(image, SQUARE_3), expected))

    def test_dilation_grows_one_pixel_to_3x3_block(self):
        image = np.zeros((5, 5), dtype=np.uint8)
        image[2, 2] = 1
        expected = np.zeros((5, 5), dtype=np.uint8)
        expected[1:4, 1:4] = 1
        self.assertTrue(np.array_equal(morph.dilate(image, SQUARE_3), expected))

    def test_closing_fills_gap_between_characters(self):
        # Two "characters" with a one-pixel gap, horizontal element 1 x 3:
        #   input    0 0 1 1 0 1 1 0 0
        #   dilate   0 1 1 1 1 1 1 1 0
        #   erode    0 0 1 1 1 1 1 0 0   <- gap filled, outer edges unchanged
        image = np.array([[0, 0, 1, 1, 0, 1, 1, 0, 0]], dtype=np.uint8)
        kernel = morph.rect_kernel(3, 1)
        self.assertTrue(
            np.array_equal(morph.dilate(image, kernel), [[0, 1, 1, 1, 1, 1, 1, 1, 0]])
        )
        self.assertTrue(
            np.array_equal(morph.closing(image, kernel), [[0, 0, 1, 1, 1, 1, 1, 0, 0]])
        )

    def test_opening_removes_isolated_noise_pixel(self):
        image = np.zeros((7, 7), dtype=np.uint8)
        image[0:3, 0:3] = 255  # 3 x 3 blob: survives
        image[5, 5] = 255  # single noise pixel: removed
        result = morph.opening(image, SQUARE_3)
        self.assertEqual(result[5, 5], 0)
        self.assertTrue(np.array_equal(result[0:3, 0:3], image[0:3, 0:3]))

    def test_border_does_not_erode(self):
        # OpenCV treats the outside as foreground for erosion: a full image stays full.
        image = np.full((4, 6), 255, dtype=np.uint8)
        self.assertTrue(np.array_equal(morph.erode(image, SQUARE_3), image))


class MatchesOpenCV(unittest.TestCase):
    KERNELS = ((3, 3), (5, 5), (9, 3), (3, 9), (15, 3), (4, 6))  # (width, height)

    def test_erode_and_dilate_identical(self):
        image = random_mask()
        for width, height in self.KERNELS:
            kernel = morph.rect_kernel(width, height)
            self.assertTrue(np.array_equal(morph.erode(image, kernel),
                                           cv2.erode(image, kernel)), (width, height))
            self.assertTrue(np.array_equal(morph.dilate(image, kernel),
                                           cv2.dilate(image, kernel)), (width, height))

    def test_opening_and_closing_identical(self):
        image = random_mask(seed=7)
        for width, height in self.KERNELS:
            kernel = morph.rect_kernel(width, height)
            self.assertTrue(np.array_equal(
                morph.opening(image, kernel),
                cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)))
            self.assertTrue(np.array_equal(
                morph.closing(image, kernel),
                cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)))

    def test_grayscale_and_cross_kernel(self):
        image = np.random.default_rng(3).integers(0, 256, (30, 45), dtype=np.uint8)
        cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (5, 5))
        self.assertTrue(np.array_equal(morph.erode(image, cross), cv2.erode(image, cross)))
        self.assertTrue(np.array_equal(morph.dilate(image, cross), cv2.dilate(image, cross)))

    def test_output_keeps_size_and_type(self):
        image = random_mask(shape=(40, 55))
        out = morph.closing(image, morph.rect_kernel(15, 3))
        self.assertEqual(out.shape, (40, 55))
        self.assertEqual(out.dtype, np.uint8)


class PlateSelection(unittest.TestCase):
    @staticmethod
    def scene() -> np.ndarray:
        mask = np.zeros((120, 200), dtype=np.uint8)
        mask[20:40, 30:90] = 255  # 60 x 20 plate-like box, aspect 3.0
        mask[60:100, 120:160] = 255  # 40 x 40 square, aspect 1.0 -> rejected
        mask[5:8, 5:8] = 255  # tiny blob -> rejected by area
        return mask

    def test_candidate_boxes_keep_only_plate_shape(self):
        self.assertEqual(morph.candidate_boxes(self.scene()), [(30, 20, 90, 40)])

    def test_select_plate_joins_characters(self):
        # Five 6 x 20 "characters" with 4-pixel gaps: closing with a 15 x 3
        # element joins them into one 46 x 20 box (aspect 2.3).
        mask = np.zeros((80, 150), dtype=np.uint8)
        for left in range(40, 90, 10):
            mask[30:50, left:left + 6] = 255
        self.assertEqual(morph.candidate_boxes(mask), [])  # each character alone fails
        self.assertEqual(morph.select_plate(mask), (40, 30, 86, 50))

    def test_select_plate_none_when_nothing_fits(self):
        self.assertIsNone(morph.select_plate(np.zeros((50, 50), dtype=np.uint8)))

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            morph.erode(np.zeros((4, 4, 3), dtype=np.uint8), SQUARE_3)
        with self.assertRaises(ValueError):
            morph.rect_kernel(0, 3)


if __name__ == "__main__":
    unittest.main()
