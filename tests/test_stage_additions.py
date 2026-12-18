"""Hand-worked and library checks for the Week 12 additions.

Structuring-element shapes, hole filling, small-object removal, point and line
masks, and edge linking.
"""

from __future__ import annotations

import unittest

import cv2
import numpy as np
from scipy import ndimage

from src import morphology, segmentation


class MorphologyAdditionTests(unittest.TestCase):
    """Element shapes, hole filling and small-object removal."""

    def test_ellipse_drops_only_the_corners_of_5x3(self):
        self.assertEqual(morphology.ellipse_kernel(5, 3).tolist(),
                         [[0, 1, 1, 1, 0], [1, 1, 1, 1, 1], [0, 1, 1, 1, 0]])

    def test_cross_matches_opencv(self):
        for width, height in ((3, 3), (15, 3), (5, 7)):
            expected = cv2.getStructuringElement(cv2.MORPH_CROSS, (width, height))
            self.assertTrue(np.array_equal(morphology.cross_kernel(width, height), expected))

    def test_fill_holes_hand_worked(self):
        ring = np.array([[0, 0, 0, 0, 0], [0, 1, 1, 1, 0], [0, 1, 0, 1, 0],
                         [0, 1, 1, 1, 0], [0, 0, 0, 0, 0]], dtype=np.uint8)
        expected = np.zeros((5, 5), dtype=np.uint8)
        expected[1:4, 1:4] = 255
        self.assertTrue(np.array_equal(morphology.fill_holes(ring), expected))

    def test_fill_holes_leaves_open_region(self):
        cup = np.array([[1, 0, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
        self.assertEqual(morphology.fill_holes(cup)[0, 1], 0)

    def test_fill_holes_matches_scipy(self):
        rng = np.random.default_rng(42)
        for density in (0.4, 0.55, 0.7):
            mask = (rng.random((60, 80)) < density).astype(np.uint8)
            expected = ndimage.binary_fill_holes(mask)
            self.assertTrue(np.array_equal(morphology.fill_holes(mask) > 0, expected))

    def test_remove_small_objects(self):
        mask = np.zeros((8, 8), dtype=np.uint8)
        mask[1, 1] = 255
        mask[3:6, 3:6] = 255
        out = morphology.remove_small_objects(mask, 5)
        self.assertEqual(out[1, 1], 0)
        self.assertEqual(int((out > 0).sum()), 9)


class SegmentationAdditionTests(unittest.TestCase):
    """Point mask, line masks and edge linking."""

    def test_line_mask_hand_worked(self):
        image = np.zeros((5, 5), dtype=np.uint8)
        image[:, 2] = 10
        response = segmentation.line_response(image, "vertical")
        self.assertEqual(response[2].tolist(), [0, -30, 60, -30, 0])
        self.assertEqual(segmentation.line_response(image, "horizontal")[2, 2], 0)

    def test_point_mask_hand_worked(self):
        image = np.zeros((5, 5), dtype=np.uint8)
        image[2, 2] = 10
        self.assertEqual(segmentation.point_response(image)[2, 2], 80)

    def test_masks_match_opencv(self):
        image = np.random.default_rng(42).integers(0, 256, (20, 25), dtype=np.uint8)
        for name, mask in segmentation.LINE_MASKS.items():
            expected = cv2.filter2D(image, cv2.CV_64F, mask)
            actual = segmentation.line_response(image, name)
            self.assertLess(np.abs(actual - expected).max(), 1e-9)

    def test_link_edges_hand_worked(self):
        row = np.array([[1, 0, 0, 1, 0, 0, 0, 1]], dtype=np.uint8)
        self.assertEqual((segmentation.link_edges(row, 2) > 0).astype(int).tolist(),
                         [[1, 1, 1, 1, 0, 0, 0, 1]])

    def test_link_edges_keeps_border_runs_empty(self):
        row = np.array([[0, 0, 1, 0, 1, 0]], dtype=np.uint8)
        self.assertEqual((segmentation.link_edges(row, 5) > 0).astype(int).tolist(),
                         [[0, 0, 1, 1, 1, 0]])

    def test_unknown_direction_is_rejected(self):
        with self.assertRaises(ValueError):
            segmentation.line_response(np.zeros((4, 4), dtype=np.uint8), "diagonal")


if __name__ == "__main__":
    unittest.main()
