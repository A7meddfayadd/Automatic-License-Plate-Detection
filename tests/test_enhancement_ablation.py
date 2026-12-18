"""Checks for src/enhancement_ablation.py (no dataset needed).

Run with ``python -m unittest discover -s tests -v``.
"""

from __future__ import annotations

import unittest

import numpy as np

from src import enhancement
from src import enhancement_ablation as abl
from src import pipeline


def synthetic_plate() -> tuple[np.ndarray, np.ndarray]:
    """Dark 100 x 200 scene with one bright 30 x 80 'plate' and its box."""
    image = np.full((100, 200), 40, dtype=np.uint8)
    image[35:65, 60:140] = 220
    boxes = np.array([[60, 35, 140, 65]], dtype=np.float32)
    return image, boxes


class VariantTests(unittest.TestCase):
    """Every enhancement variant keeps size and type; 'none' changes nothing."""

    def test_every_variant_keeps_shape_and_dtype(self):
        image = np.random.default_rng(42).integers(0, 256, (40, 55), dtype=np.uint8)
        for name, enhance in abl.VARIANTS.items():
            out = enhance(image)
            self.assertEqual(out.shape, image.shape, name)
            self.assertEqual(out.dtype, np.uint8, name)

    def test_none_is_identity(self):
        image, _ = synthetic_plate()
        self.assertTrue(np.array_equal(abl.VARIANTS["none"](image), image))

    def test_every_variant_has_log_slug(self):
        self.assertEqual(set(abl.VARIANTS), set(abl.VARIANT_SLUGS))
        self.assertEqual({c[0] for c in abl.CONDITIONS}, set(abl.CONDITION_SLUGS))


class SharpeningVariantTests(unittest.TestCase):
    """Sharpening variants strengthen an edge; flat areas stay untouched."""

    @staticmethod
    def step(low: int = 100, high: int = 150) -> np.ndarray:
        """7 x 8 image with one vertical step between columns 3 and 4."""
        image = np.full((7, 8), low, dtype=np.uint8)
        image[:, 4:] = high
        return image

    def test_laplacian_step_hand_worked(self):
        # Beside the step lap = +50 (dark side) and -50 (bright side), so
        # g = f - lap gives 100 - 50 = 50 and 150 + 50 = 200; elsewhere lap = 0.
        out = abl.VARIANTS["laplacian sharpen"](self.step())
        self.assertEqual(out[3].tolist(), [100, 100, 100, 50, 200, 150, 150, 150])

    def test_gradient_step_hand_worked(self):
        # Sobel gx = (1 + 2 + 1) * 50 = 200 beside the step, gy = 0, so
        # g = f + 0.25 * 200 = f + 50 in those two columns only.
        out = abl.VARIANTS["gradient sharpen"](self.step())
        self.assertEqual(out[3].tolist(), [100, 100, 100, 150, 200, 150, 150, 150])

    def test_combined_variant_smooths_first(self):
        image = np.random.default_rng(42).integers(0, 256, (30, 40), dtype=np.uint8)
        expected = enhancement.laplacian_sharpen(enhancement.gaussian_filter(image, 3))
        out = abl.VARIANTS["gaussian 3x3 + laplacian"](image)
        self.assertTrue(np.array_equal(out, expected))

    def test_sharpen_variants_are_registered(self):
        self.assertTrue(set(abl.SHARPEN_VARIANTS) <= set(abl.VARIANTS))


class ScoreTests(unittest.TestCase):
    """Scoring a pipeline on a synthetic plate whose IoU is known."""

    def test_trivial_baseline_finds_synthetic_plate(self):
        # Bright plate (220) on dark background (40): threshold 127 keeps exactly
        # the plate, so the predicted box equals the reference box -> IoU 1.
        image, boxes = synthetic_plate()
        iou = abl.score_image(image, boxes, pipeline.trivial_threshold,
                              {"threshold": 127, "min_area": 100})
        self.assertAlmostEqual(iou, 1.0)

    def test_gaussian_variant_keeps_plate(self):
        # A 3 x 3 blur only softens the one-pixel border, so the IoU stays high.
        image, boxes = synthetic_plate()
        smoothed = abl.VARIANTS["gaussian 3x3"](image)
        iou = abl.score_image(smoothed, boxes, pipeline.trivial_threshold,
                              {"threshold": 127, "min_area": 100})
        self.assertGreater(iou, 0.9)

    def test_predicted_box_reads_bbox_or_boxes(self):
        class WithBoxes:
            """Result object that has ``boxes`` instead of ``bbox``."""

            boxes = np.array([[1, 2, 3, 4]])

        self.assertEqual(abl.predicted_box(WithBoxes()), (1, 2, 3, 4))
        self.assertIsNone(abl.predicted_box(object()))

    def test_predicted_box_reads_plain_box_like_evaluate(self):
        # A pipeline may return the box itself (as morphology.select_plate does);
        # it must be scored, not silently counted as "no prediction".
        self.assertEqual(abl.predicted_box((5, 6, 25, 16)), (5, 6, 25, 16))
        self.assertEqual(abl.predicted_box(np.array([[5, 6, 25, 16]])), (5, 6, 25, 16))
        self.assertIsNone(abl.predicted_box(None))
        self.assertIsNone(abl.predicted_box(np.zeros((0, 4))))

    def test_predicted_box_agrees_with_evaluate(self):
        from src import evaluate

        class WithBbox:
            """Baseline-style result."""

            bbox = (1, 2, 3, 4)

        for result in (WithBbox(), (7, 8, 9, 10), np.array([[1, 1, 4, 4], [0, 0, 2, 2]])):
            first = tuple(evaluate.boxes_from_result(result)[0])
            self.assertEqual(abl.predicted_box(result), first)

    def test_targets_include_both_baselines(self):
        names = [name for name, _, _ in abl.load_targets()]
        self.assertEqual(names[:2], ["trivial", "simple"])


if __name__ == "__main__":
    unittest.main()
