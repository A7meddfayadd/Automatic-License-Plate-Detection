"""Checks for the morphology study, failure analysis and demo (no dataset needed).

Run with ``python -m unittest discover -s tests -v``.
"""

from __future__ import annotations

import unittest

import numpy as np

from app import app as demo
from src import failure_analysis as fa
from src import metrics
from src import morphology_study as study
from src.run_pipeline import STAGE_TITLES


def synthetic_car(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Flat gray scene with a 30 x 100 'plate' of dark vertical strokes on white."""
    rng = np.random.default_rng(seed)
    gray = np.full((160, 260), 120.0) + rng.normal(0, 2, (160, 260))
    gray[60:90, 80:180] = 235  # white plate
    for left in range(86, 172, 12):  # characters: 4 px dark strokes
        gray[66:84, left:left + 4] = 25
    boxes = np.array([[80, 60, 180, 90]], dtype=np.float32)
    return np.clip(gray, 0, 255).astype(np.uint8), boxes


class StandInPipelineTests(unittest.TestCase):
    def test_edge_mask_is_binary_uint8_same_size(self):
        gray, _ = synthetic_car()
        mask = study.stand_in_edge_mask(gray)
        self.assertEqual(mask.shape, gray.shape)
        self.assertEqual(mask.dtype, np.uint8)
        self.assertTrue(set(np.unique(mask)) <= {0, 255})

    def test_flat_image_gives_empty_mask_and_no_box(self):
        flat = np.full((50, 80), 90, dtype=np.uint8)
        self.assertFalse(study.stand_in_edge_mask(flat).any())
        self.assertIsNone(study.localize(flat)["box"])

    def test_localize_finds_synthetic_plate(self):
        gray, boxes = synthetic_car()
        stages = study.localize(gray, study.DEFAULT_CONFIG)
        self.assertGreater(metrics.best_box_iou(stages["box"], boxes)[0], 0.5)

    def test_config_label(self):
        label = study.config_label({"close_w": 15, "close_h": 3, "open_k": 0,
                                    "max_area": 0})
        self.assertEqual(label, "close 15x3, no open, no max area")

    def test_every_factor_has_a_label_and_default(self):
        for factor, values in study.FACTORS:
            self.assertIn(factor, study.FACTOR_LABELS)
            self.assertIn(study.DEFAULT_CONFIG[factor], values)


class FailureCauseTests(unittest.TestCase):
    PLATE = np.array([[100, 50, 200, 80]], dtype=np.float32)  # 100 x 30, area 3000

    @staticmethod
    def stages(cleaned_box=None, candidates=()):
        cleaned = np.zeros((200, 300), dtype=np.uint8)
        if cleaned_box is not None:
            x1, y1, x2, y2 = cleaned_box
            cleaned[y1:y2, x1:x2] = 255
        return {"cleaned": cleaned, "candidates": list(candidates)}

    def test_plate_larger_than_max_area(self):
        self.assertEqual(fa.classify_failure(self.PLATE, self.stages(), 2000),
                         "plate larger than max area")

    def test_found_but_not_selected(self):
        stages = self.stages(candidates=[(0, 0, 60, 20), (100, 50, 200, 80)])
        self.assertEqual(fa.classify_failure(self.PLATE, stages, 0),
                         "found but not selected")

    def test_no_plate_edges(self):
        self.assertEqual(fa.classify_failure(self.PLATE, self.stages((0, 0, 20, 20)), 0),
                         "no plate edges")

    def test_merged_fragmented_rejected(self):
        merged = self.stages((60, 30, 260, 120))  # 200 x 90 = 6x plate area
        fragment = self.stages((110, 55, 140, 75))  # 30 x 20 = 0.2x
        similar = self.stages((100, 40, 180, 90))  # 80 x 50 = 1.33x, aspect 1.6
        self.assertEqual(fa.classify_failure(self.PLATE, merged, 0),
                         "merged with background")
        self.assertEqual(fa.classify_failure(self.PLATE, fragment, 0), "fragmented")
        self.assertEqual(fa.classify_failure(self.PLATE, similar, 0),
                         "rejected by filters")

    def test_every_cause_has_a_fix(self):
        self.assertEqual(set(fa.CAUSES), set(fa.FIXES))


class DemoTests(unittest.TestCase):
    """The demo shows the result first, then one image per pipeline stage."""

    def test_process_returns_result_and_every_stage(self):
        gray, _ = synthetic_car()
        rgb = np.stack([gray] * 3, axis=-1)
        gallery, message = demo.process(rgb)
        self.assertEqual(len(gallery), 1 + len(STAGE_TITLES))
        self.assertEqual(gallery[0][0].shape, rgb.shape)
        for (_, caption), (_, title) in zip(gallery[1:], STAGE_TITLES):
            self.assertTrue(caption.endswith(title), caption)
        self.assertTrue(message.startswith("plate at"), message)

    def test_process_accepts_rgba_and_gray(self):
        gray, _ = synthetic_car()
        rgba = np.dstack([gray, gray, gray, np.full_like(gray, 255)])
        for image in (rgba, gray):
            self.assertEqual(len(demo.process(image)[0]), 1 + len(STAGE_TITLES))


if __name__ == "__main__":
    unittest.main()
