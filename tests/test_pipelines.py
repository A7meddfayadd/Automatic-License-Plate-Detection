"""Smoke and interface checks for the complete localization pipelines."""

from __future__ import annotations

import unittest

import numpy as np

from src import evaluate, pipeline


class PipelineInterfaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.gray = np.zeros((96, 192), dtype=np.uint8)
        self.gray[30:60, 58:138] = 220
        self.gray[36:54, 65:131] = 35
        for x in (72, 86, 100, 114):
            self.gray[40:50, x:x + 6] = 230

    def test_all_pipelines_return_boxes_and_intermediates(self):
        for name in ("pipeline_a", "pipeline_b", "pipeline_c"):
            with self.subTest(pipeline=name):
                result = getattr(pipeline, name)(self.gray)
                boxes = evaluate.boxes_from_result(result)
                self.assertEqual(boxes.ndim, 2)
                self.assertEqual(boxes.shape[1], 4)
                self.assertGreaterEqual(boxes.shape[0], 1)
                self.assertIn("threshold_mask", result.stages)
                self.assertIn("closed", result.stages)
                self.assertIn("cleaned", result.stages)
                self.assertEqual(result.stages["cleaned"].dtype, np.uint8)

    def test_pipeline_boxes_are_in_bounds(self):
        result = pipeline.pipeline_a(self.gray)
        boxes = evaluate.boxes_from_result(result)
        self.assertTrue(np.all(boxes[:, 0] >= 0))
        self.assertTrue(np.all(boxes[:, 1] >= 0))
        self.assertTrue(np.all(boxes[:, 2] <= self.gray.shape[1]))
        self.assertTrue(np.all(boxes[:, 3] <= self.gray.shape[0]))

    def test_blank_image_returns_empty_box_array(self):
        blank = np.zeros((32, 40), dtype=np.uint8)
        for runner in (pipeline.pipeline_a, pipeline.pipeline_b,
                       pipeline.pipeline_c):
            result = runner(blank)
            self.assertEqual(evaluate.boxes_from_result(result).shape, (0, 4))

    def test_evaluator_discovers_all_three_pipelines(self):
        targets = evaluate.extra_targets()
        self.assertEqual([name for name, _, _ in targets], [
            "pipeline_a", "pipeline_b", "pipeline_c"
        ])
        self.assertTrue(all(settings for _, _, settings in targets))

    def test_invalid_input_is_rejected(self):
        with self.assertRaises(ValueError):
            pipeline.pipeline_a(np.zeros((10, 10), dtype=np.float32))
        with self.assertRaises(ValueError):
            pipeline.pipeline_b(np.zeros((10, 10, 3), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
