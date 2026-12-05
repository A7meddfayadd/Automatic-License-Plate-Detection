"""Checks for the Week-11 robustness wiring in src/evaluate.py.

Every test uses tiny synthetic images and no dataset download.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src import data, evaluate, pipeline

TOY_CONFIG = {
    "degradation": {
        "seed": 42,
        "noise": {
            "gaussian": [5.0, 10.0, 20.0],
            "salt_pepper": [0.01, 0.03, 0.05],
        },
    }
}


class BoxesFromResultTests(unittest.TestCase):
    def test_baseline_result(self):
        result = pipeline.BaselineResult(
            mask=np.zeros((4, 4), dtype=np.uint8),
            bbox=(1, 2, 3, 4),
            n_components=1,
        )
        np.testing.assert_array_equal(
            evaluate.boxes_from_result(result), [[1, 2, 3, 4]]
        )

    def test_empty_results(self):
        self.assertEqual(evaluate.boxes_from_result(None).shape, (0, 4))
        result = pipeline.BaselineResult(
            mask=np.zeros((4, 4), dtype=np.uint8),
            bbox=None,
            n_components=0,
        )
        self.assertEqual(evaluate.boxes_from_result(result).shape, (0, 4))

    def test_boxes_attribute(self):
        class MultiBox:
            boxes = np.array([[0, 0, 5, 5], [10, 10, 20, 20]], dtype=np.float32)

        values = evaluate.boxes_from_result(MultiBox())
        np.testing.assert_array_equal(values, [[0, 0, 5, 5], [10, 10, 20, 20]])

    def test_sequence_and_single_box(self):
        np.testing.assert_array_equal(
            evaluate.boxes_from_result([[0, 0, 5, 5]]), [[0, 0, 5, 5]]
        )
        np.testing.assert_array_equal(
            evaluate.boxes_from_result((0, 0, 5, 5)), [[0, 0, 5, 5]]
        )


class ConditionGridTests(unittest.TestCase):
    def test_clean_first_then_three_levels_each(self):
        conditions = evaluate.condition_grid(TOY_CONFIG)
        self.assertEqual(len(conditions), 7)
        self.assertEqual(
            conditions[0], {"name": "clean", "noise": "none", "level": 0.0}
        )
        gaussian = [c for c in conditions if c["noise"] == "gaussian"]
        salt_pepper = [c for c in conditions if c["noise"] == "salt_pepper"]
        self.assertEqual([c["level"] for c in gaussian], [5.0, 10.0, 20.0])
        self.assertEqual([c["level"] for c in salt_pepper], [0.01, 0.03, 0.05])
        self.assertEqual(len({c["name"] for c in conditions}), 7)
        names = {c["name"] for c in conditions}
        self.assertIn("gaussian sigma=10", names)
        self.assertIn("salt-pepper 1%", names)

    def test_unknown_noise_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate.condition_grid({"degradation": {"noise": {"blur": [1.0]}}})

    def test_missing_block_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate.condition_grid({})


class RunIdTests(unittest.TestCase):
    def test_ids_are_unique_and_short(self):
        conditions = evaluate.condition_grid(TOY_CONFIG)
        ids = {
            evaluate.robustness_run_id("trivial", condition)
            for condition in conditions
            if condition["noise"] != "none"
        }
        self.assertEqual(len(ids), 6)
        self.assertIn("W11-ROB-TRIVIAL-GAUSS5-DEV", ids)
        self.assertIn("W11-ROB-TRIVIAL-SP5PCT-DEV", ids)


class ExtraPipelineTests(unittest.TestCase):
    def test_pipeline_a_is_picked_up_when_defined(self):
        had_attribute = hasattr(pipeline, "pipeline_a")
        original = getattr(pipeline, "pipeline_a", None)
        try:
            pipeline.pipeline_a = lambda gray: np.array([[0, 0, 1, 1]])
            names = [name for name, _, _ in evaluate.extra_targets()]
            self.assertIn("pipeline_a", names)
        finally:
            if had_attribute:
                pipeline.pipeline_a = original
            else:
                del pipeline.pipeline_a


class NoiseWiringTests(unittest.TestCase):
    def _run(self, runner):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "toy.png"
            image = np.tile(np.arange(32, dtype=np.uint8), (24, 1))
            cv2.imwrite(str(path), image)
            sample = data.Sample(
                name="toy.png",
                image_path=path,
                annotation_path=path,
                boxes=np.array([[0, 0, 10, 10]], dtype=np.float32),
                group="toy",
            )
            clean = data.load_image(path, color=False)
            row = evaluate.run_one(
                "toy",
                runner,
                sample,
                {},
                0.5,
                noise="gaussian",
                level=10.0,
                noise_seed=42,
            )
            return row, clean

    def test_degraded_input_matches_direct_call(self):
        seen = []

        def runner(gray):
            seen.append(gray.copy())
            return np.array([[0, 0, 31, 23]])

        row, clean = self._run(runner)
        expected = data.degrade_image(clean, "gaussian", 10.0, seed=42)
        np.testing.assert_array_equal(seen[0], expected)
        self.assertEqual(row["noise"], "gaussian")
        self.assertEqual(row["level"], 10.0)
        self.assertEqual(row["pipeline"], "toy")
        self.assertEqual(row["n_pred"], 1)

    def test_multiple_boxes_use_the_best_match(self):
        def runner(gray):
            return [[0, 0, 10, 10], [100, 100, 110, 110]]

        row, _ = self._run(runner)
        self.assertAlmostEqual(row["iou"], 1.0)
        self.assertEqual(row["n_pred"], 2)
        self.assertEqual(row["count_error"], 1)
        self.assertEqual(row["hit"], 1)

    def test_zero_overlap_keeps_the_predicted_box(self):
        def runner(gray):
            return [[40, 40, 60, 60]]

        row, _ = self._run(runner)
        self.assertEqual(row["iou"], 0.0)
        self.assertEqual(row["pred_bbox"], "40 40 60 60")


class SummarizeTests(unittest.TestCase):
    def test_known_mean_and_hit_rate(self):
        rows = [
            {"image": "a", "iou": 0.1, "count_error": 0, "time_ms": 2.0},
            {"image": "b", "iou": 0.6, "count_error": 2, "time_ms": 4.0},
        ]
        summary = evaluate.summarize(rows, 0.5)
        self.assertAlmostEqual(summary["mean_iou"], 0.35)
        self.assertAlmostEqual(summary["hit_rate"], 0.5)
        self.assertAlmostEqual(summary["mean_count_error"], 1.0)
        self.assertAlmostEqual(summary["mean_ms"], 3.0)
        self.assertEqual(summary["best_image"], "b")


if __name__ == "__main__":
    unittest.main(verbosity=2)
