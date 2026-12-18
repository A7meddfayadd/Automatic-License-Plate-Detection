"""Checks of the final pipeline, its entry point and the failure classes."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src import data, enhancement, failure_final, metrics, pipeline, run_pipeline


def plate_scene() -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Grey car with a bright plate: ten dark vertical strokes in a row."""
    image = np.full((240, 400), 90, dtype=np.uint8)
    image[140:166, 150:240] = 220
    for x in range(156, 234, 8):
        image[144:162, x:x + 3] = 20
    return image, (150, 140, 240, 166)


class ImpulseTests(unittest.TestCase):
    def test_fraction_counts_only_isolated_extremes(self):
        image = np.full((10, 10), 100, dtype=np.uint8)
        image[2, 2], image[7, 7] = 255, 0
        self.assertAlmostEqual(enhancement.impulse_fraction(image), 0.02)

    def test_saturated_area_is_not_noise(self):
        image = np.full((20, 20), 100, dtype=np.uint8)
        image[:10] = 255
        self.assertEqual(enhancement.impulse_fraction(image), 0.0)

    def test_clean_image_is_returned_unchanged(self):
        image, _ = plate_scene()
        np.testing.assert_array_equal(enhancement.remove_impulses(image), image)

    def test_impulses_are_removed(self):
        image = np.full((10, 10), 100, dtype=np.uint8)
        image[2, 2], image[7, 7] = 255, 0
        np.testing.assert_array_equal(enhancement.remove_impulses(image), 100)


class ScoreTests(unittest.TestCase):
    def test_typical_plate_has_zero_shape_terms(self):
        # 100 x 33 px in a 500 px wide image: aspect 3.03, relative width 0.2.
        table = np.zeros((301, 501))
        terms = pipeline.score_terms((200, 164, 300, 197), table)
        aspect = (np.log(100 / 33 / 3.3) / 0.45) ** 2
        size = (np.log(0.2 / 0.22) / 0.6) ** 2
        self.assertAlmostEqual(terms["aspect"], -aspect)
        self.assertAlmostEqual(terms["size"], -size)
        self.assertGreater(terms["position"], -0.01)
        self.assertEqual(terms["contrast"], -1.0)  # no edges at all

    def test_contrast_is_the_log_ratio(self):
        gradient = np.full((40, 60), 5.0)
        gradient[10:20, 10:40] = 20.0
        table = np.zeros((41, 61))
        table[1:, 1:] = gradient.cumsum(axis=0).cumsum(axis=1)
        terms = pipeline.score_terms((10, 10, 40, 20), table)
        self.assertAlmostEqual(terms["contrast"], np.log(20.0 / (5.0 + 5.0)))


class JoinTests(unittest.TestCase):
    def test_only_close_boxes_of_one_row_are_joined(self):
        left, right = (10, 10, 30, 20), (35, 11, 60, 21)
        lower, far = (35, 40, 60, 50), (200, 10, 220, 20)
        unions = pipeline.join_row_neighbours([left, right, lower, far], gap=1.0)
        self.assertEqual(unions, [(10, 10, 60, 21)])


class FinalPipelineTests(unittest.TestCase):
    def test_finds_the_plate(self):
        image, truth = plate_scene()
        result = pipeline.pipeline_final(image, **run_pipeline.load_settings())
        self.assertEqual(result.boxes.shape, (1, 4))
        self.assertGreater(metrics.iou_box(result.boxes[0], truth), 0.6)
        self.assertEqual(set(np.unique(result.stages["threshold_mask"])), {0, 255})
        self.assertEqual(len(result.timings), 5)

    def test_survives_salt_and_pepper(self):
        image, truth = plate_scene()
        noisy = data.degrade_image(image, "salt_pepper", 0.05, seed=42)
        box = pipeline.pipeline_final(noisy, **run_pipeline.load_settings()).boxes[0]
        self.assertGreater(metrics.iou_box(box, truth), 0.5)

    def test_flat_image_gives_no_box(self):
        flat = np.full((100, 150), 128, dtype=np.uint8)
        self.assertEqual(len(pipeline.pipeline_final(flat).boxes), 0)

    def test_every_option_runs(self):
        image, _ = plate_scene()
        for change in (
            {"smoothing": "frequency"}, {"smoothing": "median"}, {"smoothing": "none"},
            {"edge": "log"}, {"edge": "line"}, {"grouping": "linking"},
            {"grouping": "none"}, {"order": "open-close"}, {"selection": "largest"},
            {"fill_holes": True}, {"join_gap": 1.0}, {"shape": "ellipse"}, {"shape": "cross"},
        ):
            with self.subTest(change):
                boxes = pipeline.pipeline_final(image, **change).boxes
                self.assertLessEqual(len(boxes), 1)

    def test_unknown_option_is_rejected(self):
        image, _ = plate_scene()
        with self.assertRaises(ValueError):
            pipeline.pipeline_final(image, smoothing="magic")


class RunPipelineTests(unittest.TestCase):
    def test_run_accepts_rgb_and_reports_everything(self):
        image, truth = plate_scene()
        result = run_pipeline.run(cv2.cvtColor(image, cv2.COLOR_GRAY2RGB))
        self.assertGreater(metrics.iou_box(result["box"], truth), 0.6)
        self.assertIn("plate at", result["decision"])
        self.assertEqual(result["output"].shape, (240, 400, 3))

    def test_command_line_writes_image_stages_and_table(self):
        image, _ = plate_scene()
        with tempfile.TemporaryDirectory() as folder:
            photo = Path(folder) / "car.png"
            cv2.imwrite(str(photo), image)
            out = Path(folder) / "out"
            self.assertEqual(run_pipeline.main([str(photo), "--out", str(out)]), 0)
            self.assertEqual({p.name for p in out.iterdir()},
                             {"car_plate.png", "car_stages.png", "measurements.csv"})

    def test_demo_process(self):
        path = data.PROJECT_ROOT / "app" / "app.py"
        spec = importlib.util.spec_from_file_location("demo_app", path)
        app = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(app)
        image, _ = plate_scene()
        gallery, message = app.process(image)
        self.assertEqual(len(gallery), 7)
        self.assertIn("plate at", message)
        self.assertEqual(app.process(None)[0], [])


class FailureClassTests(unittest.TestCase):
    PLATE = np.array([[100, 100, 200, 130]])

    def classify(self, candidates, blobs):
        return failure_final.classify(self.PLATE, np.array(candidates).reshape(-1, 4), blobs)

    def test_each_cause(self):
        self.assertEqual(self.classify([[100, 100, 200, 130]], []), "found but not selected")
        self.assertEqual(self.classify([], [(0, 0, 50, 20)]), "no plate edges")
        self.assertEqual(self.classify([], [(50, 50, 250, 200)]), "merged with background")
        self.assertEqual(self.classify([], [(100, 100, 120, 130)]), "fragmented")
        self.assertEqual(self.classify([], [(150, 110, 250, 140)]), "loose box")


if __name__ == "__main__":
    unittest.main()
