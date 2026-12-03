"""Checks for the controlled degradation functions in src/data.py.

No dataset download is needed: every test uses small synthetic arrays.

Hand-worked expectations:
* Gaussian: a 201 x 201 constant-128 image with sigma 10 has a residual
  standard deviation of about 10 gray levels (within 10 +/- 0.5).
* Salt and pepper: 100 x 100 = 10,000 pixels with amount 0.10 change about
  1,000 pixels, about 500 salt (255) and 500 pepper (0).
* Speckle: a constant-100 image with sigma 0.1 has a residual standard
  deviation of about 10 gray levels.
* Poisson: a constant-100 image keeps mean 100 (within 100 +/- 0.5), and
  black pixels stay black because they carry no photons.

Run with ``python -m unittest discover -s tests -v``.
"""

from __future__ import annotations

import unittest

import numpy as np

from src import data


class GaussianNoiseTests(unittest.TestCase):
    def test_sigma_hand_worked(self):
        image = np.full((201, 201), 128, dtype=np.uint8)
        noisy = data.add_gaussian_noise(image, sigma=10.0, seed=42)
        residual = noisy.astype(np.float64) - 128.0
        self.assertEqual(noisy.dtype, np.uint8)
        self.assertAlmostEqual(float(residual.mean()), 0.0, delta=0.3)
        self.assertAlmostEqual(float(residual.std()), 10.0, delta=0.5)

    def test_zero_sigma_is_identity(self):
        image = np.arange(64, dtype=np.uint8).reshape(8, 8)
        self.assertTrue(np.array_equal(data.add_gaussian_noise(image, sigma=0.0), image))

    def test_same_seed_is_reproducible(self):
        image = np.random.default_rng(3).integers(0, 256, (30, 40), dtype=np.uint8)
        first = data.add_gaussian_noise(image, sigma=8.0, seed=7)
        second = data.add_gaussian_noise(image, sigma=8.0, seed=7)
        different = data.add_gaussian_noise(image, sigma=8.0, seed=8)
        self.assertTrue(np.array_equal(first, second))
        self.assertFalse(np.array_equal(first, different))


class SaltPepperNoiseTests(unittest.TestCase):
    def test_amount_hand_worked(self):
        image = np.full((100, 100), 128, dtype=np.uint8)
        noisy = data.add_salt_pepper_noise(image, amount=0.10, seed=42)
        salt = int(np.count_nonzero(noisy == 255)) / image.size
        pepper = int(np.count_nonzero(noisy == 0)) / image.size
        self.assertAlmostEqual(salt, 0.05, delta=0.01)
        self.assertAlmostEqual(pepper, 0.05, delta=0.01)
        self.assertTrue(np.isin(noisy, [0, 128, 255]).all())

    def test_zero_amount_is_identity(self):
        image = np.arange(64, dtype=np.uint8).reshape(8, 8)
        self.assertTrue(np.array_equal(data.add_salt_pepper_noise(image, amount=0.0), image))

    def test_amount_out_of_range(self):
        image = np.zeros((4, 4), dtype=np.uint8)
        with self.assertRaises(ValueError):
            data.add_salt_pepper_noise(image, amount=1.5)


class SpeckleNoiseTests(unittest.TestCase):
    def test_sigma_hand_worked(self):
        image = np.full((201, 201), 100, dtype=np.uint8)
        noisy = data.add_speckle_noise(image, sigma=0.1, seed=5)
        residual = noisy.astype(np.float64) - 100.0
        self.assertAlmostEqual(float(residual.mean()), 0.0, delta=0.5)
        self.assertAlmostEqual(float(residual.std()), 10.0, delta=0.5)

    def test_black_stays_black(self):
        zeros = np.zeros((8, 8), dtype=np.uint8)
        self.assertFalse(data.add_speckle_noise(zeros, seed=1).any())


class PoissonNoiseTests(unittest.TestCase):
    def test_mean_preserved(self):
        image = np.full((201, 201), 100, dtype=np.uint8)
        noisy = data.add_poisson_noise(image, scale=1.0, seed=7)
        self.assertAlmostEqual(float(noisy.mean()), 100.0, delta=0.5)

    def test_black_stays_black(self):
        zeros = np.zeros((8, 8), dtype=np.uint8)
        self.assertFalse(data.add_poisson_noise(zeros, seed=1).any())

    def test_scale_must_be_positive(self):
        image = np.zeros((4, 4), dtype=np.uint8)
        with self.assertRaises(ValueError):
            data.add_poisson_noise(image, scale=0.0)


class DegradeImageTests(unittest.TestCase):
    def test_dispatch_matches_direct_calls(self):
        image = np.random.default_rng(11).integers(0, 256, (20, 30), dtype=np.uint8)
        self.assertTrue(
            np.array_equal(
                data.degrade_image(image, "gaussian", seed=1),
                data.add_gaussian_noise(image, 10.0, seed=1),
            )
        )
        self.assertTrue(
            np.array_equal(
                data.degrade_image(image, "salt_pepper", 0.05, seed=1),
                data.add_salt_pepper_noise(image, 0.05, seed=1),
            )
        )
        self.assertTrue(
            np.array_equal(
                data.degrade_image(image, "speckle", seed=1),
                data.add_speckle_noise(image, 0.1, seed=1),
            )
        )
        self.assertTrue(
            np.array_equal(
                data.degrade_image(image, "poisson", seed=1),
                data.add_poisson_noise(image, 1.0, seed=1),
            )
        )

    def test_unknown_noise_type(self):
        image = np.zeros((4, 4), dtype=np.uint8)
        with self.assertRaises(ValueError):
            data.degrade_image(image, "blur")

    def test_colour_images_keep_shape_and_dtype(self):
        image = np.random.default_rng(3).integers(0, 256, (20, 30, 3), dtype=np.uint8)
        functions = (
            data.add_gaussian_noise,
            data.add_salt_pepper_noise,
            data.add_speckle_noise,
            data.add_poisson_noise,
        )
        for function in functions:
            noisy = function(image, seed=1)
            self.assertEqual(noisy.shape, image.shape)
            self.assertEqual(noisy.dtype, np.uint8)

    def test_rejects_non_uint8_and_bad_rank(self):
        with self.assertRaises(ValueError):
            data.add_gaussian_noise(np.zeros((4, 4), dtype=np.float32))
        with self.assertRaises(ValueError):
            data.add_gaussian_noise(np.zeros((4, 4, 3, 3), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
