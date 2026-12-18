import csv
import os
import argparse
import numpy as np
from src.restoration import (
    mean_filter,
    median_filter,
    max_filter,
    min_filter,
    midpoint_filter,
    alpha_trimmed_mean_filter,
    compute_mse,
    compute_psnr,
)
from src.frequency import apply_frequency_filter
from src import data


def add_gaussian_noise(image: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    noisy = image.astype(np.float64) + rng.normal(0.0, sigma, size=image.shape)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def add_salt_pepper_noise(image: np.ndarray, amount: float, rng: np.random.Generator) -> np.ndarray:
    noisy = image.copy()
    probs = rng.random(image.shape)
    noisy[probs < (amount / 2.0)] = 0
    noisy[probs > 1.0 - (amount / 2.0)] = 255
    return noisy


def run_restoration_experiments(
    clean_images: list[tuple[str, np.ndarray]],
    output_csv: str = "experiments/restoration_results.csv",
) -> list[dict]:
    """
    Log MSE and PSNR per filter x noise type/level, comparing spatial vs frequency domain.
    """
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    rng = np.random.default_rng(42)

    noise_configs = [
        ("gaussian", "low_sigma10", lambda img: add_gaussian_noise(img, 10.0, rng)),
        ("gaussian", "med_sigma25", lambda img: add_gaussian_noise(img, 25.0, rng)),
        ("gaussian", "high_sigma40", lambda img: add_gaussian_noise(img, 40.0, rng)),
        ("salt_pepper", "low_p0.02", lambda img: add_salt_pepper_noise(img, 0.02, rng)),
        ("salt_pepper", "med_p0.05", lambda img: add_salt_pepper_noise(img, 0.05, rng)),
        ("salt_pepper", "high_p0.10", lambda img: add_salt_pepper_noise(img, 0.10, rng)),
    ]

    filters = [
        ("spatial", "mean_3x3", lambda img: mean_filter(img, 3)),
        ("spatial", "median_3x3", lambda img: median_filter(img, 3)),
        ("spatial", "max_3x3", lambda img: max_filter(img, 3)),
        ("spatial", "min_3x3", lambda img: min_filter(img, 3)),
        ("spatial", "midpoint_3x3", lambda img: midpoint_filter(img, 3)),
        ("spatial", "alpha_trimmed_3x3_d1", lambda img: alpha_trimmed_mean_filter(img, 3, d=1)),
        ("frequency", "ideal_lpf_d0_20", lambda img: apply_frequency_filter(img, "ideal", d0=20.0)),
        ("frequency", "ideal_lpf_d0_40", lambda img: apply_frequency_filter(img, "ideal", d0=40.0)),
        ("frequency", "ideal_lpf_d0_60", lambda img: apply_frequency_filter(img, "ideal", d0=60.0)),
        ("frequency", "butterworth_lpf_d0_20", lambda img: apply_frequency_filter(img, "butterworth", d0=20.0, order=2)),
        ("frequency", "butterworth_lpf_d0_40", lambda img: apply_frequency_filter(img, "butterworth", d0=40.0, order=2)),
        ("frequency", "butterworth_lpf_d0_60", lambda img: apply_frequency_filter(img, "butterworth", d0=60.0, order=2)),
        ("frequency", "gaussian_lpf_d0_20", lambda img: apply_frequency_filter(img, "gaussian", d0=20.0)),
        ("frequency", "gaussian_lpf_d0_40", lambda img: apply_frequency_filter(img, "gaussian", d0=40.0)),
        ("frequency", "gaussian_lpf_d0_60", lambda img: apply_frequency_filter(img, "gaussian", d0=60.0)),
    ]

    rows = []
    for img_name, clean in clean_images:
        for noise_type, noise_level, noise_fn in noise_configs:
            degraded = noise_fn(clean)
            for domain, filter_name, filter_fn in filters:
                restored = filter_fn(degraded)
                rows.append({
                    "image": img_name,
                    "noise_type": noise_type,
                    "noise_level": noise_level,
                    "domain": domain,
                    "filter": filter_name,
                    "mse": round(compute_mse(clean, restored), 4),
                    "psnr": round(compute_psnr(clean, restored), 4),
                })

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image", "noise_type", "noise_level", "domain", "filter", "mse", "psnr"],
        )
        writer.writeheader()
        writer.writerows(rows)

    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="optional number of development images for a quick smoke run",
    )
    parser.add_argument(
        "--output",
        default="experiments/restoration_results.csv",
        help="CSV output path",
    )
    args = parser.parse_args()

    samples = data.discover_samples()
    split = data.ensure_split(samples)
    dev_samples = data.get_split_samples("dev", samples=samples, split=split)
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        dev_samples = dev_samples[:args.limit]
    clean_images = [
        (sample.name, data.load_image(sample.image_path, color=False))
        for sample in dev_samples
    ]
    results = run_restoration_experiments(clean_images, output_csv=args.output)
    print(
        f"Logged {len(results)} development-set experiment rows for "
        f"{len(clean_images)} images; test split not read."
    )
