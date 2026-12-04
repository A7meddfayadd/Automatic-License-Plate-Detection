"""Week 11 enhancement experiments on the development split.

Run with ``python -m src.enhancement_study``.

Study: which smoothing filter (mean, Gaussian, median) and which kernel size
(3, 5, 7) best removes controlled noise from the development images?

For every development scene the clean grayscale image is degraded with
``src.data.degrade_image`` (Gaussian noise sigma 10/20/30 and salt-and-pepper
noise 2/5/10 %, seed = 42 + scene index), every filter is applied, and the
result is compared with the clean image using MSE and PSNR from
``src.metrics``.  The test split is never read.

Outputs (all under ``experiments/``):
    * ``enhancement_smoothing_dev.csv``  one row per filter x size x noise x level
    * ``enhancement_results.md``         tables, chosen filter and findings
    * ``experiment_log.csv``             one row per configuration (upserted)
    * ``figures/enh_*.png``              kernel-size plot, examples, Pipeline A figure
"""

from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import data, enhancement, metrics

SEED = 42
AUTHOR = "haneen (Enhancement Engineer)"
NOISE_LEVELS = {
    "gaussian": (10.0, 20.0, 30.0),  # sigma in gray levels
    "salt_pepper": (0.02, 0.05, 0.10),  # fraction of corrupted pixels
}
FILTERS = {
    "mean": enhancement.mean_filter,
    "gaussian": enhancement.gaussian_filter,
    "median": enhancement.median_filter,
}
KSIZES = (3, 5, 7)
# Realistic setting used to choose the filter for Pipeline A: the Week-10
# analysis measured a residual noise sigma of 13.6 (median) on the raw photos.
PIPELINE_NOISE = ("gaussian", 10.0)

EXPERIMENTS = data.PROJECT_ROOT / "experiments"
FIGURES = EXPERIMENTS / "figures"
SUMMARY_CSV = EXPERIMENTS / "enhancement_smoothing_dev.csv"
RESULTS_MD = EXPERIMENTS / "enhancement_results.md"
LOG_CSV = EXPERIMENTS / "experiment_log.csv"
RUN_PREFIX = "W11-ENH-"
LOG_FIELDS = [
    "run_id",
    "date",
    "author",
    "pipeline",
    "stage",
    "method",
    "parameters",
    "seed",
    "processing_time_s",
    "metric_name",
    "metric_value",
    "notes",
]


def level_label(noise: str, level: float) -> str:
    """Human-readable noise level, e.g. ``sigma=20`` or ``5%``."""
    return f"sigma={level:g}" if noise == "gaussian" else f"{level * 100:g}%"


def run_study(samples: list[data.Sample]) -> list[dict]:
    """Degrade, filter and score every development scene.

    Returns one summary row per (noise, level, filter, ksize), plus one row per
    (noise, level) with ``filter = "none"`` for the unfiltered noisy input.
    """
    scores: dict[tuple, dict[str, list[float]]] = {}

    def add(key: tuple, psnr: float, mse: float, seconds: float) -> None:
        """Store one image's PSNR, MSE and filter time under its configuration."""
        entry = scores.setdefault(key, {"psnr": [], "mse": [], "time": []})
        entry["psnr"].append(psnr)
        entry["mse"].append(mse)
        entry["time"].append(seconds)

    for index, sample in enumerate(samples):
        clean = data.load_image(sample.image_path, color=False)
        for noise, levels in NOISE_LEVELS.items():
            for level in levels:
                noisy = data.degrade_image(clean, noise, level, seed=SEED + index)
                add((noise, level, "none", 0), metrics.psnr(clean, noisy),
                    metrics.mse(clean, noisy), 0.0)
                for name, smooth in FILTERS.items():
                    for ksize in KSIZES:
                        begin = time.perf_counter()
                        restored = smooth(noisy, ksize)
                        elapsed = time.perf_counter() - begin
                        add((noise, level, name, ksize), metrics.psnr(clean, restored),
                            metrics.mse(clean, restored), elapsed)
        if (index + 1) % 50 == 0:
            print(f"  {index + 1}/{len(samples)} scenes done")

    rows = []
    for (noise, level, name, ksize), entry in scores.items():
        psnr = np.asarray(entry["psnr"])
        rows.append(
            {
                "noise": noise,
                "level": level,
                "filter": name,
                "ksize": ksize,
                "n_images": len(psnr),
                "mean_psnr": float(psnr.mean()),
                "std_psnr": float(psnr.std()),
                "mean_mse": float(np.mean(entry["mse"])),
                "mean_ms": float(np.mean(entry["time"]) * 1000.0),
                "total_s": float(np.sum(entry["time"])),
            }
        )
    return rows


def best_rows(rows: list[dict]) -> dict[tuple, dict]:
    """Highest mean PSNR per (noise, level), ignoring the unfiltered input."""
    best: dict[tuple, dict] = {}
    for row in rows:
        if row["filter"] == "none":
            continue
        key = (row["noise"], row["level"])
        if key not in best or row["mean_psnr"] > best[key]["mean_psnr"]:
            best[key] = row
    return best


def find_row(rows: list[dict], noise: str, level: float, name: str, ksize: int) -> dict:
    """Return the summary row for one configuration."""
    for row in rows:
        if (row["noise"], row["level"], row["filter"], row["ksize"]) == (
            noise, level, name, ksize
        ):
            return row
    raise KeyError((noise, level, name, ksize))


def write_summary_csv(rows: list[dict]) -> None:
    """Write the aggregated table, one row per configuration."""
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.4f}" if isinstance(v, float) else v
                             for k, v in row.items()})


def write_experiment_log(rows: list[dict], n_scenes: int) -> None:
    """Upsert one log row per filter x size x noise x level."""
    date = datetime.now().astimezone().isoformat(timespec="seconds")
    noisy_psnr = {(r["noise"], r["level"]): r["mean_psnr"] for r in rows
                  if r["filter"] == "none"}
    new_rows = []
    for row in rows:
        if row["filter"] == "none":
            continue
        border = "replicate" if row["filter"] == "median" else "reflect101"
        new_rows.append(
            {
                "run_id": (
                    f"{RUN_PREFIX}{row['filter'].upper()}{row['ksize']}-"
                    f"{row['noise'].upper()}-{level_label(row['noise'], row['level'])}"
                ),
                "date": date,
                "author": AUTHOR,
                "pipeline": "enhancement",
                "stage": "smoothing",
                "method": f"{row['filter']}_filter",
                "parameters": (
                    f"ksize={row['ksize']}; border={border}; noise={row['noise']}; "
                    f"level={row['level']:g}"
                ),
                "seed": SEED,
                "processing_time_s": f"{row['total_s']:.3f}",
                "metric_name": "mean_psnr_db_dev",
                "metric_value": f"{row['mean_psnr']:.4f}",
                "notes": (
                    f"dev split; {n_scenes} unique scenes; std={row['std_psnr']:.3f}; "
                    f"noisy input psnr={noisy_psnr[(row['noise'], row['level'])]:.3f}; "
                    "noise seed = 42 + scene index"
                ),
            }
        )
    upsert_log(new_rows)


def upsert_log(new_rows: list[dict]) -> None:
    """Replace log rows that have the same run_id, keep every other row."""
    existing: list[dict] = []
    if LOG_CSV.is_file():
        with open(LOG_CSV, newline="", encoding="utf-8") as handle:
            existing = list(csv.DictReader(handle))
    replaced = {row["run_id"] for row in new_rows}
    kept = [row for row in existing if row["run_id"] not in replaced]
    with open(LOG_CSV, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_FIELDS)
        writer.writeheader()
        writer.writerows(kept + new_rows)


# --------------------------------------------------------------------------
# Point transformations: histograms before and after
# --------------------------------------------------------------------------

POINT_METHODS = {
    "original": lambda g: g,
    "negative": enhancement.negative,
    "log": enhancement.log_transform,
    "gamma 0.6": lambda g: enhancement.gamma_transform(g, 0.6),
    "gamma 1.5": lambda g: enhancement.gamma_transform(g, 1.5),
    "contrast stretch 2-98%": enhancement.contrast_stretch,
    "histogram equalization": enhancement.histogram_equalization,
}


def entropy_bits(image: np.ndarray) -> float:
    """Shannon entropy of the gray-level histogram, in bits (max 8 for uint8)."""
    p = enhancement.histogram(image) / image.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def run_point_study(samples: list[data.Sample]) -> list[dict]:
    """Contrast (std), brightness (mean) and entropy after each point method."""
    values: dict[str, dict[str, list[float]]] = {
        name: {"std": [], "mean": [], "entropy": [], "time": []} for name in POINT_METHODS
    }
    for sample in samples:
        gray = data.load_image(sample.image_path, color=False)
        for name, method in POINT_METHODS.items():
            begin = time.perf_counter()
            out = method(gray)
            values[name]["time"].append(time.perf_counter() - begin)
            values[name]["std"].append(float(out.std()))
            values[name]["mean"].append(float(out.mean()))
            values[name]["entropy"].append(entropy_bits(out))
    return [
        {
            "method": name,
            "mean_std": float(np.mean(v["std"])),
            "p05_std": float(np.percentile(v["std"], 5)),
            "mean_brightness": float(np.mean(v["mean"])),
            "mean_entropy": float(np.mean(v["entropy"])),
            "mean_ms": float(np.mean(v["time"]) * 1000.0),
            "total_s": float(np.sum(v["time"])),
        }
        for name, v in values.items()
    ]


def write_point_log(point_rows: list[dict], n_scenes: int) -> None:
    """One log row per point transformation (contrast after the method)."""
    date = datetime.now().astimezone().isoformat(timespec="seconds")
    new_rows = []
    for row in point_rows:
        if row["method"] == "original":
            continue
        slug = row["method"].split()[0].upper() + (
            row["method"].split()[1] if row["method"].startswith("gamma") else ""
        )
        new_rows.append(
            {
                "run_id": f"{RUN_PREFIX}POINT-{slug}",
                "date": date,
                "author": AUTHOR,
                "pipeline": "enhancement",
                "stage": "point_transformation",
                "method": row["method"],
                "parameters": "lut on uint8 gray; no neighbourhood",
                "seed": SEED,
                "processing_time_s": f"{row['total_s']:.3f}",
                "metric_name": "mean_gray_std_dev",
                "metric_value": f"{row['mean_std']:.4f}",
                "notes": (
                    f"dev split; {n_scenes} unique scenes; p05 std={row['p05_std']:.2f}; "
                    f"brightness={row['mean_brightness']:.1f}; "
                    f"entropy={row['mean_entropy']:.3f} bits"
                ),
            }
        )
    upsert_log(new_rows)


def point_examples(samples: list[data.Sample]) -> dict[str, data.Sample]:
    """The lowest-contrast and the darkest street-photo development scenes."""
    stats = []
    for sample in samples:
        gray = data.load_image(sample.image_path, color=False)
        black = float(np.mean(gray <= 5))  # fraction of (near) black pixels
        stats.append((float(gray.std()), float(gray.mean()), sample, black))
    low_contrast = min(stats, key=lambda item: (item[0], item[2].name))[2]
    # Skip studio cut-outs on a black background: their darkness is the
    # background, not the lighting of the scene.
    photos = [item for item in stats
              if item[2] is not low_contrast and item[3] < 0.05]
    darkest = min(photos, key=lambda item: (item[1], item[2].name))[2]
    return {"lowest contrast": low_contrast, "darkest street photo": darkest}


def plot_point_operations(examples: dict[str, data.Sample], path: Path) -> None:
    """Image and histogram after every point method, for each example scene."""
    n_cols = len(POINT_METHODS)
    figure, axes = plt.subplots(2 * len(examples), n_cols, figsize=(2.6 * n_cols, 10.5))
    for e, (label, sample) in enumerate(examples.items()):
        gray = data.load_image(sample.image_path, color=False)
        for c, (name, method) in enumerate(POINT_METHODS.items()):
            out = method(gray)
            image_axis, hist_axis = axes[2 * e, c], axes[2 * e + 1, c]
            image_axis.imshow(out, cmap="gray", vmin=0, vmax=255)
            image_axis.set_title(f"{name}\nstd {out.std():.1f}", fontsize=8)
            image_axis.axis("off")
            counts = enhancement.histogram(out)
            hist_axis.bar(np.arange(256), counts, width=1.0, color="steelblue")
            # Scale to the inner levels so one spike at 0 or 255 does not hide the rest.
            hist_axis.set_ylim(0, 1.1 * max(1, counts[1:255].max()))
            hist_axis.set_xlim(0, 255)
            hist_axis.set_yticks([])
            hist_axis.tick_params(labelsize=7)
        axes[2 * e, 0].text(-0.15, 0.5, f"{label}\n{sample.name}", rotation=90,
                            va="center", ha="right", fontsize=9,
                            transform=axes[2 * e, 0].transAxes)
    figure.suptitle("Point transformations on development images: image and histogram")
    figure.tight_layout()
    figure.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(figure)


def plot_kernel_study(rows: list[dict], path: Path) -> None:
    """Mean PSNR against kernel size, one panel per noise type and level."""
    colors = {"mean": "tab:blue", "gaussian": "tab:orange", "median": "tab:green"}
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for r, (noise, levels) in enumerate(NOISE_LEVELS.items()):
        for c, level in enumerate(levels):
            axis = axes[r, c]
            for name in FILTERS:
                values = [find_row(rows, noise, level, name, k)["mean_psnr"] for k in KSIZES]
                axis.plot(KSIZES, values, marker="o", color=colors[name], label=name)
            baseline = find_row(rows, noise, level, "none", 0)["mean_psnr"]
            axis.axhline(baseline, color="gray", linestyle="--", label="noisy input")
            axis.set_title(f"{noise} noise, {level_label(noise, level)}")
            axis.set_xticks(KSIZES)
            axis.set_xlabel("kernel size k")
            axis.set_ylabel("mean PSNR on dev (dB)")
            axis.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    figure.suptitle("Smoothing kernel-size study (development split, higher is better)")
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def plate_crop(sample: data.Sample, image: np.ndarray, margin: int = 25) -> np.ndarray:
    """Crop the first reference plate box with a margin around it."""
    x1, y1, x2, y2 = (int(round(v)) for v in sample.boxes[0])
    height, width = image.shape[:2]
    return image[max(0, y1 - margin):min(height, y2 + margin),
                 max(0, x1 - margin):min(width, x2 + margin)]


def plot_examples(sample: data.Sample, index: int, path: Path, ksize: int = 5) -> None:
    """Plate crop: clean, noisy and each filter, for both noise types."""
    clean = data.load_image(sample.image_path, color=False)
    settings = [("gaussian", 20.0), ("salt_pepper", 0.05)]
    figure, axes = plt.subplots(2, 5, figsize=(15, 5.6))
    for r, (noise, level) in enumerate(settings):
        noisy = data.degrade_image(clean, noise, level, seed=SEED + index)
        panels = [("clean", clean), (f"noisy {level_label(noise, level)}", noisy)]
        panels += [(f"{name} {ksize}x{ksize}", smooth(noisy, ksize))
                   for name, smooth in FILTERS.items()]
        for axis, (title, image) in zip(axes[r], panels):
            crop = plate_crop(sample, image)
            score = "" if title == "clean" else f"\nPSNR {metrics.psnr(clean, image):.1f} dB"
            axis.imshow(crop, cmap="gray", vmin=0, vmax=255)
            axis.set_title(f"{noise}: {title}{score}", fontsize=9)
            axis.axis("off")
    figure.suptitle(f"{sample.name} (dev): plate region after each {ksize}x{ksize} filter")
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_pipeline_a(sample: data.Sample, name: str, ksize: int, path: Path) -> None:
    """Before/after the chosen smoothing, and its effect on the Sobel gradient.

    Pipeline A localizes the plate from the gradient magnitude, so the figure
    shows what the gradient stage receives with and without smoothing.
    """
    gray = data.load_image(sample.image_path, color=False)
    smoothed = FILTERS[name](gray, ksize)
    before = enhancement.gradient_magnitude(gray)
    after = enhancement.gradient_magnitude(smoothed)
    top = max(before.max(), after.max())
    panels = [
        ("grayscale input (uint8 0-255)", gray, "gray", 255),
        (f"after {name} {ksize}x{ksize} (uint8 0-255)", smoothed, "gray", 255),
        ("Sobel magnitude of input (float)", before, "magma", top),
        (f"Sobel magnitude after {name} (float)", after, "magma", top),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for axis, (title, image, cmap, vmax) in zip(axes.ravel(), panels):
        axis.imshow(image, cmap=cmap, vmin=0, vmax=vmax)
        x1, y1, x2, y2 = sample.boxes[0]
        axis.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                     edgecolor="lime", linewidth=1.5))
        axis.set_title(title, fontsize=10)
        axis.axis("off")
    figure.suptitle(f"Pipeline A enhancement stage on {sample.name} (dev); green = plate")
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def write_results_md(
    rows: list[dict],
    point_rows: list[dict],
    n_scenes: int,
    chosen: dict,
    figures: dict,
) -> None:
    """Write tables, the chosen filter and findings to ``enhancement_results.md``."""
    best = best_rows(rows)
    date = datetime.now().astimezone().isoformat(timespec="seconds")
    lines = [
        "# Week 11 - enhancement results (development split)",
        "",
        f"Generated: {date} by `python -m src.enhancement_study`  ",
        f"Author: {AUTHOR}  ",
        f"Data: {n_scenes} development scenes (canonical copies); the test split is not "
        "read.  ",
        "Noise: `src.data.degrade_image`, seed = 42 + scene index.  ",
        "Metric: PSNR = 10 log10(255^2 / MSE) between the clean image and the "
        "filtered noisy image (`src.metrics`), mean +/- std over the scenes.  ",
        "Border handling: reflect-101 for mean and Gaussian, replicate for median "
        "(identical to the OpenCV functions they are checked against).",
        "",
        "## 1. Point transformations (no noise added)",
        "",
        "Mean over the development scenes of the gray-level standard deviation "
        "(contrast), its 5th percentile (the low-contrast tail), the mean gray level "
        "(brightness) and the histogram entropy.",
        "",
        "| Method | Mean std | p05 std | Brightness | Entropy (bits) | ms/image |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in point_rows:
        lines.append(
            f"| {row['method']} | {row['mean_std']:.1f} | {row['p05_std']:.1f} | "
            f"{row['mean_brightness']:.1f} | {row['mean_entropy']:.2f} | "
            f"{row['mean_ms']:.2f} |"
        )
    lines += ["", "Which defect each method corrects:", ""] + POINT_FINDINGS + [
        "",
        "## 2. Kernel-size study: mean PSNR (dB)",
        "",
    ]
    for noise, levels in NOISE_LEVELS.items():
        header = " | ".join(level_label(noise, level) for level in levels)
        lines += [
            f"### {noise} noise",
            "",
            f"| Filter | k | {header} | ms/image |",
            "|---|---:|" + "---:|" * len(levels) + "---:|",
        ]
        noisy = " | ".join(
            f"{find_row(rows, noise, level, 'none', 0)['mean_psnr']:.2f}" for level in levels
        )
        lines.append(f"| noisy input | - | {noisy} | - |")
        for name in FILTERS:
            for ksize in KSIZES:
                cells = []
                for level in levels:
                    row = find_row(rows, noise, level, name, ksize)
                    mark = "**" if best[(noise, level)] is row else ""
                    value = f"{row['mean_psnr']:.2f} +/- {row['std_psnr']:.2f}"
                    cells.append(f"{mark}{value}{mark}")
                ms = np.mean([find_row(rows, noise, lv, name, ksize)["mean_ms"]
                              for lv in levels])
                lines.append(f"| {name} | {ksize} | {' | '.join(cells)} | {ms:.1f} |")
        lines.append("")
    lines += [
        "Bold = best filter for that noise level.",
        "",
        "## 3. Best filter per noise type and level",
        "",
        "| Noise | Level | Best filter | Mean PSNR (dB) | Gain over noisy input (dB) |",
        "|---|---|---|---:|---:|",
    ]
    for (noise, level), row in best.items():
        gain = row["mean_psnr"] - find_row(rows, noise, level, "none", 0)["mean_psnr"]
        lines.append(
            f"| {noise} | {level_label(noise, level)} | {row['filter']} "
            f"{row['ksize']}x{row['ksize']} | {row['mean_psnr']:.2f} | {gain:+.2f} |"
        )
    lines += [
        "",
        "## 4. Filter chosen for Pipeline A",
        "",
        f"Chosen: **{chosen['filter']} {chosen['ksize']}x{chosen['ksize']}**, the best "
        f"filter at the realistic noise setting {PIPELINE_NOISE[0]} "
        f"{level_label(*PIPELINE_NOISE)} (Week-10 analysis: residual noise sigma about "
        f"13.6 on the raw photos), mean PSNR {chosen['mean_psnr']:.2f} dB.",
        "",
        "## 5. Figures",
        "",
    ]
    lines += [f"- {caption}: `{path.relative_to(data.PROJECT_ROOT).as_posix()}`"
              for caption, path in figures.items()]
    lines += ["", "## 6. Smoothing findings", ""] + FINDINGS + [
        "",
        "Per-configuration smoothing numbers: `experiments/enhancement_smoothing_dev.csv`; "
        "log rows `W11-ENH-*` in `experiments/experiment_log.csv`.",
        "",
    ]
    RESULTS_MD.write_text("\n".join(lines), encoding="utf-8")


# Written after inspecting the numbers of the run; re-check them if the study
# settings change.
POINT_FINDINGS: list[str] = [
    "- **Negative** leaves contrast (66.3) and entropy (7.40) unchanged and only "
    "inverts the gray levels; it corrects no defect here, and the Sobel magnitude "
    "is identical, so it has no effect on a gradient-based pipeline.",
    "- **Log** expands dark levels and compresses bright ones: brightness rises to "
    "200.7, contrast falls to 41.6 and entropy to 6.35.  It suits very dark images "
    "only; on this mostly mid-to-bright dataset it washes the plates out.",
    "- **Gamma 0.6** brightens dark images (brightness 109.9 -> 144.1) but lowers "
    "contrast; **gamma 1.5** darkens washed-out images (83.9) with slightly more "
    "mean contrast (67.2) but a weaker low-contrast tail (p05 45.8).  Each fixes "
    "one exposure problem and worsens the opposite one, so a global gamma is not "
    "used.",
    "- **Contrast stretching (2-98 %)** corrects low contrast without moving the "
    "brightness (110.5): mean contrast 66.3 -> 74.4 and the low-contrast tail "
    "48.5 -> 60.0, with almost no entropy loss (7.28).",
    "- **Histogram equalization** gives the highest and most uniform contrast "
    "(mean 74.9, p05 73.0) but pushes every image to mid-gray (127.2), merges "
    "levels (entropy 7.16, gaps in the histogram) and amplifies texture in flat "
    "regions such as road and foliage (Cars331 in the figure).",
    "- **Decision:** contrast stretching is the safest point transformation for "
    "the low-contrast tail; histogram equalization is kept as the stronger "
    "alternative.  Whether either improves plate IoU is tested in the "
    "with/without-enhancement ablation of Pipeline A.",
]

FINDINGS: list[str] = [
    "1. **Small kernels win.** For every noise type and level the best filter uses a "
    "3x3 kernel, and PSNR falls as k grows to 5 and 7.  A median plate is only "
    "69 x 25 px with character strokes a few pixels wide, so larger windows blur "
    "real detail faster than they remove noise (over-smoothing).",
    "2. **Gaussian noise -> Gaussian 3x3.** It is best at sigma 10, 20 and 30 "
    "(+1.2 to +6.0 dB over the noisy input).  At sigma 10 a 3x3 mean filter "
    "(27.64 dB) is *worse* than no filtering (28.36 dB): its flat weights blur "
    "edges as much as they reduce noise, while the Gaussian weights favour the "
    "centre pixel.",
    "3. **Salt-and-pepper noise -> median 3x3**, by a wide margin (+8.3 to +13.9 dB). "
    "Linear filters only spread each 0/255 impulse over the window (mean 3x3 at "
    "10 %: 21.93 dB vs median 3x3: 28.65 dB); the median discards it.",
    "4. **Bigger kernels only pay off for linear filters under heavy noise.** At "
    "sigma 30 Gaussian 5x5 is within 0.1 dB of 3x3, and at 10 % salt-and-pepper "
    "Gaussian 5x5 beats 3x3, but neither beats the 3x3 winners above.",
    "5. **Cost.** Gaussian 3x3 takes about 9 ms per image and median 3x3 about "
    "20-26 ms (NumPy implementations); median 7x7 takes about 100 ms.  All are "
    "far inside the 10-minute Colab budget.",
    "6. **Decision for Pipeline A:** smooth with **Gaussian 3x3** before the Sobel "
    "gradient, because the noise in the raw photos is Gaussian-like (Week-10 "
    "residual sigma about 13.6).  Keep **median 3x3** for impulse noise in the "
    "robustness runs.  Do not use k >= 5 on this dataset.",
    "7. **Limitation.** PSNR measures how close the filtered image is to the clean "
    "one, not whether the plate is found, and the 'clean' photos already carry "
    "their own noise.  The effect on IoU is measured in the with/without "
    "enhancement ablation once Pipeline A runs end to end.",
]


def median_plate_example(samples: list[data.Sample]) -> data.Sample:
    """Single-plate scene whose plate size is closest to the dataset median (69 x 25)."""
    def distance(sample: data.Sample) -> tuple[float, str]:
        """Pixel distance of the plate size from 69 x 25; the name breaks ties."""
        x1, y1, x2, y2 = sample.boxes[0]
        return abs((x2 - x1) - 69) + abs((y2 - y1) - 25), sample.name

    return min((s for s in samples if len(s.boxes) == 1), key=distance)


def load_summary_csv() -> list[dict]:
    """Read the rows written by :func:`write_summary_csv` back with their types."""
    with open(SUMMARY_CSV, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["ksize"] = int(row["ksize"])
        row["n_images"] = int(row["n_images"])
        for key in ("level", "mean_psnr", "std_psnr", "mean_mse", "mean_ms", "total_s"):
            row[key] = float(row[key])
    return rows


def main(argv: list[str] | None = None) -> int:
    """Run the smoothing and point studies on the dev split and write all outputs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--reuse-summary",
        action="store_true",
        help="skip the 8-minute study and rebuild figures/report from the saved CSV",
    )
    args = parser.parse_args(argv)

    samples = data.discover_samples()
    split = data.ensure_split(samples, seed=SEED)
    dev = data.get_split_samples("dev", samples=samples, split=split)
    FIGURES.mkdir(parents=True, exist_ok=True)
    if args.reuse_summary:
        rows = load_summary_csv()
        print(f"Reusing {SUMMARY_CSV.name} ({len(rows)} rows); experiment log unchanged")
    else:
        print(f"Running smoothing study on {len(dev)} development scenes ...")
        begin = time.perf_counter()
        rows = run_study(dev)
        print(f"Study finished in {time.perf_counter() - begin:.0f} s")
        write_summary_csv(rows)
        write_experiment_log(rows, len(dev))

    chosen = best_rows(rows)[PIPELINE_NOISE]
    example = median_plate_example(dev)
    figures = {
        "Kernel-size study (PSNR vs k)": FIGURES / "enh_01_kernel_size_study.png",
        "Plate region after each filter": FIGURES / "enh_02_smoothing_examples.png",
        "Pipeline A before/after": FIGURES / "enh_03_pipeline_a_before_after.png",
        "Point transformations: images and histograms": (
            FIGURES / "enh_04_point_operations.png"
        ),
    }
    plot_kernel_study(rows, figures["Kernel-size study (PSNR vs k)"])
    plot_examples(example, dev.index(example), figures["Plate region after each filter"])
    plot_pipeline_a(example, chosen["filter"], chosen["ksize"],
                    figures["Pipeline A before/after"])

    print("Running point-transformation study ...")
    point_rows = run_point_study(dev)
    write_point_log(point_rows, len(dev))
    plot_point_operations(point_examples(dev),
                          figures["Point transformations: images and histograms"])
    write_results_md(rows, point_rows, len(dev), chosen, figures)
    for row in point_rows:
        print(f"{row['method']:24s} std {row['mean_std']:5.1f}  p05 {row['p05_std']:5.1f}  "
              f"brightness {row['mean_brightness']:5.1f}  entropy {row['mean_entropy']:.2f}")

    for (noise, level), row in best_rows(rows).items():
        print(f"best {noise:11s} {level_label(noise, level):9s}: {row['filter']} "
              f"{row['ksize']}x{row['ksize']}  {row['mean_psnr']:.2f} dB")
    print(f"Chosen for Pipeline A: {chosen['filter']} {chosen['ksize']}x{chosen['ksize']}")
    print("Wrote figures and enhancement_results.md"
          + ("" if args.reuse_summary else ", summary CSV and experiment log rows"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
