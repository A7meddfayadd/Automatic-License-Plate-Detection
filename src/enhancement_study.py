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
    existing: list[dict] = []
    if LOG_CSV.is_file():
        with open(LOG_CSV, newline="", encoding="utf-8") as handle:
            existing = list(csv.DictReader(handle))
    kept = [row for row in existing if not row["run_id"].startswith(RUN_PREFIX)]
    with open(LOG_CSV, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_FIELDS)
        writer.writeheader()
        writer.writerows(kept + new_rows)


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


def write_results_md(rows: list[dict], n_scenes: int, chosen: dict, figures: dict) -> None:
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
        "## 1. Kernel-size study: mean PSNR (dB)",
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
        "## 2. Best filter per noise type and level",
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
        "## 3. Filter chosen for Pipeline A",
        "",
        f"Chosen: **{chosen['filter']} {chosen['ksize']}x{chosen['ksize']}**, the best "
        f"filter at the realistic noise setting {PIPELINE_NOISE[0]} "
        f"{level_label(*PIPELINE_NOISE)} (Week-10 analysis: residual noise sigma about "
        f"13.6 on the raw photos), mean PSNR {chosen['mean_psnr']:.2f} dB.",
        "",
        "## 4. Figures",
        "",
    ]
    lines += [f"- {caption}: `{path.relative_to(data.PROJECT_ROOT).as_posix()}`"
              for caption, path in figures.items()]
    lines += ["", "## 5. Findings", ""] + FINDINGS + [
        "",
        "Per-configuration numbers: `experiments/enhancement_smoothing_dev.csv`; "
        "log rows `W11-ENH-*` in `experiments/experiment_log.csv`.",
        "",
    ]
    RESULTS_MD.write_text("\n".join(lines), encoding="utf-8")


# Written after inspecting the numbers of the run; re-check them if the study
# settings change.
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
    }
    plot_kernel_study(rows, figures["Kernel-size study (PSNR vs k)"])
    plot_examples(example, dev.index(example), figures["Plate region after each filter"])
    plot_pipeline_a(example, chosen["filter"], chosen["ksize"],
                    figures["Pipeline A before/after"])
    write_results_md(rows, len(dev), chosen, figures)

    for (noise, level), row in best_rows(rows).items():
        print(f"best {noise:11s} {level_label(noise, level):9s}: {row['filter']} "
              f"{row['ksize']}x{row['ksize']}  {row['mean_psnr']:.2f} dB")
    print(f"Chosen for Pipeline A: {chosen['filter']} {chosen['ksize']}x{chosen['ksize']}")
    print("Wrote figures and enhancement_results.md"
          + ("" if args.reuse_summary else ", summary CSV and experiment log rows"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
