"""Restoration study: PSNR per noise type, level and filter (development split).

Run with ``python -m src.restoration_study``.

Questions: which restoration filter suits which noise, how does the cutoff D0
act on the frequency-domain filters, and does a frequency-domain low-pass beat
the equivalent spatial filter?

Every development scene is converted to grayscale and degraded with
``src.data.degrade_image`` (seed = 42 + scene index, the same noisy pixels as the
enhancement study). Each noisy copy is restored by every filter and compared
with the clean image by MSE and PSNR from ``src.metrics``. The filters come from
``src.restoration`` and ``src.frequency``; only the filter changes between runs.

Borders: reflect-101 for the spatial filters; the DFT treats the image as
periodic, so the frequency filters mix opposite borders.

Equivalent filters: a spatial Gaussian with standard deviation ``s`` equals a
frequency Gaussian with ``D0 = N / (2 pi s)``. The 3x3 Gaussian (s = 0.8) on an
image 400 pixels wide is D0 = 80.

Outputs (under ``experiments/``): ``restoration_study_dev.csv``,
``restoration_results.md``, ``W12-REST-*`` rows in ``experiment_log.csv`` and the
figures ``rest_01_psnr.png``, ``rest_02_cutoff.png``, ``rest_03_spectra.png``.
"""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import data, enhancement, enhancement_study, frequency, metrics, restoration

SEED = 42
AUTHOR = "haneen (run and study; filters by judy)"
EXPERIMENTS = data.PROJECT_ROOT / "experiments"
FIGURES = EXPERIMENTS / "figures"
SUMMARY_CSV = EXPERIMENTS / "restoration_study_dev.csv"
RESULTS_MD = EXPERIMENTS / "restoration_results.md"
RUN_PREFIX = "W12-REST-"
CONDITIONS = (
    ("gaussian", 10.0),
    ("gaussian", 20.0),
    ("gaussian", 30.0),
    ("salt_pepper", 0.02),
    ("salt_pepper", 0.05),
    ("salt_pepper", 0.10),
    ("speckle", 0.10),
    ("speckle", 0.20),
    ("poisson", 1.0),
)
NOISE_CODES = {"gaussian": "G", "salt_pepper": "SP", "speckle": "SK", "poisson": "P"}
SPATIAL = {
    "mean 3x3": lambda img: restoration.mean_filter(img, 3),
    "gaussian 3x3": lambda img: enhancement.gaussian_filter(img, 3),
    "median 3x3": lambda img: restoration.median_filter(img, 3),
    "max 3x3": lambda img: restoration.max_filter(img, 3),
    "min 3x3": lambda img: restoration.min_filter(img, 3),
    "midpoint 3x3": lambda img: restoration.midpoint_filter(img, 3),
    "alpha-trimmed 3x3 d=2": lambda img: restoration.alpha_trimmed_mean_filter(img, 3, 2),
}
FREQUENCY_KINDS = ("ideal", "butterworth", "gaussian")
CUTOFFS = (20.0, 40.0, 80.0, 120.0)
BUTTERWORTH_ORDER = 2


def condition_label(noise: str, level: float) -> str:
    """Short text such as ``gaussian 20``, ``salt-pepper 5%`` or ``speckle 0.1``."""
    if noise == "salt_pepper":
        return f"salt-pepper {level:.0%}"
    return f"{noise} {level:g}"


def frequency_name(kind: str, cutoff: float) -> str:
    """Name of a frequency-domain filter in every table."""
    return f"{kind} LPF D0={cutoff:g}"


def filter_names() -> list[str]:
    """Every filter in table order: spatial first, then frequency domain."""
    return list(SPATIAL) + [frequency_name(k, d) for k in FREQUENCY_KINDS for d in CUTOFFS]


def apply_filter(name: str, image: np.ndarray) -> np.ndarray:
    """Restore ``image`` with the filter called ``name``."""
    if name in SPATIAL:
        return SPATIAL[name](image)
    kind, cutoff = name.split(" LPF D0=")
    return frequency.apply_frequency_filter(image, kind, float(cutoff), BUTTERWORTH_ORDER)


def score_scene(task: tuple[int, data.Sample]) -> list[tuple]:
    """MSE, PSNR and time of every filter under every condition for one scene."""
    index, sample = task
    clean = data.load_image(sample.image_path, color=False)
    rows = []
    for noise, level in CONDITIONS:
        noisy = data.degrade_image(clean, noise, level, seed=SEED + index)
        rows.append((noise, level, "none", metrics.mse(clean, noisy),
                     metrics.psnr(clean, noisy), 0.0))
        for name in filter_names():
            begin = time.perf_counter()
            restored = apply_filter(name, noisy)
            elapsed = (time.perf_counter() - begin) * 1000.0
            rows.append((noise, level, name, metrics.mse(clean, restored),
                         metrics.psnr(clean, restored), elapsed))
    return rows


def run_study(samples: list[data.Sample], workers: int) -> list[dict]:
    """Mean over the scenes of MSE, PSNR and time, one row per condition and filter."""
    scores: dict[tuple, list[tuple]] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for rows in pool.map(score_scene, enumerate(samples), chunksize=4):
            for noise, level, name, mse, psnr, elapsed in rows:
                scores.setdefault((noise, level, name), []).append((mse, psnr, elapsed))
    summary = []
    for (noise, level, name), values in scores.items():
        array = np.asarray(values, dtype=np.float64)
        noisy = np.asarray(scores[(noise, level, "none")], dtype=np.float64)
        summary.append({
            "noise": noise,
            "level": level,
            "domain": "none" if name == "none"
            else "spatial" if name in SPATIAL else "frequency",
            "filter": name,
            "n_images": len(array),
            "mean_mse": float(array[:, 0].mean()),
            "mean_psnr": float(array[:, 1].mean()),
            "std_psnr": float(array[:, 1].std()),
            "gain_db": float(array[:, 1].mean() - noisy[:, 1].mean()),
            "ms_per_image": float(array[:, 2].mean()),
        })
    return summary


def write_summary_csv(rows: list[dict]) -> None:
    """One row per condition and filter."""
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.4f}" if isinstance(value, float) else value
                             for key, value in row.items()})


def write_experiment_log(rows: list[dict]) -> None:
    """One log row per condition and filter, metric = mean PSNR."""
    date = datetime.now().astimezone().isoformat(timespec="seconds")
    log_rows = []
    for row in rows:
        if row["filter"] == "none":
            continue
        slug = row["filter"].upper().replace(" LPF ", "-").replace(" ", "-")
        noise = NOISE_CODES[row["noise"]]
        level = row["level"] * (100 if noise in ("SP", "SK") else 1)
        log_rows.append({
            "run_id": f"{RUN_PREFIX}{noise}{level:02.0f}-{slug}",
            "date": date,
            "author": AUTHOR,
            "pipeline": "restoration only",
            "stage": "restoration",
            "method": row["filter"],
            "parameters": f"noise={row['noise']}; level={row['level']:g}; "
                          f"domain={row['domain']}",
            "seed": SEED,
            "processing_time_s": f"{row['ms_per_image'] * row['n_images'] / 1000:.3f}",
            "metric_name": "mean_psnr_db_dev",
            "metric_value": f"{row['mean_psnr']:.4f}",
            "notes": f"dev split; {row['n_images']} unique scenes; "
                     f"MSE {row['mean_mse']:.1f}; gain {row['gain_db']:+.2f} dB",
        })
    enhancement_study.upsert_log(log_rows)


def lookup(rows: list[dict]) -> dict[tuple, dict]:
    """Rows by ``(noise, level, filter)``."""
    return {(r["noise"], r["level"], r["filter"]): r for r in rows}


def plot_psnr(rows: list[dict]) -> None:
    """PSNR of every spatial filter and the best cutoff of each frequency filter."""
    find = lookup(rows)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), sharey=True)
    for axis, noise in zip(axes, ("gaussian", "salt_pepper")):
        levels = [level for kind, level in CONDITIONS if kind == noise]
        names = ["none", *SPATIAL, *(frequency_name(k, 80.0) for k in FREQUENCY_KINDS)]
        width = 0.8 / len(names)
        for offset, name in enumerate(names):
            xs = np.arange(len(levels)) + (offset - (len(names) - 1) / 2) * width
            axis.bar(xs, [find[(noise, lv, name)]["mean_psnr"] for lv in levels], width,
                     label="noisy input" if name == "none" else name,
                     color=plt.cm.tab20(offset))
        axis.set_xticks(np.arange(len(levels)), [condition_label(noise, v) for v in levels])
        axis.set_title(f"{noise.replace('_', '-and-')} noise")
        axis.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("mean PSNR (dB), 209 dev scenes")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=8)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(FIGURES / "rest_01_psnr.png", dpi=120)
    plt.close(fig)


def plot_cutoff(rows: list[dict]) -> None:
    """PSNR against D0 for each frequency filter, with the best spatial filter."""
    find = lookup(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, (noise, level, spatial) in zip(
        axes, (("gaussian", 20.0, "gaussian 3x3"), ("salt_pepper", 0.05, "median 3x3"))
    ):
        for kind, marker in zip(FREQUENCY_KINDS, "o^s"):
            values = [find[(noise, level, frequency_name(kind, d))]["mean_psnr"]
                      for d in CUTOFFS]
            axis.plot(CUTOFFS, values, f"{marker}-", label=f"{kind} low-pass")
        axis.axhline(find[(noise, level, spatial)]["mean_psnr"], color="black",
                     linestyle="--", label=f"spatial {spatial}")
        axis.axhline(find[(noise, level, "none")]["mean_psnr"], color="gray",
                     linestyle=":", label="noisy input")
        axis.set_title(condition_label(noise, level))
        axis.set_xlabel("cutoff D0 (frequency samples)")
        axis.set_xticks(CUTOFFS)
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("mean PSNR (dB)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "rest_02_cutoff.png", dpi=120)
    plt.close(fig)


def plot_spectra(sample: data.Sample, cutoff: float = 40.0) -> None:
    """Spectrum before and after each low-pass filter, and the plate region (ringing)."""
    gray = data.load_image(sample.image_path, color=False)
    spectrum = frequency.centered_dft_2d(gray)
    makers = {
        "ideal": lambda: frequency.ideal_lowpass_filter(gray.shape, cutoff),
        "butterworth": lambda: frequency.butterworth_lowpass_filter(
            gray.shape, cutoff, BUTTERWORTH_ORDER),
        "gaussian": lambda: frequency.gaussian_lowpass_filter(gray.shape, cutoff),
    }
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.4))
    top = np.log1p(np.abs(spectrum)).max()
    panels = [("input", gray, spectrum)]
    for kind, maker in makers.items():
        filtered = spectrum * maker()
        panels.append((f"{kind} low-pass, D0={cutoff:g}",
                       frequency.inverse_centered_dft_2d(filtered), filtered))
    for column, (title, image, spec) in enumerate(panels):
        axes[0][column].imshow(np.log1p(np.abs(spec)), cmap="magma", vmin=0, vmax=top)
        axes[0][column].set_title(f"{title}: log |F|", fontsize=10)
        axes[1][column].imshow(enhancement_study.plate_crop(sample, image), cmap="gray",
                               vmin=0, vmax=255)
        axes[1][column].set_title("plate region", fontsize=10)
        axes[0][column].axis("off")
        axes[1][column].axis("off")
    fig.suptitle(f"Centred spectrum before and after filtering, {sample.name} (dev)")
    fig.tight_layout()
    fig.savefig(FIGURES / "rest_03_spectra.png", dpi=120)
    plt.close(fig)


def write_results_md(rows: list[dict], n_scenes: int) -> None:
    """PSNR and MSE tables, best filter per condition and the domain comparison."""
    find = lookup(rows)
    labels = [condition_label(n, v) for n, v in CONDITIONS]
    lines = [
        "# Week 12 - restoration and frequency-domain study (development split)",
        "",
        f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}  ",
        f"Development scenes: {n_scenes}; test split not read.  ",
        "Command: `python -m src.restoration_study`  ",
        "Metric: PSNR (dB) and MSE between the clean and the restored image "
        "(`src.metrics`), mean over the scenes.",
    ]
    tables = (("mean_psnr", "Mean PSNR (dB)", 2), ("mean_mse", "Mean MSE", 0))
    for key, title, digits in tables:
        lines += ["", f"## {title}", "", "| Filter | " + " | ".join(labels) + " |",
                  "|---|" + "---:|" * len(labels)]
        for name in ["none", *filter_names()]:
            cells = [f"{find[(n, v, name)][key]:.{digits}f}" for n, v in CONDITIONS]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "## Best filter per condition", "",
              "| Noise | Best spatial | PSNR | Best frequency | PSNR | Spatial advantage |",
              "|---|---|---:|---|---:|---:|"]
    for (noise, level), label in zip(CONDITIONS, labels):
        group = [r for r in rows if (r["noise"], r["level"]) == (noise, level)]
        best = {d: max((r for r in group if r["domain"] == d), key=lambda r: r["mean_psnr"])
                for d in ("spatial", "frequency")}
        gap = best["spatial"]["mean_psnr"] - best["frequency"]["mean_psnr"]
        lines.append(f"| {label} | {best['spatial']['filter']} | "
                     f"{best['spatial']['mean_psnr']:.2f} | {best['frequency']['filter']} | "
                     f"{best['frequency']['mean_psnr']:.2f} | {gap:+.2f} dB |")
    lines += ["", "![PSNR](figures/rest_01_psnr.png)", "",
              "![Cutoff](figures/rest_02_cutoff.png)", "",
              "![Spectra](figures/rest_03_spectra.png)", ""]
    RESULTS_MD.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Run the study on the development split and write every output."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=6, help="parallel processes")
    args = parser.parse_args(argv)
    samples = data.discover_samples()
    split = data.ensure_split(samples, seed=SEED)
    dev = data.get_split_samples("dev", samples=samples, split=split)
    print(f"Restoring {len(dev)} development scenes, {len(filter_names())} filters ...")
    rows = run_study(dev, args.workers)
    FIGURES.mkdir(parents=True, exist_ok=True)
    write_summary_csv(rows)
    write_experiment_log(rows)
    plot_psnr(rows)
    plot_cutoff(rows)
    plot_spectra(enhancement_study.median_plate_example(dev))
    write_results_md(rows, len(dev))
    print(f"Wrote {SUMMARY_CSV.name}, {RESULTS_MD.name}, figures and log rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
