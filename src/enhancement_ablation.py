"""Ablation: plate IoU with and without the enhancement stage (development split).

Run with ``python -m src.enhancement_ablation``.

Question: does putting an enhancement step in front of a localization pipeline
change the plate IoU?  Every development scene is converted to grayscale,
optionally degraded with ``src.data.degrade_image`` (seed = 42 + scene index,
the same images as the smoothing study), passed through one enhancement variant
and then through each pipeline.  Only the enhancement variant changes between
runs (one factor at a time); the pipelines keep their configured settings.

Pipelines: the two Week-10 baselines from ``src.pipeline`` with the settings in
``configs/baselines.yaml``, the Week-11 proxy of Pipeline A, ``pipeline_a`` /
``pipeline_b`` / ``pipeline_c`` and the final pipeline with ``configs/final.yaml``.
Each is scored on its first box.  The test split is never read.

Outputs (all under ``experiments/``):
    * ``enhancement_ablation_dev.csv``      one row per pipeline x condition x variant
    * ``enhancement_ablation_results.md``   tables and the IoU change against no enhancement
    * ``experiment_log.csv``                one ``W11-ENH-ABL-*`` row per run (upserted)
    * ``figures/enh_05_ablation_iou.png``   mean IoU per variant and condition
    * ``figures/enh_06_sharpening.png``     plate, histogram and |gx| per sharpening
"""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

import cv2

from . import (
    data, enhancement, enhancement_study, metrics, morphology_study, pipeline, run_pipeline,
)

SEED = 42
HIT_IOU = 0.5
AUTHOR = "haneen (Enhancement Engineer)"
CONFIG_PATH = data.PROJECT_ROOT / "configs" / "baselines.yaml"
EXPERIMENTS = data.PROJECT_ROOT / "experiments"
SUMMARY_CSV = EXPERIMENTS / "enhancement_ablation_dev.csv"
RESULTS_MD = EXPERIMENTS / "enhancement_ablation_results.md"
LOG_CSV = EXPERIMENTS / "experiment_log.csv"
FIGURE = EXPERIMENTS / "figures" / "enh_05_ablation_iou.png"
SHARPEN_FIGURE = EXPERIMENTS / "figures" / "enh_06_sharpening.png"
RUN_PREFIX = "W11-ENH-ABL-"
EXTRA_PIPELINES = ("pipeline_a", "pipeline_b", "pipeline_c")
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

# Enhancement variants: each takes and returns a uint8 grayscale image.
# "none" is the reference; the others are the choices made in the
# enhancement study (Gaussian 3x3 for Pipeline A, median 3x3 for impulse
# noise, contrast stretching as the preferred point transformation) and the two
# sharpening filters with their default strength, alone and after smoothing.
VARIANTS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "none": lambda gray: gray,
    "gaussian 3x3": lambda gray: enhancement.gaussian_filter(gray, 3),
    "median 3x3": lambda gray: enhancement.median_filter(gray, 3),
    "contrast stretch": enhancement.contrast_stretch,
    "stretch + gaussian 3x3": lambda gray: enhancement.gaussian_filter(
        enhancement.contrast_stretch(gray), 3
    ),
    "histogram equalization": enhancement.histogram_equalization,
    "laplacian sharpen": enhancement.laplacian_sharpen,
    "gradient sharpen": enhancement.gradient_sharpen,
    "gaussian 3x3 + laplacian": lambda gray: enhancement.laplacian_sharpen(
        enhancement.gaussian_filter(gray, 3)
    ),
}
VARIANT_SLUGS = {
    "none": "NONE",
    "gaussian 3x3": "GAUSS3",
    "median 3x3": "MEDIAN3",
    "contrast stretch": "STRETCH",
    "stretch + gaussian 3x3": "STRETCH-GAUSS3",
    "histogram equalization": "HISTEQ",
    "laplacian sharpen": "LAPLACE",
    "gradient sharpen": "GRADIENT",
    "gaussian 3x3 + laplacian": "GAUSS3-LAPLACE",
}
SHARPEN_VARIANTS = (
    "none", "laplacian sharpen", "gradient sharpen", "gaussian 3x3 + laplacian"
)
# (label, noise type, level): clean images plus one middle level of each noise.
CONDITIONS = (
    ("clean", None, None),
    ("gaussian sigma=20", "gaussian", 20.0),
    ("salt-and-pepper 5%", "salt_pepper", 0.05),
)
CONDITION_SLUGS = {"clean": "CLEAN", "gaussian sigma=20": "G20",
                   "salt-and-pepper 5%": "SP05"}


def proxy_pipeline_a(gray: np.ndarray, **config) -> tuple[int, int, int, int] | None:
    """Proxy Pipeline A until the real one is merged: edges -> morphology -> box.

    |Sobel gx| scaled to 0-255 and Otsu-thresholded (the stand-in edge mask of
    ``src.morphology_study`` **without** its own Gaussian smoothing, so that the
    enhancement variant under test is the only smoothing), then the morphology
    stage with the configuration chosen in the morphology study.  Returns the
    selected box itself, like ``morphology.select_plate``.
    """
    gx, _ = enhancement.sobel_gradients(gray)
    magnitude = np.abs(gx)
    peak = magnitude.max()
    if peak <= 0:
        return None
    scaled = (magnitude / peak * 255.0).astype(np.uint8)
    _, mask = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return morphology_study.localize_mask(mask, config)["box"]


def load_targets(config_path: Path = CONFIG_PATH) -> list[tuple[str, Callable, dict]]:
    """Return ``(name, runner, settings)`` for every pipeline to evaluate."""
    with open(config_path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    trivial = dict(config["baselines"]["trivial"])
    simple = dict(config["baselines"]["simple"])
    simple["kernel_size"] = simple.pop("opening_kernel", 3)
    targets = [
        ("trivial", pipeline.trivial_threshold, trivial),
        ("simple", pipeline.simple_otsu_opening, simple),
        ("proxy_a", proxy_pipeline_a, morphology_study.load_chosen_config()),
    ]
    for name in EXTRA_PIPELINES:
        runner = getattr(pipeline, name, None)
        if callable(runner):
            targets.append((name, runner, {}))
    targets.append(("final", pipeline.pipeline_final, run_pipeline.load_settings()))
    return targets


def predicted_box(result) -> tuple[float, float, float, float] | None:
    """Single predicted plate box from any pipeline output.

    Accepts the same shapes as ``src.evaluate.boxes_from_result``: an object with
    ``bbox`` (the baselines), an object with ``boxes`` (first box is used), or the
    box itself as a 4-tuple / ``(N, 4)`` array (e.g. ``morphology.select_plate``).
    ``None`` or an empty result means no prediction.
    """
    if result is None:
        return None
    if hasattr(result, "bbox"):
        return None if result.bbox is None else tuple(result.bbox[:4])
    if hasattr(result, "boxes"):
        result = result.boxes
    try:
        boxes = np.asarray(result, dtype=np.float64).reshape(-1, 4)
    except (TypeError, ValueError):
        return None
    return tuple(boxes[0]) if len(boxes) else None


def score_image(
    gray: np.ndarray,
    boxes: np.ndarray,
    runner: Callable,
    settings: dict,
) -> float:
    """Run one pipeline on one (already enhanced) image; return the best box IoU."""
    result = runner(gray, **settings)
    best_iou, _ = metrics.best_box_iou(predicted_box(result), boxes)
    return best_iou


def ablate_scene(task: tuple[int, data.Sample], targets: list[tuple[str, Callable, dict]],
                 variants: tuple[str, ...]) -> tuple[dict, dict]:
    """IoU per (pipeline, condition, variant) and enhancement time on one scene."""
    index, sample = task
    clean = data.load_image(sample.image_path, color=False)
    ious, seconds = {}, {}
    for label, noise, level in CONDITIONS:
        if noise is None:
            source = clean
        else:
            source = data.degrade_image(clean, noise, level, seed=SEED + index)
        for variant in variants:
            begin = time.perf_counter()
            enhanced = VARIANTS[variant](source)
            seconds[(label, variant)] = time.perf_counter() - begin
            for name, runner, settings in targets:
                ious[(name, label, variant)] = score_image(
                    enhanced, sample.boxes, runner, settings)
    return ious, seconds


def run_ablation(
    samples: list[data.Sample],
    targets: list[tuple[str, Callable, dict]],
    workers: int = 1,
) -> list[dict]:
    """Score every pipeline x condition x variant on every scene.

    The enhanced image is computed once per (scene, condition, variant) and
    shared by all pipelines, so every pipeline sees exactly the same pixels.
    """
    ious: dict[tuple, list[float]] = {}
    enhance_s: dict[tuple, list[float]] = {}
    work = partial(ablate_scene, targets=targets, variants=tuple(VARIANTS))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for count, (scores, seconds) in enumerate(pool.map(work, enumerate(samples)), 1):
            for key, value in scores.items():
                ious.setdefault(key, []).append(value)
            for key, value in seconds.items():
                enhance_s.setdefault(key, []).append(value)
            if count % 50 == 0:
                print(f"  {count}/{len(samples)} scenes done", flush=True)

    rows = []
    for (name, label, variant), values in ious.items():
        values_np = np.asarray(values, dtype=np.float64)
        reference = np.asarray(ious[(name, label, "none")], dtype=np.float64)
        rows.append(
            {
                "pipeline": name,
                "condition": label,
                "variant": variant,
                "n_images": len(values_np),
                "mean_iou": float(values_np.mean()),
                "median_iou": float(np.median(values_np)),
                "hit_rate": float(np.mean(values_np >= HIT_IOU)),
                "delta_mean_iou": float(values_np.mean() - reference.mean()),
                "improved": int(np.sum(values_np > reference + 1e-9)),
                "worsened": int(np.sum(values_np < reference - 1e-9)),
                "enhance_ms": float(np.mean(enhance_s[(label, variant)]) * 1000.0),
            }
        )
    return rows


def write_summary_csv(rows: list[dict]) -> None:
    """One row per pipeline x condition x variant."""
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {key: f"{value:.4f}" if isinstance(value, float) else value
                 for key, value in row.items()}
            )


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


def write_experiment_log(rows: list[dict]) -> None:
    """One log row per pipeline x condition x variant, metric = mean IoU."""
    date = datetime.now().astimezone().isoformat(timespec="seconds")
    new_rows = []
    for row in rows:
        run_id = (
            f"{RUN_PREFIX}{row['pipeline'].upper()}-"
            f"{CONDITION_SLUGS[row['condition']]}-{VARIANT_SLUGS[row['variant']]}"
        )
        new_rows.append(
            {
                "run_id": run_id,
                "date": date,
                "author": AUTHOR,
                "pipeline": row["pipeline"],
                "stage": "enhancement_ablation",
                "method": row["variant"],
                "parameters": f"input={row['condition']}; enhancement before pipeline",
                "seed": SEED,
                "processing_time_s": f"{row['enhance_ms'] * row['n_images'] / 1000:.3f}",
                "metric_name": "mean_box_iou",
                "metric_value": f"{row['mean_iou']:.4f}",
                "notes": (
                    f"dev split; {row['n_images']} unique scenes; "
                    f"hit@{HIT_IOU}={row['hit_rate']:.3f}; "
                    f"delta vs none={row['delta_mean_iou']:+.4f}; "
                    f"improved {row['improved']}, worsened {row['worsened']}"
                ),
            }
        )
    upsert_log(new_rows)


def plot_ablation(rows: list[dict], path: Path) -> None:
    """Grouped bars: mean IoU per variant and condition, one panel per pipeline."""
    names = list(dict.fromkeys(row["pipeline"] for row in rows))
    labels = [label for label, _, _ in CONDITIONS]
    variants = list(VARIANTS)
    width = 0.8 / len(variants)
    columns = min(3, len(names))
    count = -(-len(names) // columns)
    fig, axes = plt.subplots(count, columns, figsize=(6.5 * columns, 3.6 * count + 0.6),
                             squeeze=False)
    for axis in axes.ravel()[len(names):]:
        axis.axis("off")
    for axis, name in zip(axes.ravel(), names):
        lookup = {(r["condition"], r["variant"]): r["mean_iou"]
                  for r in rows if r["pipeline"] == name}
        for offset, variant in enumerate(variants):
            xs = np.arange(len(labels)) + (offset - (len(variants) - 1) / 2) * width
            axis.bar(xs, [lookup[(label, variant)] for label in labels], width,
                     label=variant)
        axis.set_xticks(np.arange(len(labels)), labels)
        axis.set_title(f"{name}: mean IoU after each enhancement variant")
        axis.set_ylabel("mean box IoU (dev)")
        axis.grid(axis="y", alpha=0.3)
    handles, names_legend = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names_legend, loc="lower center", ncol=len(variants), fontsize=9)
    fig.tight_layout(rect=(0, 0.2 / count * 0.35, 1, 1))
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_sharpening(sample: data.Sample, path: Path) -> None:
    """Plate crop, whole-image histogram and |gx| crop for each sharpening variant.

    The last row is what the gradient stage of the pipeline receives; all its
    panels share one scale so that the edge strength can be compared.  The
    histograms share one scale too; it is set by levels 1-254, and the pixels
    clipped at 0 or 255 are given as a percentage in the panel title.
    """
    gray = data.load_image(sample.image_path, color=False)
    images = {name: VARIANTS[name](gray) for name in SHARPEN_VARIANTS}
    edges = {
        name: np.abs(enhancement.sobel_gradients(image)[0])
        for name, image in images.items()
    }
    top = max(edge.max() for edge in edges.values())
    counts = {name: enhancement.histogram(image) for name, image in images.items()}
    tallest = max(count[1:-1].max() for count in counts.values())
    figure, axes = plt.subplots(
        3, len(images), figsize=(4 * len(images), 7.5), squeeze=False
    )
    for column, (name, image) in enumerate(images.items()):
        title = "original" if name == "none" else name
        crop = enhancement_study.plate_crop(sample, image)
        axes[0][column].imshow(crop, cmap="gray", vmin=0, vmax=255)
        axes[0][column].set_title(title)
        clipped = (counts[name][0] + counts[name][-1]) / image.size
        axes[1][column].bar(np.arange(256), counts[name], width=1.0)
        axes[1][column].set_ylim(0, 1.1 * tallest)
        axes[1][column].set_title(
            f"std {image.std():.1f}, at 0 or 255: {clipped:.1%}", fontsize=10
        )
        axes[1][column].set_xlabel("gray level")
        edge_crop = enhancement_study.plate_crop(sample, edges[name])
        axes[2][column].imshow(edge_crop, cmap="magma", vmin=0, vmax=top)
        axes[2][column].set_title(
            f"|Sobel gx|, image mean {edges[name].mean():.1f}", fontsize=10
        )
        axes[0][column].axis("off")
        axes[2][column].axis("off")
    axes[1][0].set_ylabel("pixels")
    figure.suptitle(f"Sharpening on {sample.name} (dev): plate, histogram, |gx|")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def write_results_md(rows: list[dict], n_scenes: int) -> None:
    """Tables per pipeline and an automatic summary of the IoU change."""
    names = list(dict.fromkeys(row["pipeline"] for row in rows))
    labels = [label for label, _, _ in CONDITIONS]
    find = {(r["pipeline"], r["condition"], r["variant"]): r for r in rows}
    lines = [
        "# Week 11 - enhancement ablation (development split)",
        "",
        f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}  ",
        f"Development scenes: {n_scenes}; test split not read.  ",
        f"Metric: box IoU of the predicted plate against the best reference box; "
        f"hit rate at IoU >= {HIT_IOU}.  ",
        "Command: `python -m src.enhancement_ablation`",
        "",
        "Each cell is mean IoU (hit rate); the change against no enhancement is in "
        "brackets. Only the enhancement variant changes inside a column.",
        "",
    ]
    for name in names:
        lines += [f"## Pipeline: {name}", "",
                  "| Variant | " + " | ".join(labels) + " |",
                  "|---|" + "---:|" * len(labels)]
        for variant in VARIANTS:
            cells = []
            for label in labels:
                row = find[(name, label, variant)]
                cell = f"{row['mean_iou']:.4f} ({row['hit_rate']:.3f})"
                if variant != "none":
                    cell += f" [{row['delta_mean_iou']:+.4f}]"
                cells.append(cell)
            lines.append(f"| {variant} | " + " | ".join(cells) + " |")
        lines.append("")

    lines += ["## Summary", ""]
    for name in names:
        for label in labels:
            best = max((find[(name, label, v)] for v in VARIANTS if v != "none"),
                       key=lambda r: r["mean_iou"])
            base = find[(name, label, "none")]
            lines.append(
                f"- {name}, {label}: without enhancement {base['mean_iou']:.4f}; "
                f"best variant {best['variant']} {best['mean_iou']:.4f} "
                f"({best['delta_mean_iou']:+.4f}; {best['improved']} images better, "
                f"{best['worsened']} worse)."
            )
    lines += [
        "",
        "## Notes",
        "",
        "- Mean enhancement time per image (ms): "
        + ", ".join(
            f"{v} {find[(names[0], labels[0], v)]['enhance_ms']:.1f}"
            for v in VARIANTS if v != "none"
        )
        + ".",
        "- The Week-10 baselines threshold raw intensity and keep the largest "
        "component, so they mostly select road, sky or car body; their IoU stays "
        "near 0.05 and is a weak test of enhancement.",
        "- `proxy_a` is the Week-11 stand-in for Pipeline A: |Sobel gx| -> Otsu -> "
        "morphology, no smoothing of its own.",
        "- Pipelines A, B and C return several boxes; here, as everywhere, the first "
        "one is scored. Pipelines B, C and `final` contain a Gaussian 3x3 filter, so a "
        "variant is applied in addition to it.",
        "- Sharpening uses the default strengths: Laplacian `g = f - lap(f)`, gradient "
        "`g = f + 0.25 |grad f|`.",
        "",
        "![Ablation](figures/enh_05_ablation_iou.png)",
        "",
        "![Sharpening](figures/enh_06_sharpening.png)",
        "",
    ]
    RESULTS_MD.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Run the with/without-enhancement ablation on the dev split and write outputs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=6, help="parallel processes")
    args = parser.parse_args(argv)

    samples = data.discover_samples()
    split = data.ensure_split(samples, seed=SEED)
    dev = data.get_split_samples("dev", samples=samples, split=split)
    targets = load_targets()
    print(f"Pipelines: {', '.join(name for name, _, _ in targets)}")
    print(f"Running enhancement ablation on {len(dev)} development scenes ...")
    begin = time.perf_counter()
    rows = run_ablation(dev, targets, args.workers)
    print(f"Ablation finished in {time.perf_counter() - begin:.0f} s")

    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    write_summary_csv(rows)
    write_experiment_log(rows)
    plot_ablation(rows, FIGURE)
    plot_sharpening(enhancement_study.median_plate_example(dev), SHARPEN_FIGURE)
    write_results_md(rows, len(dev))
    print(f"Wrote {SUMMARY_CSV.name}, {RESULTS_MD.name}, {FIGURE.name}, "
          f"{SHARPEN_FIGURE.name} and log rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
