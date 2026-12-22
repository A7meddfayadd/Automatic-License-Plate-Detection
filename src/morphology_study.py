"""Week 11 morphology experiment: structuring-element study on the development split.

Run with ``python -m src.morphology_study``.

Question: which closing element (width x height), which opening element and
which maximum box area turn an edge mask into the best plate box?

Edge mask: until the segmentation stage (``src/segmentation.py``, Segmentation
Engineer) is merged, a **temporary stand-in** is used: Gaussian 3x3 (the
Pipeline A enhancement choice), horizontal Sobel ``|gx|`` (plate characters
give strong vertical edges) and an Otsu threshold.  Only this function changes
when the real mask is available; the study and its outputs stay the same.

Design: one factor at a time.  Start from closing 15x3, opening 3x3 and
maximum area 20000 px; sweep closing width, then closing height, then opening
size, then maximum area, each time keeping the best value found so far.
Metric: box IoU of the selected plate against the best reference box (mean
and hit rate at IoU >= 0.5).  The test split is never read.

Outputs (all under ``experiments/``):
    * ``morphology_study_dev.csv``    one row per configuration
    * ``morphology_results.md``       tables, chosen configuration, findings
    * ``experiment_log.csv``          one ``W11-MORPH-*`` row per configuration (upserted)
    * ``figures/morph_01_element_study.png``  IoU against each factor
    * ``figures/morph_02_stages.png``         every stage on two dev images
"""

from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import data, enhancement, metrics, morphology

SEED = 42
HIT_IOU = 0.5
AUTHOR = "habiba (Morphology & Evaluation Engineer)"
EXPERIMENTS = data.PROJECT_ROOT / "experiments"
FIGURES = EXPERIMENTS / "figures"
SUMMARY_CSV = EXPERIMENTS / "morphology_study_dev.csv"
RESULTS_MD = EXPERIMENTS / "morphology_results.md"
LOG_CSV = EXPERIMENTS / "experiment_log.csv"
RUN_PREFIX = "W11-MORPH-"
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

# Starting point and the values tried for each factor (one at a time).
DEFAULT_CONFIG = {"close_w": 15, "close_h": 3, "open_k": 3, "max_area": 20000}
FACTORS = (
    ("close_w", (5, 9, 15, 21, 27)),
    ("close_h", (1, 3, 5)),
    ("open_k", (0, 3, 5)),  # 0 = no opening
    ("max_area", (10000, 20000, 40000, 0)),  # 0 = no limit
)
FACTOR_LABELS = {
    "close_w": "closing width (px)",
    "close_h": "closing height (px)",
    "open_k": "opening size (px, 0 = none)",
    "max_area": "max box area (px, 0 = none)",
}


def stand_in_edge_mask(gray: np.ndarray) -> np.ndarray:
    """TEMPORARY edge mask until the segmentation stage is merged.

    Gaussian 3x3 -> |Sobel gx| scaled to 0-255 -> Otsu threshold.  Returns a
    0/255 ``uint8`` mask of strong vertical edges.
    """
    smoothed = enhancement.gaussian_filter(gray, 3)
    gx, _ = enhancement.sobel_gradients(smoothed)
    magnitude = np.abs(gx)
    peak = magnitude.max()
    if peak <= 0:
        return np.zeros_like(gray)
    scaled = (magnitude / peak * 255.0).astype(np.uint8)
    _, mask = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask


def localize_mask(mask: np.ndarray, config: dict) -> dict:
    """Morphology stage on an edge mask; returns every intermediate image and the box."""
    closed = morphology.closing(mask, morphology.rect_kernel(config["close_w"],
                                                             config["close_h"]))
    cleaned = closed
    if config["open_k"]:
        k = config["open_k"]
        cleaned = morphology.opening(closed, morphology.rect_kernel(k, k))
    boxes = morphology.candidate_boxes(cleaned, max_area=config["max_area"] or None)
    return {
        "edges": mask,
        "closed": closed,
        "cleaned": cleaned,
        "candidates": boxes,
        "box": boxes[0] if boxes else None,
    }


def localize(gray: np.ndarray, config: dict | None = None) -> dict:
    """Full stand-in Pipeline: gray -> edge mask -> morphology -> plate box."""
    stages = localize_mask(stand_in_edge_mask(gray), config or DEFAULT_CONFIG)
    stages["gray"] = gray
    return stages


def config_label(config: dict) -> str:
    """Short text such as ``close 15x3, open 3x3, max area 20000``."""
    opening = f"open {config['open_k']}x{config['open_k']}" if config["open_k"] else "no open"
    area = f"max area {config['max_area']}" if config["max_area"] else "no max area"
    return f"close {config['close_w']}x{config['close_h']}, {opening}, {area}"


def evaluate_config(masks: list[np.ndarray], samples: list[data.Sample],
                    config: dict) -> dict:
    """Mean IoU, hit rate and time of one configuration over all scenes."""
    ious = []
    begin = time.perf_counter()
    for mask, sample in zip(masks, samples):
        box = localize_mask(mask, config)["box"]
        ious.append(metrics.best_box_iou(box, sample.boxes)[0])
    elapsed = time.perf_counter() - begin
    ious_np = np.asarray(ious, dtype=np.float64)
    return {
        **config,
        "n_images": len(ious_np),
        "mean_iou": float(ious_np.mean()),
        "median_iou": float(np.median(ious_np)),
        "hit_rate": float(np.mean(ious_np >= HIT_IOU)),
        "ms_per_image": elapsed / len(ious_np) * 1000.0,
    }


def run_study(samples: list[data.Sample]) -> tuple[list[dict], dict]:
    """One-factor-at-a-time sweep; returns all rows and the chosen configuration."""
    masks = []
    for sample in samples:
        masks.append(stand_in_edge_mask(data.load_image(sample.image_path, color=False)))
    best = dict(DEFAULT_CONFIG)
    rows: list[dict] = []
    for factor, values in FACTORS:
        factor_rows = []
        for value in values:
            config = {**best, factor: value}
            row = {"factor": factor, **evaluate_config(masks, samples, config)}
            factor_rows.append(row)
            print(f"  {factor}={value}: mean IoU {row['mean_iou']:.4f}, "
                  f"hit {row['hit_rate']:.3f}")
        winner = max(factor_rows, key=lambda r: (r["mean_iou"], r["hit_rate"]))
        best[factor] = winner[factor]
        rows.extend(factor_rows)
    for row in rows:
        row["chosen"] = int(all(row[key] == best[key] for key in DEFAULT_CONFIG))
    return rows, best


def write_summary_csv(rows: list[dict]) -> None:
    """One row per configuration tried."""
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.4f}" if isinstance(value, float) else value
                             for key, value in row.items()})


def load_chosen_config(path: Path = SUMMARY_CSV) -> dict:
    """Chosen configuration from the saved study, or the default if not run yet."""
    if not path.is_file():
        return dict(DEFAULT_CONFIG)
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("chosen") == "1":
                return {key: int(row[key]) for key in DEFAULT_CONFIG}
    return dict(DEFAULT_CONFIG)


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
    """One log row per configuration, metric = mean box IoU."""
    date = datetime.now().astimezone().isoformat(timespec="seconds")
    new_rows = []
    for row in rows:
        run_id = f"{RUN_PREFIX}{row['factor'].upper().replace('_', '')}-{row[row['factor']]}"
        new_rows.append(
            {
                "run_id": run_id,
                "date": date,
                "author": AUTHOR,
                "pipeline": "stand-in A (sobel gx + otsu)",
                "stage": "morphology",
                "method": config_label(row),
                "parameters": f"factor={row['factor']}; aspect 1.5-6; min area 200",
                "seed": SEED,
                "processing_time_s": f"{row['ms_per_image'] * row['n_images'] / 1000:.3f}",
                "metric_name": "mean_box_iou",
                "metric_value": f"{row['mean_iou']:.4f}",
                "notes": (
                    f"dev split; {row['n_images']} unique scenes; "
                    f"hit@{HIT_IOU}={row['hit_rate']:.3f}; "
                    f"{'chosen' if row['chosen'] else 'not chosen'}; "
                    "edge mask is a temporary stand-in for segmentation"
                ),
            }
        )
    upsert_log(new_rows)


def plot_element_study(rows: list[dict], path: Path) -> None:
    """Mean IoU and hit rate against each factor (one panel per factor)."""
    fig, axes = plt.subplots(1, len(FACTORS), figsize=(4.2 * len(FACTORS), 3.6))
    for axis, (factor, _) in zip(axes, FACTORS):
        factor_rows = [r for r in rows if r["factor"] == factor]
        labels = [str(r[factor]) for r in factor_rows]
        xs = np.arange(len(labels))
        axis.plot(xs, [r["mean_iou"] for r in factor_rows], "o-", label="mean IoU")
        axis.plot(xs, [r["hit_rate"] for r in factor_rows], "s--", label="hit@0.5")
        for x, r in zip(xs, factor_rows):
            if r["chosen"] or r[factor] == max(factor_rows,
                                               key=lambda q: q["mean_iou"])[factor]:
                axis.axvline(x, color="gray", alpha=0.25, linewidth=6)
        axis.set_xticks(xs, labels)
        axis.set_xlabel(FACTOR_LABELS[factor])
        axis.set_ylim(0, max(r["hit_rate"] for r in rows) * 1.25)
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("dev score")
    axes[0].legend(fontsize=8)
    fig.suptitle("Morphology study, one factor at a time (shaded = value kept)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def draw_boxes(gray: np.ndarray, truth: np.ndarray, predicted) -> np.ndarray:
    """RGB copy with reference boxes in green and the prediction in red."""
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    for box in truth:
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        cv2.rectangle(rgb, (x1, y1), (x2, y2), (0, 200, 0), 2)
    if predicted is not None:
        x1, y1, x2, y2 = predicted
        cv2.rectangle(rgb, (x1, y1), (x2 - 1, y2 - 1), (230, 0, 0), 2)
    return rgb


def plot_stages(samples: list[data.Sample], config: dict, path: Path) -> None:
    """Gray, edge mask, closing, opening and final box for each sample."""
    titles = ("input (gray)", "edge mask (stand-in)", "after closing",
              "after opening", "box: green = truth, red = ours")
    fig, axes = plt.subplots(len(samples), 5, figsize=(17, 2.7 * len(samples)),
                             squeeze=False)
    for row, sample in zip(axes, samples):
        gray = data.load_image(sample.image_path, color=False)
        stages = localize(gray, config)
        iou = metrics.best_box_iou(stages["box"], sample.boxes)[0]
        images = (gray, stages["edges"], stages["closed"], stages["cleaned"],
                  draw_boxes(gray, sample.boxes, stages["box"]))
        for axis, image, title in zip(row, images, titles):
            axis.imshow(image, cmap=None if image.ndim == 3 else "gray")
            axis.set_title(title, fontsize=9)
            axis.axis("off")
        row[0].set_title(f"{sample.name} (IoU {iou:.2f})", fontsize=9)
    fig.suptitle(f"Stand-in Pipeline A stages, {config_label(config)}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def stage_examples(samples: list[data.Sample], config: dict) -> list[data.Sample]:
    """One success near the median plate size and one failure (largest IoU = 0)."""
    scored = []
    for sample in samples:
        gray = data.load_image(sample.image_path, color=False)
        iou = metrics.best_box_iou(localize(gray, config)["box"], sample.boxes)[0]
        width = float(np.median(sample.boxes[:, 2] - sample.boxes[:, 0])) if len(
            sample.boxes) else 0.0
        scored.append((iou, width, sample))
    good = [s for s in scored if s[0] >= HIT_IOU]
    success = min(good, key=lambda s: (abs(s[1] - 69.0), s[2].name))[2]
    failures = [s for s in scored if s[0] == 0.0 and s[1] > 0]
    failure = max(failures, key=lambda s: (s[1], s[2].name))[2]
    return [success, failure]


def write_results_md(rows: list[dict], best: dict, n_scenes: int) -> None:
    """Tables per factor, chosen configuration and findings."""
    chosen = next(r for r in rows if r["chosen"])
    default = next(r for r in rows
                   if all(r[k] == DEFAULT_CONFIG[k] for k in DEFAULT_CONFIG))
    lines = [
        "# Week 11 - morphology structuring-element study (development split)",
        "",
        f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}  ",
        f"Development scenes: {n_scenes}; test split not read.  ",
        "Command: `python -m src.morphology_study`  ",
        f"Metric: box IoU of the selected plate against the best reference box; "
        f"hit rate at IoU >= {HIT_IOU}.",
        "",
        "**Edge mask is a temporary stand-in** (Gaussian 3x3 -> |Sobel gx| -> Otsu) "
        "until the segmentation stage is merged; re-run this command then.",
        "",
        "Baselines for comparison (Week 10): trivial 0.0579, simple 0.0523 mean IoU.",
        "",
    ]
    for factor, _ in FACTORS:
        lines += [f"## {FACTOR_LABELS[factor]}", "",
                  "| Value | Configuration | Mean IoU | Median IoU | Hit@0.5 | ms/image |",
                  "|---:|---|---:|---:|---:|---:|"]
        for r in (r for r in rows if r["factor"] == factor):
            mark = " **(kept)**" if r[factor] == best[factor] else ""
            lines.append(
                f"| {r[factor]}{mark} | {config_label(r)} | {r['mean_iou']:.4f} | "
                f"{r['median_iou']:.4f} | {r['hit_rate']:.3f} | {r['ms_per_image']:.1f} |"
            )
        lines.append("")
    lines += [
        "## Chosen configuration",
        "",
        f"**{config_label(best)}**: mean IoU {chosen['mean_iou']:.4f}, "
        f"hit rate {chosen['hit_rate']:.3f} (start {default['mean_iou']:.4f} / "
        f"{default['hit_rate']:.3f}).",
        "",
        "## Figures",
        "",
        "![Element study](figures/morph_01_element_study.png)",
        "",
        "![Stages](figures/morph_02_stages.png)",
        "",
        "## Findings",
        "",
        "- The closing element must be wide and short: it joins the characters of a "
        "plate horizontally (gaps of a few pixels) without merging the plate with "
        "the bumper or grille above and below it.",
        "- Too narrow an element leaves the characters as separate blobs that fail the "
        "aspect-ratio test; too wide an element merges the plate with neighbouring "
        "edges (headlights, grille) into a box that is too large.",
        "- A small opening removes isolated edge pixels; a larger one also erodes thin "
        "plates away.",
        "- Limiting the box area rejects large textured regions (trees, grilles) that "
        "otherwise win as the largest candidate.",
        "- All numbers depend on the stand-in edge mask and must be re-measured with "
        "the real segmentation output.",
        "",
    ]
    RESULTS_MD.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Run the structuring-element study on the development split."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)

    samples = data.discover_samples()
    split = data.ensure_split(samples, seed=SEED)
    dev = data.get_split_samples("dev", samples=samples, split=split)
    print(f"Running morphology study on {len(dev)} development scenes ...")
    begin = time.perf_counter()
    rows, best = run_study(dev)
    print(f"Study finished in {time.perf_counter() - begin:.0f} s; chosen: "
          f"{config_label(best)}")

    FIGURES.mkdir(parents=True, exist_ok=True)
    write_summary_csv(rows)
    write_experiment_log(rows)
    plot_element_study(rows, FIGURES / "morph_01_element_study.png")
    plot_stages(stage_examples(dev, best), best, FIGURES / "morph_02_stages.png")
    write_results_md(rows, best, len(dev))
    print(f"Wrote {SUMMARY_CSV.name}, {RESULTS_MD.name}, figures and log rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
