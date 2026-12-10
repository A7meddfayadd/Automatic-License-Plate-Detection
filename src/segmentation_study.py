"""Week-11 segmentation experiments on the frozen development split.

Run: python -m src.segmentation_study
The test split is never accessed. Both studies reuse the same morphology
post-processing settings so that only the segmentation choice changes.
"""
from __future__ import annotations

import csv
import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import cv2

from . import data, metrics, morphology, segmentation

ROOT = data.PROJECT_ROOT
EXP = ROOT / "experiments"
FIG = EXP / "figures"
HIT_IOU = 0.5
SEED = 42
AUTHOR = "malak (Segmentation Engineer)"
# Row keys that are results, not parameters, when a log row is written.
RESULT_KEYS = {"study", "method", "n_images", "mean_iou", "median_iou", "hit_rate",
               "ms_per_image"}


def _evaluate(samples, build_mask):
    """Score one mask builder on ``samples`` with the shared morphology stage.

    ``build_mask(gray)`` returns a 0/255 mask; it is closed (15x3), opened (3x3)
    and the largest plate-shaped candidate box is compared with the ground truth.
    Returns mean / median IoU, hit rate at IoU >= 0.5 and time per image.
    """
    ious = []
    started = time.perf_counter()
    for sample in samples:
        gray = data.load_image(sample.image_path, color=False)
        mask = build_mask(gray)
        # OpenCV performs the already hand-checked morphology operations here
        # to keep a six-variant, full-development-set study practical.
        joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                  np.ones((3, 15), dtype=np.uint8))
        cleaned = cv2.morphologyEx(joined, cv2.MORPH_OPEN,
                                   np.ones((3, 3), dtype=np.uint8))
        boxes = morphology.candidate_boxes(cleaned)
        box = boxes[0] if boxes else None
        ious.append(metrics.best_box_iou(box, sample.boxes)[0])
    elapsed = time.perf_counter() - started
    values = np.asarray(ious, dtype=np.float64)
    return {
        "n_images": int(values.size),
        "mean_iou": float(values.mean()),
        "median_iou": float(np.median(values)),
        "hit_rate": float(np.mean(values >= HIT_IOU)),
        "ms_per_image": float(elapsed * 1000.0 / values.size),
    }


def run_study(samples):
    """Run the detector study (Otsu fixed) and the threshold study (Sobel fixed)."""
    detector_rows = []
    threshold_rows = []

    for detector in ("sobel", "prewitt", "log"):
        settings = {"log_size": 5, "log_sigma": 1.0}
        row = {"study": "detector", "method": detector, **settings}
        row.update(_evaluate(samples, lambda gray, d=detector:
                            segmentation.otsu_threshold(segmentation.edge_map(d, gray))[1]))
        detector_rows.append(row)
        print(f"Detector {detector}: mean IoU={row['mean_iou']:.4f}, "
              f"hit@0.5={row['hit_rate']:.3f}")

    for method in ("global", "otsu", "adaptive"):
        def build(gray, selected=method):
            """Sobel edge-strength image thresholded with the ``selected`` method."""
            edges = segmentation.edge_map("sobel", gray)
            if selected == "global":
                return segmentation.global_threshold(edges, 80)
            if selected == "otsu":
                return segmentation.otsu_threshold(edges)[1]
            return segmentation.adaptive_threshold(edges, block_size=11, c=2.0)
        row = {"study": "threshold", "method": method,
               "detector": "sobel", "global_T": 80,
               "adaptive_block": 11, "adaptive_C": 2.0}
        row.update(_evaluate(samples, build))
        threshold_rows.append(row)
        print(f"Threshold {method}: mean IoU={row['mean_iou']:.4f}, "
              f"hit@0.5={row['hit_rate']:.3f}")

    return detector_rows + threshold_rows


def _write_csv(rows):
    """Write all study rows to ``experiments/segmentation_study_dev.csv``."""
    path = EXP / "segmentation_study_dev.csv"
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_log(rows):
    """Upsert one ``W11-SEG-*`` row per variant into ``experiment_log.csv``."""
    path = EXP / "experiment_log.csv"
    fields = ["run_id", "date", "author", "pipeline", "stage", "method",
              "parameters", "seed", "processing_time_s", "metric_name",
              "metric_value", "notes"]
    existing = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            existing = list(csv.DictReader(handle))
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    new = []
    for row in rows:
        slug = row["method"].upper().replace(" ", "-")
        prefix = "W11-SEG-DET-" if row["study"] == "detector" else "W11-SEG-THR-"
        new.append({
            "run_id": prefix + slug,
            "date": now,
            "author": AUTHOR,
            "pipeline": "Pipeline A segmentation stage",
            "stage": row["study"],
            "method": row["method"],
            "parameters": "; ".join(f"{k}={v}" for k, v in row.items()
                                      if k not in RESULT_KEYS),
            "seed": SEED,
            "processing_time_s": f"{row['ms_per_image'] * row['n_images'] / 1000:.3f}",
            "metric_name": "mean_bbox_iou_dev",
            "metric_value": f"{row['mean_iou']:.4f}",
            "notes": (f"dev split; n={row['n_images']}; hit@0.5={row['hit_rate']:.3f}; "
                      "shared morphology post-processing; test split untouched"),
        })
    ids = {r["run_id"] for r in new}
    merged = [r for r in existing if r.get("run_id") not in ids] + new
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(merged)


def _plot(rows, study, filename, title):
    """Save a bar chart of mean IoU for the rows of one ``study``."""
    selected = [r for r in rows if r["study"] == study]
    labels = [r["method"].upper() for r in selected]
    values = [r["mean_iou"] for r in selected]
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    bars = ax.bar(labels, values)
    ax.set_ylabel("Mean bounding-box IoU")
    ax.set_title(title)
    ax.set_ylim(0, max(values) * 1.2 + 0.02)
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{value:.3f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(FIG / filename, dpi=160)
    plt.close(fig)


def _write_report(rows):
    """Write ``experiments/segmentation_results.md`` with both result tables."""
    detector = [r for r in rows if r["study"] == "detector"]
    thresholds = [r for r in rows if r["study"] == "threshold"]
    best_d = max(detector, key=lambda r: (r["mean_iou"], r["hit_rate"]))
    best_t = max(thresholds, key=lambda r: (r["mean_iou"], r["hit_rate"]))
    lines = [
        "# Week 11 - Segmentation study (development split)", "",
        f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        "Split: frozen development split only (seed 42); test split was not read.",
        "Metric: mean per-image bounding-box IoU; hit rate uses IoU >= 0.5.",
        "All variants use the same morphology post-processing (closing 15x3, opening 3x3, "
        "plate-shaped component filters).", "",
        "## Edge detector comparison", "",
        "| Detector | Mean IoU | Median IoU | Hit@0.5 | ms/image |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in detector:
        lines.append(f"| {r['method']} | {r['mean_iou']:.4f} | {r['median_iou']:.4f} | "
                     f"{r['hit_rate']:.3f} | {r['ms_per_image']:.2f} |")
    lines += ["", f"Best detector in this run: **{best_d['method']}** "
              f"(mean IoU {best_d['mean_iou']:.4f}).", "",
              "## Thresholding comparison (Sobel edge-strength image)", "",
              "| Method | Parameters | Mean IoU | Median IoU | Hit@0.5 | ms/image |",
              "|---|---|---:|---:|---:|---:|"]
    for r in thresholds:
        params = {"global": "T=80", "otsu": "Otsu"}.get(r["method"], "block=11, C=2")
        lines.append(f"| {r['method']} | {params} | {r['mean_iou']:.4f} | "
                     f"{r['median_iou']:.4f} | {r['hit_rate']:.3f} | "
                     f"{r['ms_per_image']:.2f} |")
    lines += ["", f"Best threshold method in this run: **{best_t['method']}** "
              f"(mean IoU {best_t['mean_iou']:.4f}).", "",
              "## Interpretation and scope", "",
              "Detector comparison uses Otsu thresholding for every edge response, so the "
              "detector is the changing factor. Threshold comparison uses the same Sobel "
              "edge-strength input, so only thresholding changes. Results are "
              "development-set measurements, not test-set claims. Hough transform and edge "
              "linking are intentionally deferred to Week 12.", ""]
    (EXP / "segmentation_results.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    """Run both studies on the development split and write all outputs."""
    EXP.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    samples = data.discover_samples()
    split = data.ensure_split(samples)
    dev = data.get_split_samples("dev", samples=samples, split=split)
    print(f"Running segmentation study on {len(dev)} development images.")
    rows = run_study(dev)
    _write_csv(rows)
    _write_log(rows)
    _plot(rows, "detector", "seg_01_detector_comparison.png", "Edge detector comparison")
    _plot(rows, "threshold", "seg_02_threshold_comparison.png", "Thresholding comparison")
    _write_report(rows)
    print("Saved segmentation_study_dev.csv, segmentation_results.md, "
          "experiment log rows and figures.")


if __name__ == "__main__":
    main()
