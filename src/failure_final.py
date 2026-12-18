"""Failure analysis of the final pipeline: the 20 worst scenes of a split.

Run with ``python -m src.failure_final --split test`` after the test evaluation.

Every scene with IoU < 0.5 is assigned to the first matching cause, measured from
the pipeline's own intermediate results, so no label is set by hand:

1. ``found but not selected``  some candidate overlaps a plate with IoU >= 0.5, but
   another candidate got a higher score (selection stage).
2. ``no plate edges``  no blob of any closing width touches the plate
   (segmentation stage).
3. ``merged with background``  the blob that fits the plate best is more than
   twice its area (morphology stage, closing too wide for this plate).
4. ``fragmented``  that blob is less than half the plate (morphology stage,
   closing too narrow, or part of the strokes below the threshold).
5. ``loose box``  the blob has about the right area but IoU < 0.5 (tilted plate,
   or the box is shifted).

The table also gives image properties (plate width, gray-level deviation inside the
plate, sharpness) that help to explain the cause.

On the development split the command also tests the fix proposed for the most common
cause, ``fragmented``: boxes of neighbouring blobs in one text row are joined and
scored as extra candidates (``join_gap`` of ``pipeline_final``).

Outputs under ``experiments/``: ``failure_final_<split>.csv`` and ``.md``, the figures
``fail_02_worst20_<split>.png`` and ``fail_03_stages_<split>.png``, and
``failure_fix_dev.md`` with ``W13-FIX-*`` log rows.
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

from . import (
    data, enhancement, enhancement_study, metrics, morphology, pipeline, run_pipeline,
)
from .failure_analysis import blob_boxes, box_area

HIT_IOU = 0.5
N_WORST = 20
JOIN_GAPS = (0.0, 0.5, 1.0, 1.5)
EXPERIMENTS = data.PROJECT_ROOT / "experiments"
FIGURES = EXPERIMENTS / "figures"
CAUSES = {
    "found but not selected": "selection",
    "no plate edges": "segmentation",
    "merged with background": "morphology",
    "fragmented": "morphology",
    "loose box": "morphology",
}


def all_blobs(mask: np.ndarray, settings: dict) -> list[tuple[int, int, int, int]]:
    """Boxes of every blob for every closing width, without the plate filters."""
    small = morphology.rect_kernel(settings["open_size"], settings["open_size"])
    boxes = []
    for width in settings["close_widths"]:
        wide = morphology.KERNEL_SHAPES[settings["shape"]](width, settings["close_height"])
        boxes += blob_boxes(morphology.opening(morphology.closing(mask, wide), small))
    return boxes


def classify(truth: np.ndarray, candidates: np.ndarray,
             blobs: list[tuple[int, int, int, int]]) -> str:
    """Cause of one failure (see the module text), for the best-covered plate."""
    for plate in truth:
        if any(metrics.iou_box(c, plate) >= HIT_IOU for c in candidates):
            return "found but not selected"
    overlaps = [(metrics.iou_box(blob, plate), blob, plate)
                for plate in truth for blob in blobs]
    iou, blob, plate = max(overlaps, key=lambda item: item[0], default=(0.0, None, None))
    if iou <= 0.0:
        return "no plate edges"
    ratio = box_area(blob) / max(box_area(plate), 1.0)
    if ratio > 2.0:
        return "merged with background"
    return "fragmented" if ratio < 0.5 else "loose box"


def analyse(samples: list[data.Sample], settings: dict) -> list[dict]:
    """One record per scene: IoU, cause of the failure and image properties."""
    records = []
    for sample in samples:
        gray = data.load_image(sample.image_path, color=False)
        result = pipeline.pipeline_final(gray, **settings)
        box = result.boxes[0] if len(result.boxes) else None
        iou = metrics.best_box_iou(box, sample.boxes)[0]
        plate = max(sample.boxes, key=box_area)
        x1, y1, x2, y2 = (int(round(v)) for v in plate)
        region = gray[max(0, y1):y2, max(0, x1):x2]
        cause = ""
        if iou < HIT_IOU:
            cause = classify(sample.boxes, result.stages["candidates"],
                             all_blobs(result.stages["threshold_mask"], settings))
        records.append({
            "image": sample.name,
            "iou": iou,
            "cause": cause,
            "stage": CAUSES.get(cause, ""),
            "n_plates": len(sample.boxes),
            "n_candidates": len(result.stages["candidates"]),
            "plate_width": float(plate[2] - plate[0]),
            "plate_std": float(region.std()),
            "sharpness": float(enhancement.laplacian(gray).var()),
        })
    return records


def worst(records: list[dict]) -> list[dict]:
    """The ``N_WORST`` scenes with the lowest IoU (largest plates first in a tie)."""
    return sorted(records, key=lambda r: (r["iou"], -r["plate_width"], r["image"]))[:N_WORST]


def mark(axis, sample: data.Sample, result: dict) -> None:
    """Photo with the reference boxes (green) and the returned box (red)."""
    axis.imshow(result["output"])
    for x1, y1, x2, y2 in sample.boxes:
        axis.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                     edgecolor="lime", linewidth=1.5))
    axis.axis("off")


def plot_worst(rows: list[dict], by_name: dict, path) -> None:
    """Contact sheet of the worst scenes with their causes."""
    fig, axes = plt.subplots(4, 5, figsize=(16, 11))
    for axis in axes.ravel():
        axis.axis("off")
    for axis, row in zip(axes.ravel(), rows):
        sample = by_name[row["image"]]
        mark(axis, sample, run_pipeline.run(sample.image_path))
        axis.set_title(f"{row['image']} (IoU {row['iou']:.2f})\n{row['cause']}", fontsize=8)
    fig.suptitle("Worst scenes (green = reference, red = final pipeline)")
    fig.tight_layout()
    fig.savefig(path, dpi=95)
    plt.close(fig)


def plot_stages(rows: list[dict], by_name: dict, path) -> None:
    """One example per cause with the image after every stage."""
    examples = {}
    for row in rows:
        examples.setdefault(row["cause"], row)
    keys = [("input", "grayscale"), ("smoothed", "smoothed"), ("edge_response", "|gx|"),
            ("threshold_mask", "Otsu mask"), ("cleaned", "after morphology")]
    fig, axes = plt.subplots(len(examples), 6, figsize=(18, 2.7 * len(examples)),
                             squeeze=False)
    for line, (cause, row) in zip(axes, examples.items()):
        sample = by_name[row["image"]]
        result = run_pipeline.run(sample.image_path)
        for axis, (key, title) in zip(line, keys):
            axis.imshow(result["stages"][key], cmap="gray", vmin=0, vmax=255)
            axis.set_title(title, fontsize=9)
            axis.axis("off")
        mark(line[5], sample, result)
        line[0].set_title(f"{cause}: {row['image']}", fontsize=9)
        line[5].set_title(f"result, IoU {row['iou']:.2f}", fontsize=9)
    fig.suptitle("Image after every stage, one example per failure cause")
    fig.tight_layout()
    fig.savefig(path, dpi=95)
    plt.close(fig)


def write_outputs(records: list[dict], split: str) -> None:
    """Per-image CSV and the summary with the cause table and the worst scenes."""
    with open(EXPERIMENTS / f"failure_final_{split}.csv", "w", newline="",
              encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        for row in records:
            writer.writerow({k: f"{v:.4f}" if isinstance(v, float) else v
                             for k, v in row.items()})
    failures = [r for r in records if r["cause"]]
    hits = [r for r in records if not r["cause"]]
    lines = [
        f"# Week 13 - failure analysis of the final pipeline ({split} split)", "",
        f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}  ",
        f"Command: `python -m src.failure_final --split {split}`  ",
        f"Scenes: {len(records)}; failures (IoU < {HIT_IOU}): {len(failures)} "
        f"({len(failures) / len(records):.0%}).", "",
        "| Cause | Stage responsible | Failures | Share |", "|---|---|---:|---:|",
    ]
    for cause, stage in CAUSES.items():
        count = sum(r["cause"] == cause for r in failures)
        lines.append(f"| {cause} | {stage} | {count} | "
                     f"{count / max(len(failures), 1):.0%} |")
    lines += ["", "## Image properties (medians)", "",
              "| Group | Scenes | Plate width (px) | Gray std in plate | Laplacian variance |",
              "|---|---:|---:|---:|---:|"]
    for name, rows in (("hit", hits), ("failure", failures)):
        if rows:
            cells = [f"{np.median([r[key] for r in rows]):.0f}"
                     for key in ("plate_width", "plate_std", "sharpness")]
            lines.append(f"| {name} | {len(rows)} | " + " | ".join(cells) + " |")
    lines += ["", f"## The {N_WORST} worst scenes", "",
              "| Image | IoU | Cause | Plates | Candidates | Plate width (px) | "
              "Gray std in plate |", "|---|---:|---|---:|---:|---:|---:|"]
    for r in worst(records):
        lines.append(f"| {r['image']} | {r['iou']:.3f} | {r['cause']} | {r['n_plates']} | "
                     f"{r['n_candidates']} | {r['plate_width']:.0f} | {r['plate_std']:.0f} |")
    lines += ["", f"![Worst scenes](figures/fail_02_worst20_{split}.png)", "",
              f"![Stages](figures/fail_03_stages_{split}.png)", ""]
    (EXPERIMENTS / f"failure_final_{split}.md").write_text("\n".join(lines), encoding="utf-8")


def fix_scene(sample: data.Sample) -> list[float]:
    """IoU on one scene for every value of ``JOIN_GAPS``."""
    gray = data.load_image(sample.image_path, color=False)
    settings = run_pipeline.load_settings()
    ious = []
    for gap in JOIN_GAPS:
        boxes = pipeline.pipeline_final(gray, **{**settings, "join_gap": gap}).boxes
        box = boxes[0] if len(boxes) else None
        ious.append(metrics.best_box_iou(box, sample.boxes)[0])
    return ious


def test_fix(samples: list[data.Sample], workers: int = 4) -> None:
    """Measure the proposed fix on the development split and log it."""
    begin = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        table = np.asarray(list(pool.map(fix_scene, samples, chunksize=4)))
    seconds = time.perf_counter() - begin
    lines = [
        "# Week 13 - proposed fix for fragmented plates (development split)", "",
        f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}  ",
        "Command: `python -m src.failure_final --split dev`  ",
        "Two blobs of one text row, at most `join_gap` box heights apart, also form a "
        "candidate. 0 is the saved configuration.", "",
        "| join_gap | Mean IoU | Hit@0.5 | Scenes better | Scenes worse |",
        "|---:|---:|---:|---:|---:|",
    ]
    log_rows = []
    for column, gap in enumerate(JOIN_GAPS):
        ious = table[:, column]
        hit = float(np.mean(ious >= HIT_IOU))
        better = int(np.sum(ious > table[:, 0] + 1e-9))
        worse = int(np.sum(ious < table[:, 0] - 1e-9))
        lines.append(f"| {gap:g} | {ious.mean():.4f} | {hit:.3f} | {better} | {worse} |")
        log_rows.append({
            "run_id": f"W13-FIX-JOIN-{gap:g}".replace(".", "P"),
            "date": datetime.now().astimezone().isoformat(timespec="seconds"),
            "author": "haneen (final pipeline integration)", "pipeline": "pipeline_final",
            "stage": "failure_fix", "method": "join row neighbours",
            "parameters": f"join_gap={gap:g}", "seed": 42,
            "processing_time_s": f"{seconds:.1f}", "metric_name": "mean_box_iou_dev",
            "metric_value": f"{ious.mean():.4f}",
            "notes": f"dev split; {len(ious)} unique scenes; hit@0.5={hit:.3f}; "
                     f"{better} better, {worse} worse than join_gap=0"})
    enhancement_study.upsert_log(log_rows)
    (EXPERIMENTS / "failure_fix_dev.md").write_text("\n".join(lines) + "\n",
                                                    encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Analyse one split and write the tables and figures."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    args = parser.parse_args(argv)
    samples = data.discover_samples()
    split = data.ensure_split(samples, seed=42)
    selected = data.get_split_samples(args.split, samples=samples, split=split)
    records = analyse(selected, run_pipeline.load_settings())
    write_outputs(records, args.split)
    by_name = {s.name: s for s in selected}
    rows = worst(records)
    plot_worst(rows, by_name, FIGURES / f"fail_02_worst20_{args.split}.png")
    plot_stages(rows, by_name, FIGURES / f"fail_03_stages_{args.split}.png")
    if args.split == "dev":
        test_fix(selected)
    print(f"{sum(bool(r['cause']) for r in records)} failures in {len(records)} scenes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
