"""Failure analysis: why does the pipeline miss the plate on some images?

Run with ``python -m src.failure_analysis`` (development split).

Every scene whose selected box has IoU < 0.5 is a failure.  Each failure is
assigned to the first matching cause below, measured from the pipeline's own
intermediate images (no manual labels):

1. ``plate larger than max area``  the reference plate is bigger than the
   ``max_area`` filter allows (close-up photos).
2. ``found but not selected``  a plate-shaped candidate overlaps the reference
   with IoU >= 0.5, but another candidate was ranked first.
3. ``no plate edges``  no foreground blob after morphology touches the plate.
4. ``merged with background``  the blob covering the plate is more than twice
   the plate's area (closing joined it to grille, lights or text nearby).
5. ``fragmented``  the blob covering the plate is less than half the plate's
   area (characters not joined, plate partly missing in the edge mask).
6. ``rejected by filters``  the blob covering the plate is about the right size
   but fails the aspect-ratio or area test (tilted, two-line or merged plates).

Until Pipeline A is merged the stand-in pipeline of ``src.morphology_study``
is analysed with the configuration chosen there.  Week 13 runs the same
command once on the test split (``--split test``) after all tuning is frozen.

Outputs (under ``experiments/``): ``failure_analysis_<split>.md``,
``failure_analysis_<split>.csv`` and ``figures/fail_01_examples_<split>.png``.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import data, metrics, morphology_study

HIT_IOU = 0.5
EXPERIMENTS = data.PROJECT_ROOT / "experiments"
FIGURES = EXPERIMENTS / "figures"
CAUSES = (
    "plate larger than max area",
    "found but not selected",
    "no plate edges",
    "merged with background",
    "fragmented",
    "rejected by filters",
)
FIXES = {
    "plate larger than max area": "scale the area limit with image size, or run "
    "candidates at two scales",
    "found but not selected": "rank candidates by edge density or character count "
    "instead of area",
    "no plate edges": "segmentation: lower threshold or contrast stretch before "
    "edges (low-contrast plates)",
    "merged with background": "shorter closing element, or split blobs by vertical "
    "projection",
    "fragmented": "wider closing for large plates, or close at a lower resolution",
    "rejected by filters": "relax the aspect range or area limit for tilted or "
    "two-line plates",
}


def box_area(box) -> float:
    """Area of an ``x1, y1, x2, y2`` box."""
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def blob_boxes(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Bounding boxes of every foreground component, without any filter."""
    binary = (mask > 0).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    return [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, _ in stats[1:count]]


def classify_failure(truth: np.ndarray, stages: dict, max_area: int) -> str:
    """Cause of one failure, using the largest reference plate.

    Args:
        truth: ``(N, 4)`` reference boxes of the scene.
        stages: output of ``morphology_study.localize`` (needs ``candidates``
            and ``cleaned``).
        max_area: the ``max_area`` setting used (0 = no limit).
    """
    plate = max(truth, key=box_area)
    if max_area and box_area(plate) > max_area:
        return "plate larger than max area"
    if any(metrics.iou_box(c, plate) >= HIT_IOU for c in stages["candidates"]):
        return "found but not selected"
    overlaps = [(metrics.iou_box(b, plate), b) for b in blob_boxes(stages["cleaned"])]
    overlaps = [item for item in overlaps if item[0] > 0]
    if not overlaps:
        return "no plate edges"
    _, blob = max(overlaps, key=lambda item: item[0])
    ratio = box_area(blob) / box_area(plate)
    if ratio > 2.0:
        return "merged with background"
    if ratio < 0.5:
        return "fragmented"
    return "rejected by filters"


def analyse(samples: list[data.Sample], config: dict) -> list[dict]:
    """Run the pipeline on every scene; one record per scene with its cause."""
    records = []
    for sample in samples:
        gray = data.load_image(sample.image_path, color=False)
        stages = morphology_study.localize(gray, config)
        iou = metrics.best_box_iou(stages["box"], sample.boxes)[0]
        widths = sample.boxes[:, 2] - sample.boxes[:, 0]
        failed = iou < HIT_IOU and len(sample.boxes) > 0
        records.append(
            {
                "image": sample.name,
                "iou": iou,
                "n_plates": int(len(sample.boxes)),
                "plate_width": float(widths.max()) if len(widths) else 0.0,
                "gray_std": float(gray.std()),
                "n_candidates": len(stages["candidates"]),
                "cause": classify_failure(sample.boxes, stages, config["max_area"])
                if failed else "",
            }
        )
    return records


def write_csv(records: list[dict], path: Path) -> None:
    """Per-image record with IoU and failure cause."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        for row in records:
            writer.writerow({k: f"{v:.4f}" if isinstance(v, float) else v
                             for k, v in row.items()})


def pick_examples(records: list[dict], per_cause: int = 2) -> dict[str, list[str]]:
    """Up to ``per_cause`` image names per cause (largest plates first, then name)."""
    examples = {}
    for cause in CAUSES:
        rows = sorted((r for r in records if r["cause"] == cause),
                      key=lambda r: (-r["plate_width"], r["image"]))
        if rows:
            examples[cause] = [r["image"] for r in rows[:per_cause]]
    return examples


def plot_examples(examples: dict[str, list[str]], samples: list[data.Sample],
                  config: dict, path: Path) -> None:
    """One row per cause: image with boxes and the mask after morphology."""
    by_name = {s.name: s for s in samples}
    fig, axes = plt.subplots(len(examples), 4, figsize=(15, 2.9 * len(examples)),
                             squeeze=False)
    for row, (cause, names) in zip(axes, examples.items()):
        for col in range(2):
            image_axis, mask_axis = row[2 * col], row[2 * col + 1]
            image_axis.axis("off")
            mask_axis.axis("off")
            if col >= len(names):
                continue
            sample = by_name[names[col]]
            gray = data.load_image(sample.image_path, color=False)
            stages = morphology_study.localize(gray, config)
            image_axis.imshow(morphology_study.draw_boxes(gray, sample.boxes,
                                                          stages["box"]))
            image_axis.set_title(f"{cause}: {sample.name}", fontsize=8)
            mask_axis.imshow(stages["cleaned"], cmap="gray")
            mask_axis.set_title("after morphology", fontsize=8)
    fig.suptitle("Failure causes (green = reference, red = selected box)")
    fig.tight_layout()
    fig.savefig(path, dpi=105)
    plt.close(fig)


def write_markdown(records: list[dict], config: dict, split: str, path: Path,
                   figure: Path) -> None:
    """Cause table, size and contrast comparison, examples and suggested fixes."""
    failures = [r for r in records if r["cause"]]
    hits = [r for r in records if not r["cause"] and r["n_plates"] > 0]
    lines = [
        f"# Failure analysis ({split} split)",
        "",
        f"Pipeline: stand-in Pipeline A ({morphology_study.config_label(config)}); "
        "edge mask is a temporary stand-in until segmentation is merged.  ",
        f"Command: `python -m src.failure_analysis --split {split}`  ",
        f"Scenes: {len(records)}; failures (IoU < {HIT_IOU}): {len(failures)} "
        f"({len(failures) / len(records):.0%}).",
        "",
        "| Cause | Failures | Share | Suggested fix |",
        "|---|---:|---:|---|",
    ]
    for cause in CAUSES:
        count = sum(r["cause"] == cause for r in failures)
        lines.append(f"| {cause} | {count} | {count / max(len(failures), 1):.0%} | "
                     f"{FIXES[cause]} |")

    def median(rows: list[dict], key: str) -> float:
        """Median of one column over the given rows, 0 when there are none."""
        return float(np.median([r[key] for r in rows])) if rows else 0.0

    lines += [
        "",
        "## Successes against failures",
        "",
        "| Group | Scenes | Median plate width (px) | Median gray std | "
        "Multi-plate scenes |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, rows in (("hit (IoU >= 0.5)", hits), ("failure", failures)):
        multi = sum(r["n_plates"] > 1 for r in rows)
        lines.append(f"| {name} | {len(rows)} | {median(rows, 'plate_width'):.0f} | "
                     f"{median(rows, 'gray_std'):.1f} | {multi} |")
    worst = sorted(failures, key=lambda r: (r["iou"], -r["plate_width"], r["image"]))[:10]
    lines += [
        "",
        "## Ten worst scenes",
        "",
        "| Image | IoU | Plate width (px) | Candidates | Cause |",
        "|---|---:|---:|---:|---|",
    ]
    for r in worst:
        lines.append(f"| {r['image']} | {r['iou']:.3f} | {r['plate_width']:.0f} | "
                     f"{r['n_candidates']} | {r['cause']} |")
    lines += ["", f"![Failure examples](figures/{figure.name})", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Classify the failures of one split and write the summary table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("dev", "test"), default="dev",
                        help="test only once, in Week 13, after all tuning is frozen")
    args = parser.parse_args(argv)
    if args.split == "test":
        print("WARNING: reading the test split; do not tune anything after this run.")

    samples = data.discover_samples()
    split = data.ensure_split(samples, seed=morphology_study.SEED)
    selected = data.get_split_samples(args.split, samples=samples, split=split)
    config = morphology_study.load_chosen_config()
    print(f"Analysing {len(selected)} {args.split} scenes with "
          f"{morphology_study.config_label(config)} ...")
    records = analyse(selected, config)

    FIGURES.mkdir(parents=True, exist_ok=True)
    csv_path = EXPERIMENTS / f"failure_analysis_{args.split}.csv"
    md_path = EXPERIMENTS / f"failure_analysis_{args.split}.md"
    figure = FIGURES / f"fail_01_examples_{args.split}.png"
    write_csv(records, csv_path)
    plot_examples(pick_examples(records), selected, config, figure)
    write_markdown(records, config, args.split, md_path, figure)
    failures = sum(bool(r["cause"]) for r in records)
    print(f"{failures} failures; wrote {md_path.name}, {csv_path.name}, {figure.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
