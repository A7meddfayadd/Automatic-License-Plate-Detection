"""Evaluate pipelines on the development split, clean and under controlled noise.

Run with ``python -m src.evaluate``.  The test split is intentionally not read
here: it stays untouched until the final evaluation in Week 13.

Week 11 adds the controlled-degradation study.  Every pipeline is re-run on the
development set after Gaussian and salt-and-pepper degradation at three levels
(``configs/baselines.yaml`` -> ``degradation``), with one fixed noise seed so
all pipelines see exactly the same pixels.

A pipeline runner is a callable ``runner(gray, **settings)`` that takes a 2-D
grayscale ``uint8`` image and returns one of:

* a ``BaselineResult``-like object with ``bbox`` (one candidate, may be None),
* an object with a ``boxes`` attribute of shape ``(N, 4)``,
* an ``(N, 4)`` array or list of ``x1, y1, x2, y2`` boxes,
* one ``(x1, y1, x2, y2)`` box or ``None``.

Scoring: ``iou`` is the IoU of the **first** box, the one answer the pipeline would
give without a reference. ``iou_any`` is the best IoU among all returned boxes; it
needs the reference to pick a box, so it is an upper limit and not a result.

``src.pipeline.pipeline_a`` (and later ``pipeline_b``/``pipeline_c``) is picked
up automatically as soon as the callable exists, so the robustness table fills
its rows without changing this file.
"""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Rectangle

from . import data, metrics, pipeline

BASELINE_RUNNERS = {
    "trivial": pipeline.trivial_threshold,
    "simple": pipeline.simple_otsu_opening,
}
EXTRA_PIPELINES = ("pipeline_a", "pipeline_b", "pipeline_c")
CLEAN = "none"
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


def load_config(path: str | Path) -> dict:
    """Read the YAML configuration and the ``pipeline_*.yaml`` files beside it."""
    with open(path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    pipelines = config.setdefault("pipelines", {})
    for extra in sorted(Path(path).parent.glob("pipeline_*.yaml")):
        with open(extra, encoding="utf-8") as handle:
            block = yaml.safe_load(handle)
        pipelines.setdefault(block["pipeline"], block["settings"])
    return config


def baseline_parameters(name: str, settings: dict) -> dict:
    """Translate the YAML baseline block into keyword arguments."""
    params = dict(settings)
    params.pop("opening_kernel", None)
    if name == "simple":
        params["kernel_size"] = settings.get("opening_kernel", 3)
    return params


def baseline_targets(config: dict) -> list[tuple[str, object, dict]]:
    """Return ``(name, runner, settings)`` for every configured baseline."""
    targets = []
    for name, settings in config["baselines"].items():
        if name not in BASELINE_RUNNERS:
            raise KeyError(f"unknown baseline in config: {name}")
        targets.append((name, BASELINE_RUNNERS[name], settings))
    return targets


def extra_targets(config: dict | None = None) -> list[tuple[str, object, dict]]:
    """Return pipelines that already exist in ``src.pipeline`` (A/B/C)."""
    targets = []
    for name in EXTRA_PIPELINES:
        runner = getattr(pipeline, name, None)
        if callable(runner):
            configured = (config or {}).get("pipelines", {})
            defaults = getattr(pipeline, "PIPELINE_SETTINGS", {})
            settings = configured.get(name, defaults.get(name, {}))
            targets.append((name, runner, dict(settings)))
    return targets


def boxes_from_result(result) -> np.ndarray:
    """Normalise any supported runner output to an ``(N, 4)`` float array."""
    if result is None:
        return np.zeros((0, 4), dtype=np.float64)
    if hasattr(result, "bbox"):
        if result.bbox is None:
            return np.zeros((0, 4), dtype=np.float64)
        return np.asarray([result.bbox], dtype=np.float64).reshape(-1, 4)
    if hasattr(result, "boxes"):
        return np.asarray(result.boxes, dtype=np.float64).reshape(-1, 4)
    boxes = np.asarray(result, dtype=np.float64)
    if boxes.size == 0:
        return np.zeros((0, 4), dtype=np.float64)
    return boxes.reshape(-1, 4)


def _format_level(noise_type: str, level: float) -> str:
    """Noise level as text for the tables."""
    if noise_type == "salt_pepper":
        return f"{level:.0%}"
    if noise_type == "gaussian":
        return f"sigma={level:g}"
    if noise_type == "speckle":
        return f"sigma={level:g}"
    return f"scale={level:g}"


def _noise_label(noise_type: str) -> str:
    """Noise name as text for the tables."""
    return noise_type.replace("_", "-")


def condition_grid(config: dict) -> list[dict]:
    """Return the clean reference plus every configured noise condition.

    Each condition is ``{"name", "noise", "level"}``.  The clean condition
    comes first with ``noise="none"`` and ``level=0.0``.
    """
    if "degradation" not in config:
        raise ValueError("config has no degradation block")
    conditions = [{"name": "clean", "noise": CLEAN, "level": 0.0}]
    for noise_type, levels in config["degradation"]["noise"].items():
        if noise_type not in data.NOISE_TYPES:
            raise ValueError(
                f"unknown noise type: {noise_type}; choose from {data.NOISE_TYPES}"
            )
        for level in levels:
            conditions.append(
                {
                    "name": f"{_noise_label(noise_type)} {_format_level(noise_type, level)}",
                    "noise": noise_type,
                    "level": float(level),
                }
            )
    return conditions


def selected_noise_types(conditions: list[dict]) -> list[str]:
    """Noise types in configuration order, without the clean condition."""
    ordered: list[str] = []
    for condition in conditions:
        if condition["noise"] != CLEAN and condition["noise"] not in ordered:
            ordered.append(condition["noise"])
    return ordered


def run_one(
    name: str,
    runner,
    sample: data.Sample,
    settings: dict,
    hit_iou: float,
    noise: str = CLEAN,
    level: float = 0.0,
    noise_seed: int = data.SEED,
) -> dict:
    """Apply one pipeline to one image, optionally degraded, and score it."""
    gray = data.load_image(sample.image_path, color=False)
    if noise != CLEAN:
        gray = data.degrade_image(gray, noise, level, seed=noise_seed)

    begin = time.perf_counter()
    result = runner(gray, **settings)
    elapsed_ms = (time.perf_counter() - begin) * 1000.0

    boxes = boxes_from_result(result)
    best_box = boxes[0] if boxes.shape[0] > 0 else None
    best_iou, best_index = metrics.best_box_iou(best_box, sample.boxes)
    any_iou = max((metrics.best_box_iou(box, sample.boxes)[0] for box in boxes),
                  default=0.0)

    record = {
        "image": sample.name,
        "pipeline": name,
        "noise": noise,
        "level": level,
        "n_gt": int(len(sample.boxes)),
        "n_pred": int(boxes.shape[0]),
        "iou": best_iou,
        "iou_any": any_iou,
        "hit": int(best_iou >= hit_iou),
        "count_error": metrics.count_error(int(boxes.shape[0]), len(sample.boxes)),
        "time_ms": elapsed_ms,
        "pred_bbox": (
            "" if best_box is None else " ".join(f"{value:.4g}" for value in best_box)
        ),
        "best_gt_bbox": (
            ""
            if best_index < 0
            else " ".join(f"{value:.4g}" for value in sample.boxes[best_index])
        ),
    }
    return record


def summarize(records: list[dict], hit_iou: float) -> dict:
    """Aggregate per-image records into reportable statistics."""
    ious = np.array([row["iou"] for row in records], dtype=np.float64)
    best_index = int(np.argmax(ious))
    worst_index = int(np.argmin(ious))
    return {
        "n": len(records),
        "mean_iou": float(ious.mean()),
        "std_iou": float(ious.std()),
        "median_iou": float(np.median(ious)),
        "hit_rate": float(np.mean(ious >= hit_iou)),
        "mean_iou_any": float(np.mean([row.get("iou_any", row["iou"]) for row in records])),
        "mean_count_error": float(np.mean([row["count_error"] for row in records])),
        "mean_ms": float(np.mean([row["time_ms"] for row in records])),
        "total_s": float(np.sum([row["time_ms"] for row in records]) / 1000.0),
        "best_image": records[best_index]["image"],
        "best_iou": float(ious[best_index]),
        "worst_image": records[worst_index]["image"],
        "worst_iou": float(ious[worst_index]),
    }


def summarize_conditions(rows: list[dict], hit_iou: float) -> dict[tuple, dict]:
    """Group records by ``(pipeline, noise, level)`` and summarize each group."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (row["pipeline"], row["noise"], row["level"])
        groups.setdefault(key, []).append(row)
    return {key: summarize(group, hit_iou) for key, group in groups.items()}


def evaluate_scene(sample: data.Sample, targets: list[tuple[str, object, dict]],
                   conditions: list[dict], hit_iou: float, noise_seed: int) -> list[dict]:
    """Run every pipeline on one scene under every condition."""
    rows = []
    for name, runner, raw_settings in targets:
        settings = (
            baseline_parameters(name, raw_settings)
            if name in BASELINE_RUNNERS
            else dict(raw_settings)
        )
        for condition in conditions:
            rows.append(run_one(name, runner, sample, settings, hit_iou,
                                noise=condition["noise"], level=condition["level"],
                                noise_seed=noise_seed))
    return rows


def evaluate_conditions(
    targets: list[tuple[str, object, dict]],
    samples: list[data.Sample],
    conditions: list[dict],
    hit_iou: float,
    noise_seed: int,
    workers: int = 1,
) -> list[dict]:
    """Run every pipeline on every scene under every condition, scenes in parallel."""
    work = partial(evaluate_scene, targets=targets, conditions=conditions,
                   hit_iou=hit_iou, noise_seed=noise_seed)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        per_scene = list(pool.map(work, samples, chunksize=4))
    # Order the table by pipeline, then condition, then scene.
    return [rows[index] for index in range(len(targets) * len(conditions))
            for rows in per_scene]


def write_per_image_csv(rows: list[dict], path: Path) -> None:
    """Write the combined per-image results table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_summary_markdown(
    baselines: dict[str, dict],
    path: Path,
    split: dict,
    config: dict,
) -> None:
    """Write a small, report-ready summary table."""
    lines = [
        "# Week 10 - baseline results (development split)",
        "",
        f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}  ",
        f"Split seed: {split['seed']}  ",
        f"Development scenes: {len(split['dev'])}; test scenes: {len(split['test'])}; "
        f"derived from {split['n_unique_scenes']} unique scenes among "
        f"{split['n_files']} files (duplicate groups kept together)  ",
        "Metric: bounding-box IoU of the single predicted plate candidate "
        "against the best reference box; hit rate at IoU >= 0.5.",
        "",
        "| Pipeline | Mean IoU | Std IoU | Median IoU | Hit@0.5 | "
        "Mean count error | ms/image |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, summary in baselines.items():
        lines.append(
            f"| {name} | {summary['mean_iou']:.4f} | {summary['std_iou']:.4f} | "
            f"{summary['median_iou']:.4f} | {summary['hit_rate']:.3f} | "
            f"{summary['mean_count_error']:.3f} | {summary['mean_ms']:.2f} |"
        )
    lines += [
        "",
        "Best and worst cases:",
        "",
    ]
    for name, summary in baselines.items():
        lines.append(
            f"- {name}: best {summary['best_image']} (IoU {summary['best_iou']:.3f}), "
            f"worst {summary['worst_image']} (IoU {summary['worst_iou']:.3f})"
        )
    lines += [
        "",
        "Both baselines threshold raw grayscale intensity, as specified for "
        "segmentation tasks, and then keep the largest connected component. "
        "This is deliberately naive for plate localization: bright road, sky or "
        "car-body regions often dominate the mask. The result motivates the "
        "gradient-based Pipeline A.",
        "",
        f"Configuration: `{config['_path']}`.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def upsert_log_rows(run_rows: list[dict], path: Path) -> None:
    """Replace rows with the same ``run_id`` and append the new ones."""
    existing: list[dict] = []
    if path.is_file():
        with open(path, newline="", encoding="utf-8") as handle:
            existing = list(csv.DictReader(handle))
    replaced = {row["run_id"] for row in run_rows}
    kept = [row for row in existing if row.get("run_id") not in replaced]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_FIELDS)
        writer.writeheader()
        writer.writerows(kept + run_rows)


def write_experiment_log(
    baselines: dict[str, dict],
    config: dict,
    path: Path,
    split: dict,
) -> None:
    """Upsert this run's two rows into the shared experiment log."""
    date = datetime.now().astimezone().isoformat(timespec="seconds")
    run_rows = [
        {
            "run_id": "W10-BASE-TRIVIAL-DEV",
            "date": date,
            "author": config["author"],
            "pipeline": "baselines",
            "stage": "baseline",
            "method": "fixed_threshold",
            "parameters": "threshold=127; min_area=100; selection=largest_component",
            "seed": config["seed"],
            "processing_time_s": f"{baselines['trivial']['total_s']:.3f}",
            "metric_name": "mean_bbox_iou_dev",
            "metric_value": f"{baselines['trivial']['mean_iou']:.4f}",
            "notes": (
                f"dev split; {baselines['trivial']['n']} unique scenes; "
                f"hit@0.5={baselines['trivial']['hit_rate']:.3f}; "
                f"duplicate groups of {split['n_files']} files kept together"
            ),
        },
        {
            "run_id": "W10-BASE-SIMPLE-DEV",
            "date": date,
            "author": config["author"],
            "pipeline": "baselines",
            "stage": "baseline",
            "method": "otsu+opening",
            "parameters": "otsu; opening=3x3; min_area=100; selection=largest_component",
            "seed": config["seed"],
            "processing_time_s": f"{baselines['simple']['total_s']:.3f}",
            "metric_name": "mean_bbox_iou_dev",
            "metric_value": f"{baselines['simple']['mean_iou']:.4f}",
            "notes": (
                f"dev split; {baselines['simple']['n']} unique scenes; "
                f"hit@0.5={baselines['simple']['hit_rate']:.3f}; "
                f"duplicate groups of {split['n_files']} files kept together"
            ),
        },
    ]
    upsert_log_rows(run_rows, path)


def robustness_run_id(name: str, condition: dict) -> str:
    """Build a short, unique run id for one pipeline and noise condition."""
    if condition["noise"] == "gaussian":
        token = f"GAUSS{condition['level']:g}"
    elif condition["noise"] == "salt_pepper":
        token = f"SP{condition['level'] * 100:g}PCT"
    else:
        token = f"{condition['noise'].upper()}{condition['level']:g}"
    return f"W11-ROB-{name.upper()}-{token}-DEV".replace(".", "P")


def write_robustness_log(
    targets: list[tuple[str, object, dict]],
    conditions: list[dict],
    summaries: dict[tuple, dict],
    config: dict,
    path: Path,
    split: dict,
    noise_seed: int,
) -> None:
    """One experiment-log row per pipeline and degraded condition."""
    date = datetime.now().astimezone().isoformat(timespec="seconds")
    run_rows = []
    for name, _, settings in targets:
        for condition in conditions:
            if condition["noise"] == CLEAN:
                continue
            summary = summaries[(name, condition["noise"], condition["level"])]
            run_rows.append(
                {
                    "run_id": robustness_run_id(name, condition),
                    "date": date,
                    "author": config["author"],
                    "pipeline": name,
                    "stage": "robustness",
                    "method": f"{condition['noise']}_noise",
                    "parameters": (
                        f"pipeline={settings}; noise={condition['noise']}; "
                        f"level={condition['level']:g}; noise_seed={noise_seed}"
                    ),
                    "seed": config["seed"],
                    "processing_time_s": f"{summary['total_s']:.3f}",
                    "metric_name": "mean_bbox_iou_dev",
                    "metric_value": f"{summary['mean_iou']:.4f}",
                    "notes": (
                        f"dev split; {summary['n']} unique scenes; "
                        f"hit@0.5={summary['hit_rate']:.3f}; first box; "
                        f"noise seed {noise_seed}; test split not read"
                    ),
                }
            )
    upsert_log_rows(run_rows, path)


def write_robustness_markdown(
    targets: list[tuple[str, object, dict]],
    conditions: list[dict],
    summaries: dict[tuple, dict],
    split: dict,
    config: dict,
    path: Path,
    noise_seed: int,
) -> None:
    """Write the mean-IoU and hit-rate robustness tables."""
    names = [name for name, _, _ in targets]
    noise_conditions = [c for c in conditions if c["noise"] != CLEAN]
    header = "| Pipeline | Clean | " + " | ".join(
        f"{c['name']}" for c in noise_conditions
    ) + " |"
    divider = "|---|---:|" + "---:|" * len(noise_conditions)

    lines = [
        "# Week 11 - pipelines under controlled degradation (development split)",
        "",
        f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}  ",
        f"Split seed: {split['seed']}  ",
        f"Development scenes: {len(split['dev'])}; test scenes: {len(split['test'])} "
        "(not read)  ",
        f"Noise seed: {noise_seed}; every pipeline sees the same noisy pixels  ",
        "Metric: IoU of the first returned box against the best reference box.",
        "",
        "## Mean IoU",
        "",
        header,
        divider,
    ]
    for name in names:
        clean = summaries[(name, CLEAN, 0.0)]
        cells = [
            f"{summaries[(name, c['noise'], c['level'])]['mean_iou']:.4f}"
            for c in noise_conditions
        ]
        lines.append(
            f"| {name} | {clean['mean_iou']:.4f} | " + " | ".join(cells) + " |"
        )

    lines += [
        "",
        "## Upper limit: best of all returned boxes (clean images)",
        "",
        "Pipelines A, B and C return up to 6 boxes. This column picks the best of them "
        "with the help of the reference, so it shows what a perfect selection stage "
        "could reach; it is not a result of the pipeline.",
        "",
        "| Pipeline | First box | Best of all boxes | Mean count error |",
        "|---|---:|---:|---:|",
    ]
    for name in names:
        clean = summaries[(name, CLEAN, 0.0)]
        lines.append(f"| {name} | {clean['mean_iou']:.4f} | {clean['mean_iou_any']:.4f} | "
                     f"{clean['mean_count_error']:.3f} |")

    lines += [
        "",
        "## Hit rate at IoU >= 0.5",
        "",
        header,
        divider,
    ]
    for name in names:
        clean = summaries[(name, CLEAN, 0.0)]
        cells = [
            f"{summaries[(name, c['noise'], c['level'])]['hit_rate']:.3f}"
            for c in noise_conditions
        ]
        lines.append(
            f"| {name} | {clean['hit_rate']:.3f} | " + " | ".join(cells) + " |"
        )

    lines += [
        "",
        "Levels: Gaussian sigma in gray levels; salt-and-pepper as the fraction "
        "of corrupted pixels. The three levels (5/10/20 and 1/3/5 %) sit around "
        "the measured noise level of the dataset (residual sigma p95 = 21.4 in "
        "the Week-10 analysis). Degradation is applied to the grayscale image "
        "the detector sees; the reference boxes are unchanged.",
        "",
    ]
    if not extra_targets():
        lines += [
            "`pipeline_a` is not in `src/pipeline.py` yet, so its rows are "
            "missing. Rerun `python -m src.evaluate` after the Tech Lead merges "
            "Pipeline A; the table picks it up automatically.",
            "",
        ]
    lines += [
        f"Configuration: `{config['_path']}`. Per-image rows: "
        f"`{config['output']['robustness_csv']}`.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def save_example_figure(
    records: dict[str, list[dict]],
    summaries: dict[str, dict],
    samples_by_name: dict[str, data.Sample],
    path: Path,
) -> None:
    """Show the best and worst image of each baseline with boxes drawn."""
    path.parent.mkdir(parents=True, exist_ok=True)
    panels = []
    for name, rows in records.items():
        best = next(row for row in rows if row["image"] == summaries[name]["best_image"])
        worst = next(row for row in rows if row["image"] == summaries[name]["worst_image"])
        panels.append((name, "best", best))
        panels.append((name, "worst", worst))

    figure, axes = plt.subplots(2, 2, figsize=(11, 6.4))
    for axis, (name, label, row) in zip(axes.ravel(), panels):
        sample = samples_by_name[row["image"]]
        image = data.load_image(sample.image_path, color=True)
        axis.imshow(image)
        for box in sample.boxes:
            axis.add_patch(
                Rectangle(
                    (box[0], box[1]),
                    box[2] - box[0],
                    box[3] - box[1],
                    fill=False,
                    edgecolor="lime",
                    linewidth=1.8,
                )
            )
        if row["pred_bbox"]:
            box = [float(value) for value in row["pred_bbox"].split()]
            axis.add_patch(
                Rectangle(
                    (box[0], box[1]),
                    box[2] - box[0],
                    box[3] - box[1],
                    fill=False,
                    edgecolor="red",
                    linewidth=1.8,
                    linestyle="--",
                )
            )
        axis.set_title(f"{name} - {label} ({row['image']}, IoU {row['iou']:.3f})", fontsize=9)
        axis.axis("off")
    figure.suptitle("Baselines: green = reference, red dashed = predicted", fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_robustness_figure(
    targets: list[tuple[str, object, dict]],
    conditions: list[dict],
    summaries: dict[tuple, dict],
    path: Path,
) -> None:
    """Mean IoU against noise level, one panel per noise type."""
    noise_types = selected_noise_types(conditions)
    if not noise_types:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(
        1, len(noise_types), figsize=(5.4 * len(noise_types), 4.0), squeeze=False
    )
    names = [name for name, _, _ in targets]
    for axis, noise_type in zip(axes.ravel(), noise_types):
        levels = sorted(
            condition["level"]
            for condition in conditions
            if condition["noise"] == noise_type
        )
        for name in names:
            clean = summaries[(name, CLEAN, 0.0)]["mean_iou"]
            values = [
                summaries[(name, noise_type, level)]["mean_iou"] for level in levels
            ]
            axis.plot([0.0] + levels, [clean] + values, marker="o", label=name)
        axis.set_title(_noise_label(noise_type))
        axis.set_xlabel(
            "sigma (gray levels)" if noise_type == "gaussian" else "corrupted pixels"
        )
        axis.set_ylabel("mean IoU (dev)")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    figure.suptitle(
        "Pipelines under controlled degradation (development split, first box)", fontsize=10
    )
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    """Evaluate the baselines and Pipelines A/B/C on the development split."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(data.PROJECT_ROOT / "configs" / "baselines.yaml"),
        help="path to the baseline YAML configuration",
    )
    parser.add_argument(
        "--skip-noise",
        action="store_true",
        help="run only the clean Week-10 baselines",
    )
    parser.add_argument("--workers", type=int, default=6, help="parallel processes")
    args = parser.parse_args(argv)
    config_path = Path(args.config)
    config = load_config(config_path)
    config["_path"] = str(config_path.relative_to(data.PROJECT_ROOT))

    samples = data.discover_samples()
    split = data.ensure_split(samples, seed=config["seed"])
    dev_samples = data.get_split_samples("dev", samples=samples, split=split)
    dev_names = set(split["dev"])
    if any(sample.name not in dev_names for sample in dev_samples):
        raise AssertionError("non-development scene leaked into the evaluation")
    samples_by_name = {sample.name: sample for sample in samples}
    hit_iou = float(config["evaluation"]["hit_iou"])
    noise_seed = int(config.get("degradation", {}).get("seed", config["seed"]))
    print(
        f"Loaded {len(samples)} files -> {split['n_unique_scenes']} unique scenes; "
        f"dev={len(dev_samples)} test={len(split['test'])} (test not read)"
    )

    clean_rows: list[dict] = []
    by_baseline: dict[str, list[dict]] = {}
    summaries: dict[str, dict] = {}
    for name, runner, settings in baseline_targets(config):
        params = baseline_parameters(name, settings)
        rows = [
            run_one(name, runner, sample, params, hit_iou, noise_seed=noise_seed)
            for sample in dev_samples
        ]
        by_baseline[name] = rows
        summaries[name] = summarize(rows, hit_iou)
        clean_rows.extend(rows)
        summary = summaries[name]
        print(
            f"{name:7s} mean IoU={summary['mean_iou']:.4f} "
            f"std={summary['std_iou']:.4f} hit@0.5={summary['hit_rate']:.3f} "
            f"{summary['mean_ms']:.2f} ms/image"
        )

    output = config["output"]
    write_per_image_csv(clean_rows, data.PROJECT_ROOT / output["results_csv"])
    write_summary_markdown(
        summaries,
        data.PROJECT_ROOT / output["summary_md"],
        split,
        config,
    )
    write_experiment_log(
        summaries,
        config,
        data.PROJECT_ROOT / output["log_csv"],
        split,
    )
    save_example_figure(
        by_baseline,
        summaries,
        samples_by_name,
        data.PROJECT_ROOT / output["figure"],
    )
    print("Wrote results CSV, summary, experiment log and example figure.")

    if args.skip_noise:
        return 0

    conditions = condition_grid(config)
    targets = baseline_targets(config) + extra_targets(config)
    run_rows = evaluate_conditions(
        targets, dev_samples, conditions, hit_iou, noise_seed, args.workers
    )
    condition_summaries = summarize_conditions(run_rows, hit_iou)

    write_per_image_csv(run_rows, data.PROJECT_ROOT / output["robustness_csv"])
    write_robustness_markdown(
        targets,
        conditions,
        condition_summaries,
        split,
        config,
        data.PROJECT_ROOT / output["robustness_md"],
        noise_seed,
    )
    write_robustness_log(
        targets,
        conditions,
        condition_summaries,
        config,
        data.PROJECT_ROOT / output["log_csv"],
        split,
        noise_seed,
    )
    save_robustness_figure(
        targets,
        conditions,
        condition_summaries,
        data.PROJECT_ROOT / output["robustness_figure"],
    )
    for name in [target[0] for target in targets]:
        line = [f"{name:10s}"]
        for condition in conditions:
            summary = condition_summaries[
                (name, condition["noise"], condition["level"])
            ]
            line.append(f"{condition['name']}: {summary['mean_iou']:.4f}")
        print(" | ".join(line))
    print(
        f"Wrote robustness CSV ({len(run_rows)} rows), table, "
        f"{len(targets) * (len(conditions) - 1)} log rows and figure."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
