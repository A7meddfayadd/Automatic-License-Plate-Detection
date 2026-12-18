"""Tune the final pipeline and run its ablations on the development split.

Run with ``python -m src.final_study``.

Part 1, tuning: one factor at a time from a fixed reference configuration. Each
factor keeps the value with the best mean IoU before the next one is tried.
Part 2, ablations: every row changes exactly one thing in the chosen
configuration and answers one question (with or without smoothing, spatial or
frequency-domain smoothing, Sobel or LoG, thresholds, morphology, ...).

Metric: IoU of the single returned box against the best reference box. The kernel
size of the smoothing filter is judged on the mean of the clean photos and the same
photos with Gaussian noise (sigma 20, close to the 95th percentile of the noise
measured in the dataset), because removing noise is the purpose of that stage; on
clean photos alone sizes 1 and 3 are within 0.003 of each other. All other factors
are judged on the clean photos. The test split is never read.

Outputs: ``configs/final.yaml`` (chosen configuration) and, under
``experiments/``, ``final_study_dev.csv``, ``final_study_results.md``,
``W13-FINAL-*`` rows in ``experiment_log.csv`` and ``figures/final_01_study.png``.
"""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import partial

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from . import data, enhancement_study, metrics, pipeline

SEED = 42
HIT_IOU = 0.5
NOISE_SIGMA = 20.0
AUTHOR = "haneen (final pipeline integration)"
CONFIG_PATH = data.PROJECT_ROOT / "configs" / "final.yaml"
EXPERIMENTS = data.PROJECT_ROOT / "experiments"
SUMMARY_CSV = EXPERIMENTS / "final_study_dev.csv"
RESULTS_MD = EXPERIMENTS / "final_study_results.md"
FIGURE = EXPERIMENTS / "figures" / "final_01_study.png"
RUN_PREFIX = "W13-FINAL-"

REFERENCE = {
    "impulse_limit": 0.003,
    "smoothing": "gaussian",
    "smooth_size": 3,
    "edge": "sobel_x",
    "threshold": "otsu",
    "close_widths": [15],
    "close_height": 3,
    "shape": "rect",
    "open_size": 3,
    "fill_holes": False,
    "pad_y": 0.0,
}
FACTORS = (
    ("smooth_size", (1, 3, 5)),
    ("threshold", ("global", "otsu", "adaptive")),
    ("close_widths", ([9], [15], [21], [9, 15], [9, 15, 21], [9, 15, 21, 31])),
    ("close_height", (1, 3, 5)),
    ("shape", ("rect", "ellipse", "cross")),
    ("fill_holes", (False, True)),
    ("pad_y", (0.0, 0.05, 0.1, 0.15)),
)
ABLATIONS = (
    ("Does smoothing help?", "no smoothing", {"smoothing": "none", "smooth_size": 3}),
    ("Spatial or frequency-domain smoothing?", "frequency-domain Gaussian",
     {"smoothing": "frequency", "smooth_size": 3}),
    ("Which spatial filter?", "median 3x3", {"smoothing": "median", "smooth_size": 3}),
    ("Which spatial filter?", "mean 3x3", {"smoothing": "mean", "smooth_size": 3}),
    ("Which edge detector?", "Sobel magnitude", {"edge": "sobel"}),
    ("Which edge detector?", "Prewitt magnitude", {"edge": "prewitt"}),
    ("Which edge detector?", "Roberts magnitude", {"edge": "roberts"}),
    ("Which edge detector?", "Laplacian", {"edge": "laplacian"}),
    ("Which edge detector?", "LoG", {"edge": "log"}),
    ("Which edge detector?", "vertical line mask", {"edge": "line"}),
    ("Does morphology help?", "no morphology", {"grouping": "none"}),
    ("Closing or edge linking?", "row-wise edge linking", {"grouping": "linking"}),
    ("Closing then opening, or the reverse?", "opening then closing",
     {"order": "open-close"}),
    ("How is the box chosen?", "largest candidate", {"selection": "largest"}),
    ("Which score term matters?", "score without aspect",
     {"terms": ("size", "position", "contrast")}),
    ("Which score term matters?", "score without size",
     {"terms": ("aspect", "position", "contrast")}),
    ("Which score term matters?", "score without position",
     {"terms": ("aspect", "size", "contrast")}),
    ("Which score term matters?", "score without contrast",
     {"terms": ("aspect", "size", "position")}),
)


def score_scene(task: tuple[int, data.Sample], configs: list[dict],
                noisy: bool) -> list[tuple[float, float, float]]:
    """Clean IoU, IoU under noise (or NaN) and time (ms) per configuration."""
    index, sample = task
    gray = data.load_image(sample.image_path, color=False)
    noise = data.degrade_image(gray, "gaussian", NOISE_SIGMA, seed=SEED + index)

    def iou(image: np.ndarray, config: dict) -> float:
        """IoU of the box returned for one image."""
        boxes = pipeline.pipeline_final(image, **config).boxes
        return metrics.best_box_iou(boxes[0] if len(boxes) else None, sample.boxes)[0]

    results = []
    for config in configs:
        begin = time.perf_counter()
        clean = iou(gray, config)
        elapsed = (time.perf_counter() - begin) * 1000.0
        results.append((clean, iou(noise, config) if noisy else np.nan, elapsed))
    return results


def evaluate(pool: ProcessPoolExecutor, samples: list[data.Sample],
             configs: list[dict], noisy: bool = False) -> list[dict]:
    """Mean, deviation, hit rate and time of each configuration."""
    work = partial(score_scene, configs=configs, noisy=noisy)
    table = np.asarray(list(pool.map(work, enumerate(samples), chunksize=4)))
    return [
        {
            "n_images": len(samples),
            "mean_iou": float(table[:, i, 0].mean()),
            "std_iou": float(table[:, i, 0].std()),
            "hit_rate": float(np.mean(table[:, i, 0] >= HIT_IOU)),
            "mean_iou_noise": float(table[:, i, 1].mean()),
            "ms_per_image": float(table[:, i, 2].mean()),
        }
        for i in range(len(configs))
    ]


def noise_text(row: dict) -> str:
    """IoU under noise for the tables, ``-`` where it was not measured."""
    return "-" if np.isnan(row["mean_iou_noise"]) else f"{row['mean_iou_noise']:.4f}"


def tune(pool: ProcessPoolExecutor, samples: list[data.Sample]) -> tuple[list[dict], dict]:
    """One-factor-at-a-time sweep; returns every row and the chosen configuration."""
    best = dict(REFERENCE)
    rows = []
    for factor, values in FACTORS:
        noisy = factor == "smooth_size"
        scores = evaluate(pool, samples, [{**best, factor: v} for v in values], noisy)
        goal = [(r["mean_iou"] + r["mean_iou_noise"]) / 2 if noisy else r["mean_iou"]
                for r in scores]
        top = max(range(len(values)), key=lambda i: (goal[i], scores[i]["hit_rate"]))
        for i, value in enumerate(values):
            rows.append({"part": "tuning", "question": factor, "variant": str(value),
                         "kept": int(i == top), **scores[i]})
            print(f"  {factor}={value}: {scores[i]['mean_iou']:.4f}")
        best[factor] = values[top]
    return rows, best


def ablate(pool: ProcessPoolExecutor, samples: list[data.Sample], best: dict) -> list[dict]:
    """Chosen configuration first, then one change per row."""
    configs = [best, *({**best, **change} for _, _, change in ABLATIONS)]
    scores = evaluate(pool, samples, configs, noisy=True)
    labels = [("-", "final configuration"), *((q, v) for q, v, _ in ABLATIONS)]
    return [{"part": "ablation", "question": question, "variant": variant,
             "kept": int(i == 0), **scores[i]}
            for i, (question, variant) in enumerate(labels)]


def write_csv(rows: list[dict]) -> None:
    """Every tuning and ablation row."""
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.4f}" if isinstance(v, float) else v
                             for k, v in row.items()})


def write_config(best: dict) -> None:
    """Save the chosen configuration for ``src.run_pipeline`` and the demo."""
    header = ("# Final pipeline (src.pipeline.pipeline_final), selected on the development\n"
              "# split by `python -m src.final_study`. Do not edit after the test run.\n")
    body = yaml.safe_dump({"pipeline": "pipeline_final", "seed": SEED, "settings": best},
                          sort_keys=False, default_flow_style=None)
    CONFIG_PATH.write_text(header + body, encoding="utf-8")


def write_log(rows: list[dict]) -> None:
    """One log row per configuration, metric = mean IoU of the returned box."""
    date = datetime.now().astimezone().isoformat(timespec="seconds")
    log_rows = []
    for row in rows:
        slug = "".join(c if c.isalnum() else "-" for c in row["variant"].upper()).strip("-")
        slug = "-".join(part for part in slug.split("-") if part)
        part = "ABL" if row["part"] == "ablation" else "TUNE-" + row["question"].upper()
        log_rows.append({
            "run_id": f"{RUN_PREFIX}{part}-{slug}".replace("_", ""),
            "date": date,
            "author": AUTHOR,
            "pipeline": "pipeline_final",
            "stage": row["part"],
            "method": row["variant"],
            "parameters": f"{row['question']}; everything else fixed",
            "seed": SEED,
            "processing_time_s": f"{row['ms_per_image'] * row['n_images'] / 1000:.3f}",
            "metric_name": "mean_box_iou_dev",
            "metric_value": f"{row['mean_iou']:.4f}",
            "notes": f"dev split; {row['n_images']} unique scenes; single returned box; "
                     f"hit@0.5={row['hit_rate']:.3f}; IoU at sigma 20: {noise_text(row)}; "
                     f"{'kept' if row['kept'] else 'not kept'}",
        })
    if len({r["run_id"] for r in log_rows}) != len(log_rows):
        raise ValueError("duplicate run_id in the final study")
    enhancement_study.upsert_log(log_rows)


def plot(rows: list[dict]) -> None:
    """Tuning curves on the left, ablation bars on the right."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4))
    for axis, part in zip(axes, ("tuning", "ablation")):
        group = [r for r in rows if r["part"] == part][::-1]
        labels = [f"{r['question']} = {r['variant']}" if part == "tuning" else r["variant"]
                  for r in group]
        colors = ["tab:green" if r["kept"] else "tab:blue" for r in group]
        bars = axis.barh(range(len(group)), [r["mean_iou"] for r in group], color=colors)
        axis.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
        axis.set_yticks(range(len(group)), labels, fontsize=8)
        axis.set_xlabel("mean IoU (dev, single box)")
        axis.set_title("tuning, one factor at a time (green = kept)" if part == "tuning"
                       else "ablations around the final configuration (green)")
        axis.grid(axis="x", alpha=0.3)
        axis.margins(x=0.12)
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=120)
    plt.close(fig)


def write_md(rows: list[dict], best: dict, n_scenes: int) -> None:
    """Tuning table, ablation table and the chosen configuration."""
    lines = [
        "# Week 13 - final pipeline: tuning and ablations (development split)",
        "",
        f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}  ",
        f"Development scenes: {n_scenes}; test split not read.  ",
        "Command: `python -m src.final_study`  ",
        "Metric: IoU of the single returned box against the best reference box.  ",
        "`smooth_size` is judged on the mean of the clean and the noisy column, every "
        "other factor on the clean column.",
        "",
        "## Tuning, one factor at a time",
        "",
        "| Factor | Value | Mean IoU | IoU, noise sigma 20 | Hit@0.5 | Kept |",
        "|---|---|---:|---:|---:|---|",
    ]
    for r in rows:
        if r["part"] == "tuning":
            lines.append(f"| {r['question']} | {r['variant']} | {r['mean_iou']:.4f} | "
                         f"{noise_text(r)} | {r['hit_rate']:.3f} | "
                         f"{'yes' if r['kept'] else ''} |")
    ablations = [r for r in rows if r["part"] == "ablation"]
    base = ablations[0]["mean_iou"]
    lines += ["", "## Ablations", "",
              "| Question | Variant | Mean IoU | Change | IoU, noise sigma 20 | Hit@0.5 |",
              "|---|---|---:|---:|---:|---:|"]
    for r in ablations:
        lines.append(f"| {r['question']} | {r['variant']} | {r['mean_iou']:.4f} | "
                     f"{r['mean_iou'] - base:+.4f} | {noise_text(r)} | "
                     f"{r['hit_rate']:.3f} |")
    lines += ["", "## Chosen configuration (`configs/final.yaml`)", "", "```yaml",
              yaml.safe_dump(best, sort_keys=False, default_flow_style=None).rstrip(), "```",
              "", "![Study](figures/final_01_study.png)", ""]
    RESULTS_MD.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Tune, ablate and save the final configuration."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=6, help="parallel processes")
    args = parser.parse_args(argv)
    samples = data.discover_samples()
    split = data.ensure_split(samples, seed=SEED)
    dev = data.get_split_samples("dev", samples=samples, split=split)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows, best = tune(pool, dev)
        rows += ablate(pool, dev, best)
    write_csv(rows)
    write_config(best)
    write_log(rows)
    plot(rows)
    write_md(rows, best, len(dev))
    print(f"Final configuration: {best}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
