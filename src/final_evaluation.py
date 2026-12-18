"""Final evaluation: noise levels with several seeds, and the held-out test set.

    python -m src.final_evaluation noise    # development split, 3 levels x 3 seeds
    python -m src.final_evaluation test     # test split, once, after all tuning

``noise`` degrades every development scene at three levels of Gaussian and of
salt-and-pepper noise with three random seeds and reports mean +/- standard
deviation of the mean IoU over the seeds. Pipelines: the two baselines,
Pipeline B and the final pipeline.

``test`` scores the two baselines and the final pipeline on the 90 test scenes
with the configuration saved in ``configs/final.yaml``. Nothing may be tuned
after it: the results file also stores the SHA-256 of that configuration, and the
command refuses to score a different one.

Every pipeline is scored on the one box it returns (the first for Pipeline B).

Outputs under ``experiments/``: ``final_noise_dev.csv`` / ``.md``,
``final_test_per_image.csv``, ``final_test_results.md``, ``W13-*`` log rows and
the figures ``final_02_noise.png`` and ``final_03_test.png``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import data, enhancement_study, evaluate, metrics, pipeline, run_pipeline

SEED = 42
SEEDS = (42, 43, 44)
HIT_IOU = 0.5
AUTHOR = "haneen (final pipeline integration)"
EXPERIMENTS = data.PROJECT_ROOT / "experiments"
FIGURES = EXPERIMENTS / "figures"
NOISE_CSV = EXPERIMENTS / "final_noise_dev.csv"
NOISE_MD = EXPERIMENTS / "final_noise_results.md"
TEST_CSV = EXPERIMENTS / "final_test_per_image.csv"
TEST_MD = EXPERIMENTS / "final_test_results.md"
NOISE_LEVELS = (
    ("gaussian", (10.0, 20.0, 30.0)),
    ("salt_pepper", (0.02, 0.05, 0.10)),
)


def runners() -> dict:
    """Name -> function(gray) for the pipelines compared here."""
    config = evaluate.load_config(data.PROJECT_ROOT / "configs" / "baselines.yaml")
    trivial = evaluate.baseline_parameters("trivial", config["baselines"]["trivial"])
    simple = evaluate.baseline_parameters("simple", config["baselines"]["simple"])
    final = run_pipeline.load_settings()
    return {
        "trivial": lambda gray: pipeline.trivial_threshold(gray, **trivial),
        "simple": lambda gray: pipeline.simple_otsu_opening(gray, **simple),
        "pipeline_b": pipeline.pipeline_b,
        "final": lambda gray: pipeline.pipeline_final(gray, **final),
    }


def first_box(result) -> np.ndarray | None:
    """The single box a pipeline stands for: its first one, or ``None``."""
    boxes = evaluate.boxes_from_result(result)
    return boxes[0] if len(boxes) else None


def noise_scene(task: tuple[int, data.Sample]) -> list[tuple]:
    """IoU of every pipeline on one scene for every noise type, level and seed."""
    index, sample = task
    clean = data.load_image(sample.image_path, color=False)
    images = [("clean", 0.0, SEED, clean)]
    for noise, levels in NOISE_LEVELS:
        for level in levels:
            for seed in SEEDS:
                noisy = data.degrade_image(clean, noise, level, seed=1000 * seed + index)
                images.append((noise, level, seed, noisy))
    rows = []
    for name, runner in runners().items():
        for noise, level, seed, image in images:
            box = first_box(runner(image))
            rows.append((name, noise, level, seed,
                         metrics.best_box_iou(box, sample.boxes)[0]))
    return rows


def run_noise(samples: list[data.Sample], workers: int) -> list[dict]:
    """Mean IoU per seed, then mean and deviation over the seeds."""
    scores: dict[tuple, list[float]] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for rows in pool.map(noise_scene, enumerate(samples), chunksize=2):
            for name, noise, level, seed, iou in rows:
                scores.setdefault((name, noise, level, seed), []).append(iou)
    summary: dict[tuple, dict] = {}
    for (name, noise, level, _), values in scores.items():
        entry = summary.setdefault((name, noise, level), {"iou": [], "hit": []})
        entry["iou"].append(float(np.mean(values)))
        entry["hit"].append(float(np.mean(np.asarray(values) >= HIT_IOU)))
    return [
        {"pipeline": name, "noise": noise, "level": level, "n_images": len(samples),
         "n_seeds": len(entry["iou"]), "mean_iou": float(np.mean(entry["iou"])),
         "std_over_seeds": float(np.std(entry["iou"])),
         "hit_rate": float(np.mean(entry["hit"]))}
        for (name, noise, level), entry in summary.items()
    ]


def write_rows(rows: list[dict], path) -> None:
    """CSV with four decimals."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.4f}" if isinstance(v, float) else v
                             for k, v in row.items()})


def log(rows: list[dict]) -> None:
    """Upsert rows that already hold run_id, method, parameters, metric and notes."""
    date = datetime.now().astimezone().isoformat(timespec="seconds")
    enhancement_study.upsert_log([{"date": date, "author": AUTHOR, "seed": SEED, **row}
                                  for row in rows])


def level_text(noise: str, level: float) -> str:
    """``clean``, ``gaussian 20`` or ``salt-pepper 5%``."""
    if noise == "clean":
        return "clean"
    return f"gaussian {level:g}" if noise == "gaussian" else f"salt-pepper {level:.0%}"


def noise_main(samples: list[data.Sample], workers: int) -> None:
    """Run the noise study on the development split and write its outputs."""
    rows = run_noise(samples, workers)
    write_rows(rows, NOISE_CSV)
    log([{
        "run_id": f"W13-NOISE-{r['pipeline']}-{level_text(r['noise'], r['level'])}"
                  .upper().replace(" ", "").replace("%", "PCT").replace("_", ""),
        "pipeline": r["pipeline"], "stage": "robustness_3_seeds",
        "method": level_text(r["noise"], r["level"]),
        "parameters": f"seeds={SEEDS if r['noise'] != 'clean' else '-'}",
        "processing_time_s": "", "metric_name": "mean_box_iou_dev",
        "metric_value": f"{r['mean_iou']:.4f}",
        "notes": f"dev split; {r['n_images']} unique scenes; single box; "
                 f"std over seeds {r['std_over_seeds']:.4f}; hit@0.5={r['hit_rate']:.3f}",
    } for r in rows])
    conditions = [("clean", 0.0)] + [(n, v) for n, levels in NOISE_LEVELS for v in levels]
    find = {(r["pipeline"], r["noise"], r["level"]): r for r in rows}
    names = list(dict.fromkeys(r["pipeline"] for r in rows))
    lines = [
        "# Week 13 - final pipeline under noise, 3 levels x 3 seeds (development split)", "",
        f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}  ",
        f"Development scenes: {len(samples)}; seeds {SEEDS}; test split not read.  ",
        "Command: `python -m src.final_evaluation noise`  ",
        "Each cell: mean IoU of the single returned box, +/- standard deviation over "
        "the three noise seeds.", "",
        "| Pipeline | " + " | ".join(level_text(*c) for c in conditions) + " |",
        "|---|" + "---:|" * len(conditions),
    ]
    for name in names:
        cells = []
        for condition in conditions:
            r = find[(name, *condition)]
            cells.append(f"{r['mean_iou']:.4f}" if condition[0] == "clean" else
                         f"{r['mean_iou']:.4f} +/- {r['std_over_seeds']:.4f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "![Noise](figures/final_02_noise.png)", ""]
    NOISE_MD.write_text("\n".join(lines), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for axis, (noise, levels) in zip(axes, NOISE_LEVELS):
        for name in names:
            group = [find[(name, "clean", 0.0)], *(find[(name, noise, v)] for v in levels)]
            axis.errorbar([0.0, *levels], [r["mean_iou"] for r in group],
                          yerr=[r["std_over_seeds"] for r in group], marker="o",
                          capsize=3, label=name)
        axis.set_title(noise.replace("_", "-and-") + " noise")
        axis.set_xlabel("sigma (gray levels)" if noise == "gaussian" else "corrupted share")
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("mean IoU (dev), bars: std over 3 seeds")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "final_02_noise.png", dpi=120)
    plt.close(fig)


def config_digest() -> str:
    """SHA-256 of the final configuration file (line endings normalised)."""
    raw = run_pipeline.CONFIG_PATH.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def test_main(samples: list[data.Sample]) -> None:
    """Score the baselines and the final pipeline on the test split."""
    digest = config_digest()
    if TEST_MD.is_file() and digest not in TEST_MD.read_text(encoding="utf-8"):
        raise SystemExit("The test split was already used with another configuration; "
                         "tuning after the test run is not allowed.")
    rows = []
    timings: dict[str, list[float]] = {}
    for sample in samples:
        gray = data.load_image(sample.image_path, color=False)
        for name, runner in runners().items():
            if name == "pipeline_b":
                continue
            begin = time.perf_counter()
            result = runner(gray)
            elapsed = (time.perf_counter() - begin) * 1000.0
            box = first_box(result)
            x1, y1, x2, y2 = (int(v) for v in box) if box is not None else (0, 0, 0, 0)
            if name == "final":
                for stage, value in result.timings.items():
                    timings.setdefault(stage, []).append(value)
            rows.append({
                "image": sample.name, "pipeline": name, "found": int(box is not None),
                "x1": x1, "y1": y1, "x2": x2, "y2": y2, "box_area": (x2 - x1) * (y2 - y1),
                "n_plates": len(sample.boxes),
                "count_error": metrics.count_error(int(box is not None), len(sample.boxes)),
                "iou": metrics.best_box_iou(box, sample.boxes)[0], "ms": elapsed,
            })
    write_rows(rows, TEST_CSV)

    names = list(dict.fromkeys(r["pipeline"] for r in rows))
    lines = [
        "# Week 13 - held-out test set", "",
        f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}  ",
        f"Test scenes: {len(samples)}. Configuration SHA-256: `{digest}`  ",
        "Command: `python -m src.final_evaluation test`  ",
        "Metric: IoU of the single returned box against the best reference box.", "",
        "| Pipeline | Mean IoU | Std | Median | Hit@0.5 | Best image | Worst image | "
        "Mean count error | ms/image |",
        "|---|---:|---:|---:|---:|---|---|---:|---:|",
    ]
    log_rows = []
    for name in names:
        group = [r for r in rows if r["pipeline"] == name]
        ious = np.array([r["iou"] for r in group])
        best, worst = group[int(ious.argmax())], group[int(ious.argmin())]
        hit = float(np.mean(ious >= HIT_IOU))
        ms = float(np.mean([r["ms"] for r in group]))
        lines.append(
            f"| {name} | {ious.mean():.4f} | {ious.std():.4f} | {np.median(ious):.4f} | "
            f"{hit:.3f} | {best['image']} ({best['iou']:.3f}) | "
            f"{worst['image']} ({worst['iou']:.3f}) | "
            f"{np.mean([r['count_error'] for r in group]):.3f} | {ms:.1f} |")
        log_rows.append({
            "run_id": f"W13-TEST-{name.upper()}", "pipeline": name, "stage": "test",
            "method": "frozen configuration",
            "parameters": f"configs/final.yaml sha256 {digest[:12]}"
            if name == "final" else "configs/baselines.yaml",
            "processing_time_s": f"{ms * len(group) / 1000:.3f}",
            "metric_name": "mean_box_iou_test", "metric_value": f"{ious.mean():.4f}",
            "notes": f"test split; {len(group)} unique scenes; std {ious.std():.4f}; "
                     f"hit@0.5={hit:.3f}; no tuning after this run"})
    log(log_rows)
    lines += ["", "## Time per stage, final pipeline", "", "| Stage | Mean ms |", "|---|---:|"]
    lines += [f"| {stage} | {np.mean(values):.1f} |" for stage, values in timings.items()]
    lines += ["", "Every test image with its box is in `final_test_per_image.csv`.", "",
              "![Test](figures/final_03_test.png)", ""]
    TEST_MD.write_text("\n".join(lines), encoding="utf-8")
    plot_test(rows, samples)


def plot_test(rows: list[dict], samples: list[data.Sample]) -> None:
    """Sorted IoU curves of the three pipelines, and four example results."""
    names = list(dict.fromkeys(r["pipeline"] for r in rows))
    final = sorted((r for r in rows if r["pipeline"] == "final"), key=lambda r: -r["iou"])
    fig = plt.figure(figsize=(15, 4.2))
    grid = fig.add_gridspec(1, 5, width_ratios=(1.5, 1, 1, 1, 1))
    axis = fig.add_subplot(grid[0])
    for name in names:
        ious = sorted((r["iou"] for r in rows if r["pipeline"] == name), reverse=True)
        axis.plot(np.arange(1, len(ious) + 1), ious, label=name)
    axis.axhline(HIT_IOU, color="gray", linestyle=":")
    axis.set_xlabel("test scenes, best to worst")
    axis.set_ylabel("IoU")
    axis.legend(fontsize=8)
    axis.grid(alpha=0.3)
    by_name = {s.name: s for s in samples}
    for column, position in enumerate((0, len(final) // 4, len(final) // 2, -1), start=1):
        row = final[position]
        sample = by_name[row["image"]]
        marked = run_pipeline.run(sample.image_path)["output"]
        panel = fig.add_subplot(grid[column])
        panel.imshow(marked)
        for x1, y1, x2, y2 in sample.boxes:
            panel.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                          edgecolor="lime", linewidth=1.5))
        panel.set_title(f"{row['image']}\nIoU {row['iou']:.2f}", fontsize=9)
        panel.axis("off")
    fig.suptitle("Test set: IoU per scene; best, quartile, median and worst scene "
                 "(green = reference, red = final pipeline)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "final_03_test.png", dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """Run one of the two evaluations."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=("noise", "test"))
    parser.add_argument("--workers", type=int, default=6, help="parallel processes (noise)")
    args = parser.parse_args(argv)
    samples = data.discover_samples()
    split = data.ensure_split(samples, seed=SEED)
    name = "dev" if args.part == "noise" else "test"
    selected = data.get_split_samples(name, samples=samples, split=split)
    print(f"{args.part}: {len(selected)} {name} scenes")
    if args.part == "noise":
        noise_main(selected, args.workers)
        print(NOISE_MD.read_text(encoding="utf-8"))
    else:
        test_main(selected)
        print(TEST_MD.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
