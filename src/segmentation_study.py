"""Week-11 segmentation study v2 on the frozen development split.

Run: ``python -m src.segmentation_study``  (about 2-4 minutes on a laptop CPU)

Question: how much of the gap between the first segmentation study (mean IoU
0.08-0.12) and the temporary stand-in edge mask (0.2445) comes from smoothing,
from the edge direction, from the threshold and from the box-area limit?

Fixed for every variant (so only the factor under test changes):
    * the same 209 development scenes, grayscale, in the same order;
    * morphology pinned to ``close 15x3, open 3x3, max_area 20000`` through
      ``morphology_study.localize_mask`` (``max_area`` 0 = no limit, used only
      by the Block-A cells that test the limit itself);
    * every edge map scaled to 0-255 by its own peak;
    * scoring with ``metrics.best_box_iou`` (hit = IoU >= 0.5).

Block A (12 variants, Otsu): edge map {Sobel magnitude, |gx|, |gy|}
x smoothing {none, Gaussian 3x3} x max_area {none, 20000}.
Block B (60 variants, Gaussian 3x3, max_area 20000): for each edge map the
global thresholds T = 20..120 (8 values) and adaptive-mean thresholds with
block {11, 31, 61} x C {-20, -10, -5, +2} (12 settings).

Reference variant: |gx| -> Gaussian 3x3 first -> Otsu -> max_area 20000, the
intended Pipeline A stage. Every other variant is compared with it by a paired
bootstrap (seed 42, 2000 resamples; the same resampled image indices are used
for every variant).

Test-split rule: this module never lists the image directory, never hashes an
image and never reads a test scene. It reads the committed split file, builds
samples for the ``dev`` names only and loads pixels through a guard that raises
if a name outside ``dev`` is requested. There is no ``--split`` option.

Outputs (new file names; nothing from the first study is overwritten):
    * ``experiments/segmentation_study2_dev.csv``           one row per variant
    * ``experiments/segmentation_study2_per_image_dev.csv`` IoU per image and variant
    * ``experiments/segmentation_results_v2.md``            tables, sanity checks, caveats
    * ``experiments/figures/seg2_01_factorial.png``         Block A
    * ``experiments/figures/seg2_02_global_threshold.png``  IoU against global T
    * ``experiments/figures/seg2_03_adaptive_grid.png``     adaptive block x C
    * ``experiments/experiment_log.csv``                    ``W11-SEG2-*`` rows only
      (appended or replaced; every other row is kept byte for byte)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from . import data, enhancement, metrics, morphology_study, segmentation

# --------------------------------------------------------------------------
# Fixed settings (recorded in every output)
# --------------------------------------------------------------------------

SEED = 42
N_BOOT = 2000
HIT_IOU = 0.5
AUTHOR = "malak (Segmentation Engineer)"
RUN_PREFIX = "W11-SEG2-"
PIPELINE = "Pipeline A segmentation stage"
# Pinned morphology (Habiba's chosen configuration); max_area is overridden to
# 0 (no limit) only by the Block-A cells that test the limit.
MORPH = {"close_w": 15, "close_h": 3, "open_k": 3, "max_area": 20000}
SMOOTH_KSIZE = 3
EDGE_MAPS = ("magnitude", "gx", "gy")
GLOBAL_T = (20, 30, 40, 50, 60, 80, 100, 120)
ADAPTIVE_BLOCKS = (11, 31, 61)
ADAPTIVE_C = (-20, -10, -5, 2)

LEGACY_ID = "A-MAG-RAW-OTSU-MANONE"      # the first study's best-known Otsu cell
REFERENCE_ID = "A-GX-G3-OTSU-MA20000"    # intended Pipeline A stage
SANITY_LEGACY = 0.0819                   # first study, Sobel magnitude + Otsu
SANITY_STAND_IN = 0.2445                 # morphology study, stand-in edge mask
TOL_LEGACY = 0.0005
TOL_STAND_IN = 0.002

LOG_FIELDS = ["run_id", "date", "author", "pipeline", "stage", "method",
              "parameters", "seed", "processing_time_s", "metric_name",
              "metric_value", "notes"]

OUT_CSV = "segmentation_study2_dev.csv"
OUT_PER_IMAGE = "segmentation_study2_per_image_dev.csv"
OUT_MD = "segmentation_results_v2.md"
OUT_FIGURES = ("seg2_01_factorial.png", "seg2_02_global_threshold.png",
               "seg2_03_adaptive_grid.png")

# Figure colours: validated categorical slots 1-3 (fixed order), text inks.
SERIES = {"magnitude": "#257de0", "gx": "#f47230", "gy": "#00b894"}
EDGE_LABEL = {"magnitude": "Sobel magnitude", "gx": "|gx| (vertical edges)",
              "gy": "|gy| (horizontal edges)"}
INK, INK_SOFT, GRID = "#191919", "#666666", "#e6e6e6"


# --------------------------------------------------------------------------
# Strict dev-only data access
# --------------------------------------------------------------------------

def load_dev_samples(split_path: Path, raw_dir: Path):
    """Build samples for the ``dev`` names of the frozen split, nothing else.

    Only the split JSON and the dev annotation files are opened here. The image
    directory is never listed and no image is hashed.

    Returns:
        ``(samples, split, test_names)``; ``test_names`` is kept only so the
        pixel reader can refuse them.
    """
    split_path, raw_dir = Path(split_path), Path(raw_dir)
    if not split_path.is_file():
        raise FileNotFoundError(f"frozen split not found: {split_path}")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    for key in ("seed", "dev", "test"):
        if key not in split:
            raise ValueError(f"{split_path} has no '{key}' entry")
    if split["seed"] != SEED:
        raise ValueError(f"split seed {split['seed']} != {SEED}")
    dev_names = list(split["dev"])
    test_names = set(split["test"])
    if len(set(dev_names)) != len(dev_names):
        raise AssertionError("duplicate names in the dev split")
    if set(dev_names) & test_names:
        raise AssertionError("a scene appears in both dev and test")

    samples = []
    for name in sorted(dev_names):
        annotation = raw_dir / "ann" / f"{name}.json"
        if not annotation.is_file():
            raise FileNotFoundError(f"missing annotation for dev scene {name}")
        samples.append(data.Sample(
            name=name,
            image_path=raw_dir / "img" / name,
            annotation_path=annotation,
            boxes=data.load_boxes(annotation),
            group="",  # duplicate grouping needs hashing every image; not used here
        ))
    return samples, split, test_names


class DevOnlyReader:
    """Loads grayscale pixels, refusing any scene that is not a dev scene."""

    def __init__(self, dev_names, test_names):
        self.dev_names = frozenset(dev_names)
        self.test_names = frozenset(test_names)
        self.read_names: list[str] = []

    def gray(self, sample: data.Sample) -> np.ndarray:
        """Load a development image in gray; refuse any test image."""
        if (sample.name in self.test_names or sample.name not in self.dev_names
                or sample.image_path.name != sample.name):
            raise PermissionError(f"refusing to read non-dev image {sample.name}")
        self.read_names.append(sample.name)
        return data.load_image(sample.image_path, color=False)


# --------------------------------------------------------------------------
# Variants
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Variant:
    """One cell of the study."""

    block: str                      # "A" or "B"
    edge: str                       # magnitude / gx / gy
    smooth: bool                    # Gaussian 3x3 before the edge detector
    threshold: str                  # otsu / global / adaptive
    params: tuple = ()              # (("T", 60),) or (("block", 31), ("C", -10))
    max_area: int = 20000           # 0 = no limit

    @property
    def variant_id(self) -> str:
        """Short identifier of this variant for the experiment log."""
        code = {"magnitude": "MAG", "gx": "GX", "gy": "GY"}[self.edge]
        p = dict(self.params)
        if self.threshold == "otsu":
            thr = "OTSU"
        elif self.threshold == "global":
            thr = f"GLOBAL-T{int(p['T'])}"
        else:
            thr = f"ADAPTIVE-B{int(p['block'])}-C{int(p['C']):+d}"
        area = f"MA{self.max_area}" if self.max_area else "MANONE"
        return f"{self.block}-{code}-{'G3' if self.smooth else 'RAW'}-{thr}-{area}"

    @property
    def label(self) -> str:
        """Readable description of this variant for the tables."""
        p = dict(self.params)
        thr = {"otsu": "Otsu",
               "global": f"global T={p.get('T')}",
               "adaptive": f"adaptive block={p.get('block')} C={p.get('C')}"}[self.threshold]
        smooth = "Gaussian 3x3" if self.smooth else "no smoothing"
        area = f"max_area {self.max_area}" if self.max_area else "no max_area"
        return f"{self.edge} | {smooth} | {thr} | {area}"


def build_variants() -> list[Variant]:
    """Block A (12) then Block B (60), in a fixed order."""
    variants: list[Variant] = []
    for edge in EDGE_MAPS:
        for smooth in (False, True):
            for max_area in (0, MORPH["max_area"]):
                variants.append(Variant("A", edge, smooth, "otsu", (), max_area))
    for edge in EDGE_MAPS:
        for t in GLOBAL_T:
            variants.append(Variant("B", edge, True, "global", (("T", t),), MORPH["max_area"]))
        for block in ADAPTIVE_BLOCKS:
            for c in ADAPTIVE_C:
                variants.append(Variant("B", edge, True, "adaptive",
                                        (("block", block), ("C", c)), MORPH["max_area"]))
    ids = [v.variant_id for v in variants]
    assert len(set(ids)) == len(ids) == 72, "variant grid must hold 72 distinct cells"
    return variants


def morph_config(max_area: int) -> dict:
    """The pinned morphology configuration with the variant's area limit."""
    return {**MORPH, "max_area": max_area}


# --------------------------------------------------------------------------
# Edge maps and masks
# --------------------------------------------------------------------------

def _scale_abs(response: np.ndarray) -> np.ndarray:
    """``|response|`` scaled so its own peak is 255 (rounded, uint8).

    The same arithmetic as ``segmentation.sobel_x_edge_map`` uses internally;
    here it builds the |gy| control map, which is not a pipeline candidate.
    """
    magnitude = np.abs(np.asarray(response, dtype=np.float64))
    peak = float(magnitude.max())
    if peak == 0.0:
        return np.zeros(magnitude.shape, dtype=np.uint8)
    return np.rint(magnitude * (255.0 / peak)).clip(0, 255).astype(np.uint8)


def edge_map_for(edge: str, image: np.ndarray) -> np.ndarray:
    """uint8 0-255 edge-strength image for one of the three compared maps."""
    if edge == "magnitude":
        return segmentation.edge_map("sobel", image)
    if edge == "gx":
        return segmentation.sobel_x_edge_map(image)
    if edge == "gy":
        return _scale_abs(segmentation.sobel_gradients(image)[1])
    raise ValueError(f"unknown edge map {edge!r}")


def make_mask(edges: np.ndarray, variant: Variant) -> np.ndarray:
    """0/255 mask: the variant's threshold applied to its edge map."""
    p = dict(variant.params)
    if variant.threshold == "otsu":
        return segmentation.otsu_threshold(edges)[1]
    if variant.threshold == "global":
        return segmentation.global_threshold(edges, int(p["T"]))
    if variant.threshold == "adaptive":
        return segmentation.adaptive_threshold(edges, block_size=int(p["block"]),
                                               c=float(p["C"]))
    raise ValueError(f"unknown threshold {variant.threshold!r}")


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

def evaluate(samples, reader: DevOnlyReader, variants: list[Variant]) -> dict:
    """Score every variant (and the stand-in) on every sample.

    Edge maps are computed once per (edge map, smoothing) and image and shared
    by all thresholds. ``ms_per_image`` covers smoothing + edge map + threshold
    + morphology (not image loading or scoring).
    """
    n, v_count = len(samples), len(variants)
    iou = np.zeros((n, v_count))
    foreground = np.zeros((n, v_count))
    no_box = np.zeros((n, v_count), dtype=bool)
    stand_in_iou = np.zeros(n)
    variant_seconds = np.zeros(v_count)
    normaliser_mismatches = 0

    keys = [(edge, smooth) for edge in EDGE_MAPS for smooth in (False, True)]
    started = time.perf_counter()
    for i, sample in enumerate(samples):
        gray = reader.gray(sample)

        smooth_started = time.perf_counter()
        smoothed = enhancement.gaussian_filter(gray, SMOOTH_KSIZE)
        smooth_seconds = time.perf_counter() - smooth_started

        edge_maps, edge_seconds = {}, {}
        for edge, smooth in keys:
            image = smoothed if smooth else gray
            t0 = time.perf_counter()
            edge_maps[(edge, smooth)] = edge_map_for(edge, image)
            edge_seconds[(edge, smooth)] = (time.perf_counter() - t0
                                            + (smooth_seconds if smooth else 0.0))

        # Sanity: the study's own scaling of gx equals the library function.
        local_gx = _scale_abs(segmentation.sobel_gradients(smoothed)[0])
        if not np.array_equal(local_gx, edge_maps[("gx", True)]):
            normaliser_mismatches += 1

        for j, variant in enumerate(variants):
            t0 = time.perf_counter()
            mask = make_mask(edge_maps[(variant.edge, variant.smooth)], variant)
            stages = morphology_study.localize_mask(mask, morph_config(variant.max_area))
            variant_seconds[j] += (time.perf_counter() - t0
                                   + edge_seconds[(variant.edge, variant.smooth)])
            box = stages["box"]
            iou[i, j] = metrics.best_box_iou(box, sample.boxes)[0]
            foreground[i, j] = np.count_nonzero(mask) / mask.size
            no_box[i, j] = box is None

        stand_box = morphology_study.localize(gray, morph_config(MORPH["max_area"]))["box"]
        stand_in_iou[i] = metrics.best_box_iou(stand_box, sample.boxes)[0]

        if (i + 1) % 25 == 0 or i + 1 == n:
            print(f"  {i + 1}/{n} images, {time.perf_counter() - started:.0f} s", flush=True)

    return {"iou": iou, "foreground": foreground, "no_box": no_box,
            "stand_in_iou": stand_in_iou, "ms_per_image": variant_seconds * 1000.0 / n,
            "normaliser_mismatches": normaliser_mismatches}


def summarise(results: dict, variants: list[Variant], reference_index: int) -> list[dict]:
    """One row per variant: score statistics, bootstrap CIs, paired delta."""
    iou = results["iou"]
    n = iou.shape[0]
    rng = np.random.default_rng(SEED)
    resample = rng.integers(0, n, size=(N_BOOT, n))   # shared by every variant
    reference = iou[:, reference_index]
    rows = []
    for j, variant in enumerate(variants):
        x = iou[:, j]
        mean_ci = np.percentile(x[resample].mean(axis=1), [2.5, 97.5])
        delta = x - reference
        delta_ci = np.percentile(delta[resample].mean(axis=1), [2.5, 97.5])
        p = dict(variant.params)
        rows.append({
            "variant_id": variant.variant_id,
            "block": variant.block,
            "edge_map": variant.edge,
            "smoothing": "gaussian3x3" if variant.smooth else "none",
            "threshold": variant.threshold,
            "global_T": p.get("T", ""),
            "adaptive_block": p.get("block", ""),
            "adaptive_C": p.get("C", ""),
            "close": f"{MORPH['close_w']}x{MORPH['close_h']}",
            "open": f"{MORPH['open_k']}x{MORPH['open_k']}",
            "max_area": variant.max_area,
            "n_images": n,
            "mean_iou": float(x.mean()),
            "std_iou": float(x.std()),
            "median_iou": float(np.median(x)),
            "hit_rate": float(np.mean(x >= HIT_IOU)),
            "ci_low": float(mean_ci[0]),
            "ci_high": float(mean_ci[1]),
            "delta_vs_reference": float(delta.mean()),
            "delta_ci_low": float(delta_ci[0]),
            "delta_ci_high": float(delta_ci[1]),
            "delta_ci_excludes_zero": int(delta_ci[0] > 0 or delta_ci[1] < 0),
            "no_box_rate": float(results["no_box"][:, j].mean()),
            "mean_foreground": float(results["foreground"][:, j].mean()),
            "ms_per_image": float(results["ms_per_image"][j]),
            "is_reference": int(variant.variant_id == REFERENCE_ID),
            "boot_seed": SEED,
            "n_boot": N_BOOT,
        })
    return rows


def sanity_checks(rows: list[dict], results: dict, n_images: int,
                  pinned_matches_chosen: bool, chosen_label: str,
                  reference_index: int) -> list[dict]:
    """Compare the run with the numbers from earlier studies; never raises."""
    by_id = {r["variant_id"]: r for r in rows}
    legacy = by_id[LEGACY_ID]["mean_iou"]
    reference = by_id[REFERENCE_ID]["mean_iou"]
    stand_in = float(results["stand_in_iou"].mean())
    differing = int(np.sum(np.abs(results["stand_in_iou"]
                                  - results["iou"][:, reference_index]) > 1e-12))

    def check(name, expected, observed, tol, note):
        """One row comparing an observed value with the expected one."""
        gap = observed - expected
        return {"name": name, "expected": expected, "observed": observed,
                "tolerance": tol, "gap": gap,
                "status": "OK" if abs(gap) <= tol else "DEVIATION", "note": note}

    return [
        check("Legacy cell reproduces the first study (Sobel magnitude, no smoothing, "
              "Otsu, no max_area)", SANITY_LEGACY, legacy, TOL_LEGACY,
              "first study reported 0.0819"),
        check("Reference variant matches the stand-in score (|gx|, Gaussian 3x3, Otsu, "
              "max_area 20000)", SANITY_STAND_IN, reference, TOL_STAND_IN,
              "morphology study reported 0.2445 (it truncates when scaling; this "
              "study rounds)"),
        check("Stand-in re-measured in this run equals the reference variant",
              stand_in, reference, TOL_STAND_IN,
              f"stand-in mean IoU measured now: {stand_in:.4f}; the two differ in "
              f"{differing} of {n_images} images. The only difference is scaling the "
              "edge map by truncation (stand-in) or by rounding (this study), which "
              "shifts some pixels by one gray level and can change Otsu's threshold "
              "and the selected box in a few scenes, so a small non-zero gap here is "
              "expected and is not by itself a bug"),
        check("Local |gx| scaling equals segmentation.sobel_x_edge_map (images "
              "that differ)", 0.0, float(results["normaliser_mismatches"]), 0.0,
              "must be 0"),
        check("Number of development scenes", 209.0, float(n_images), 0.0,
              "frozen split: 209 dev scenes"),
        {"name": "Pinned morphology equals the morphology study's chosen configuration",
         "expected": None, "observed": None, "tolerance": None, "gap": None,
         "status": "OK" if pinned_matches_chosen else "DEVIATION",
         "note": f"chosen in experiments/morphology_study_dev.csv: {chosen_label}"},
    ]


# --------------------------------------------------------------------------
# Output files
# --------------------------------------------------------------------------

def _fmt(value, digits=4):
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def write_summary_csv(path: Path, rows: list[dict]) -> None:
    """One row per variant, floats at 6 decimals."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v)
                             for k, v in row.items()})


def write_per_image_csv(path: Path, samples, variants, results: dict) -> None:
    """IoU for every dev image and variant (wide), plus the stand-in column."""
    header = ["image"] + [v.variant_id for v in variants] + ["standin_iou"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        for i, sample in enumerate(samples):
            writer.writerow([sample.name]
                            + [f"{results['iou'][i, j]:.6f}" for j in range(len(variants))]
                            + [f"{results['stand_in_iou'][i]:.6f}"])


def _log_rows(rows: list[dict], variants: list[Variant], date: str) -> list[dict]:
    """``W11-SEG2-*`` rows: every parameter is in ``parameters``."""
    log = []
    for row, variant in zip(rows, variants):
        parameters = "; ".join([
            f"edge_map={variant.edge}",
            f"smoothing={row['smoothing']}",
            f"threshold={variant.threshold}",
            *(f"{k}={v}" for k, v in variant.params),
            f"close={row['close']}", f"open={row['open']}",
            f"max_area={variant.max_area}",
            f"block={variant.block}",
            f"n_boot={N_BOOT}", f"boot_seed={SEED}",
        ])
        log.append({
            "run_id": RUN_PREFIX + variant.variant_id,
            "date": date,
            "author": AUTHOR,
            "pipeline": PIPELINE,
            "stage": f"segmentation study v2 block {variant.block}",
            "method": variant.label,
            "parameters": parameters,
            "seed": SEED,
            "processing_time_s": f"{row['ms_per_image'] * row['n_images'] / 1000:.3f}",
            "metric_name": "mean_bbox_iou_dev",
            "metric_value": f"{row['mean_iou']:.4f}",
            "notes": (f"dev split; n={row['n_images']}; std={row['std_iou']:.4f}; "
                      f"hit@0.5={row['hit_rate']:.3f}; "
                      f"95% CI [{row['ci_low']:.4f}, {row['ci_high']:.4f}]; "
                      f"delta vs reference {row['delta_vs_reference']:+.4f} "
                      f"[{row['delta_ci_low']:+.4f}, {row['delta_ci_high']:+.4f}]; "
                      "test split untouched"),
        })
    return log


def upsert_log(path: Path, new_rows: list[dict]) -> tuple[int, int]:
    """Replace ``W11-SEG2-*`` rows, append new ones, keep every other byte.

    The file is handled as bytes so the existing rows (and their line endings)
    are never re-encoded. New rows use the file's own line ending.

    Returns:
        ``(rows_kept_untouched, rows_written)``.
    """
    if path.is_file():
        text = path.read_bytes().decode("utf-8")
    else:
        text = ""
    newline = "\r\n" if "\r\n" in text else "\n"
    kept = [line for line in text.splitlines(keepends=True)
            if not line.startswith(RUN_PREFIX)]
    if not kept:
        header = io.StringIO()
        csv.writer(header, lineterminator=newline).writerow(LOG_FIELDS)
        kept = [header.getvalue()]
    if not kept[-1].endswith(("\n", "\r")):
        kept[-1] += newline
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=LOG_FIELDS, lineterminator=newline)
    writer.writerows(new_rows)
    path.write_bytes((("".join(kept)) + buffer.getvalue()).encode("utf-8"))
    return len(kept), len(new_rows)


# --------------------------------------------------------------------------
# Figures (static images: one light surface, fixed categorical order)
# --------------------------------------------------------------------------

def _style(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_SOFT, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_factorial(rows: list[dict], path: Path) -> None:
    """Block A: mean IoU with 95% CI for each smoothing x max_area condition."""
    block = [r for r in rows if r["block"] == "A"]
    conditions = [("none", 0), ("none", MORPH["max_area"]),
                  ("gaussian3x3", 0), ("gaussian3x3", MORPH["max_area"])]
    names = ["no smoothing\nno max_area", "no smoothing\nmax_area 20000",
             "Gaussian 3x3\nno max_area", "Gaussian 3x3\nmax_area 20000"]
    fig, ax = plt.subplots(figsize=(8.6, 4.8), facecolor="white")
    _style(ax)
    width, gap = 0.24, 0.02
    for k, edge in enumerate(EDGE_MAPS):
        xs, means, lows, highs = [], [], [], []
        for c, (smoothing, max_area) in enumerate(conditions):
            row = next(r for r in block if r["edge_map"] == edge
                       and r["smoothing"] == smoothing and r["max_area"] == max_area)
            xs.append(c + (k - 1) * (width + gap))
            means.append(row["mean_iou"])
            lows.append(row["mean_iou"] - row["ci_low"])
            highs.append(row["ci_high"] - row["mean_iou"])
        ax.bar(xs, means, width=width, color=SERIES[edge], label=EDGE_LABEL[edge],
               edgecolor="white", linewidth=1.5, zorder=2)
        ax.errorbar(xs, means, yerr=[lows, highs], fmt="none", ecolor=INK_SOFT,
                    elinewidth=1.2, capsize=3, zorder=3)
    # one selective label: the reference variant (|gx|, Gaussian 3x3, max_area 20000)
    ref = next(r for r in block if r["variant_id"] == REFERENCE_ID)
    ax.text(3.0, ref["mean_iou"] / 2, f"ref.\n{ref['mean_iou']:.3f}", ha="center",
            va="center", color="white", fontsize=8, zorder=4)
    top = max(r["ci_high"] for r in block)
    ax.set_ylim(0, max(top * 1.12, 0.05))
    ax.set_xticks(range(len(conditions)), names)
    ax.set_ylabel("Mean bounding-box IoU (dev, 95% bootstrap CI)", color=INK_SOFT)
    ax.set_title("Block A: edge map x smoothing x max_area (Otsu threshold)",
                 color=INK, fontsize=12, loc="left", pad=28)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3,
              fontsize=9, labelcolor=INK, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_global_threshold(rows: list[dict], path: Path) -> None:
    """Block B: mean IoU against the global threshold, one line per edge map."""
    fig, ax = plt.subplots(figsize=(8.6, 4.8), facecolor="white")
    _style(ax)
    ends = []
    for edge in EDGE_MAPS:
        series = sorted((r for r in rows if r["block"] == "B" and r["edge_map"] == edge
                         and r["threshold"] == "global"), key=lambda r: r["global_T"])
        xs = [r["global_T"] for r in series]
        ys = [r["mean_iou"] for r in series]
        ax.fill_between(xs, [r["ci_low"] for r in series], [r["ci_high"] for r in series],
                        color=SERIES[edge], alpha=0.12, linewidth=0)
        ax.plot(xs, ys, color=SERIES[edge], linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", markeredgewidth=1.5, label=EDGE_LABEL[edge])
        ends.append((ys[-1], edge, xs[-1]))
    # direct labels at the right end, nudged apart when they would collide
    span = max(e[0] for e in ends) - min(e[0] for e in ends) + 0.02
    placed = []
    for y, edge, x in sorted(ends):
        y_label = max(y, placed[-1] + 0.06 * span) if placed else y
        placed.append(y_label)
        ax.annotate(EDGE_LABEL[edge], xy=(x, y), xytext=(x + 3, y_label),
                    color=INK, fontsize=9, va="center")
    ax.set_xlim(left=GLOBAL_T[0] - 5, right=GLOBAL_T[-1] + 42)
    ax.set_xlabel("Global threshold T on the 0-255 edge map", color=INK_SOFT)
    ax.set_ylabel("Mean bounding-box IoU (dev, 95% CI band)", color=INK_SOFT)
    ax.set_title("Block B: global threshold tuning (Gaussian 3x3, max_area 20000)",
                 color=INK, fontsize=12, loc="left")
    ax.legend(frameon=False, loc="best", fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_adaptive_grid(rows: list[dict], path: Path) -> None:
    """Block B: adaptive-mean grid (block size x C), one panel per edge map."""
    cmap = LinearSegmentedColormap.from_list("one_hue", ["#e8f1fc", "#257de0", "#0b3d7a"])
    adaptive = [r for r in rows if r["block"] == "B" and r["threshold"] == "adaptive"]
    values = [r["mean_iou"] for r in adaptive]
    vmin, vmax = min(values), max(values)
    if vmax - vmin < 1e-9:
        vmax = vmin + 1e-9
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.8), facecolor="white", squeeze=False)
    for ax, edge in zip(axes[0], EDGE_MAPS):
        grid = np.zeros((len(ADAPTIVE_BLOCKS), len(ADAPTIVE_C)))
        for r in adaptive:
            if r["edge_map"] == edge:
                grid[ADAPTIVE_BLOCKS.index(int(r["adaptive_block"])),
                     ADAPTIVE_C.index(int(r["adaptive_C"]))] = r["mean_iou"]
        ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        for (a, b), value in np.ndenumerate(grid):
            dark = (value - vmin) / (vmax - vmin) > 0.55
            ax.text(b, a, f"{value:.3f}", ha="center", va="center", fontsize=9,
                    color="white" if dark else INK)
        ax.set_xticks(range(len(ADAPTIVE_C)), [f"{c:+d}" for c in ADAPTIVE_C])
        ax.set_yticks(range(len(ADAPTIVE_BLOCKS)), [str(b) for b in ADAPTIVE_BLOCKS])
        ax.set_xlabel("C (pixel > local mean - C)", color=INK_SOFT, fontsize=9)
        ax.set_title(EDGE_LABEL[edge], color=INK, fontsize=10, loc="left")
        ax.tick_params(colors=INK_SOFT, labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0][0].set_ylabel("block size", color=INK_SOFT, fontsize=9)
    fig.suptitle("Block B: adaptive-mean threshold, mean IoU (dev; shared colour scale)",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------
# Markdown report
# --------------------------------------------------------------------------

def _ci(row, key="mean"):
    if key == "mean":
        return f"{row['mean_iou']:.4f} [{row['ci_low']:.4f}, {row['ci_high']:.4f}]"
    star = "*" if row["delta_ci_excludes_zero"] else ""
    return (f"{row['delta_vs_reference']:+.4f} "
            f"[{row['delta_ci_low']:+.4f}, {row['delta_ci_high']:+.4f}]{star}")


def _git_revision(root: Path) -> str:
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                             capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "diff", "--quiet"], cwd=root, timeout=5)
        if rev.returncode != 0:
            return "unknown"
        return rev.stdout.strip() + ("+uncommitted changes" if dirty.returncode else "")
    except Exception:  # git missing or not a repository
        return "unknown"


def write_report(path: Path, rows: list[dict], checks: list[dict], context: dict) -> None:
    """Tables, sanity checks, reading guide and caveats."""
    by_id = {r["variant_id"]: r for r in rows}
    reference = by_id[REFERENCE_ID]
    best = max(rows, key=lambda r: (r["mean_iou"], r["hit_rate"]))
    ranked = sorted(rows, key=lambda r: (-r["mean_iou"], -r["hit_rate"]))
    rank = [r["variant_id"] for r in ranked].index(REFERENCE_ID) + 1
    better = [r for r in rows if r["delta_ci_excludes_zero"] and r["delta_vs_reference"] > 0]
    worse = [r for r in rows if r["delta_ci_excludes_zero"] and r["delta_vs_reference"] < 0]

    lines = [
        "# Week 11 - Segmentation study v2 (development split)", "",
        f"Generated: {context['date']}  ",
        f"Command: `python -m src.segmentation_study`  ",
        f"Code revision: {context['revision']}  ",
        f"Python {platform.python_version()}, NumPy {np.__version__}, "
        f"OpenCV {cv2.__version__}  ",
        f"Seed {SEED}; bootstrap {N_BOOT} resamples of the dev images (same resampled "
        "indices for every variant), percentile 95% intervals.", "",
        "## Test split", "",
        f"- Split file: `{context['split_name']}` (sha256 `{context['split_sha']}`), "
        f"seed {SEED}.",
        f"- Dev scenes loaded: {context['n_dev']}; images read: {context['n_read']}, "
        "all of them dev scenes.",
        f"- Test scenes in the split: {context['n_test']}; test images read, listed, "
        "hashed or scored: **0** (the loader builds samples from the dev names only and "
        "the pixel reader refuses any other name).", "",
        "## Fixed settings", "",
        "- Grayscale from `data.load_image(..., color=False)`; same 209 scenes, same order.",
        f"- Morphology pinned: close {MORPH['close_w']}x{MORPH['close_h']}, "
        f"open {MORPH['open_k']}x{MORPH['open_k']}, max_area {MORPH['max_area']} "
        "(0 = no limit only in the Block-A cells that test the limit); plate-shaped "
        "candidates: area >= 200, aspect 1.5-6 (`morphology.candidate_boxes` defaults).",
        f"- Smoothing where applied: `enhancement.gaussian_filter(gray, {SMOOTH_KSIZE})`.",
        "- Every edge map is scaled to 0-255 by its own peak (rounded).",
        "- Score: `metrics.best_box_iou`; hit rate at IoU >= 0.5; std is the population "
        "std (as in `evaluate.py`). `ms/image` = smoothing + edge map + threshold + "
        "morphology.",
        f"- Reference variant: `{REFERENCE_ID}` (|gx|, Gaussian 3x3, Otsu, max_area "
        f"{MORPH['max_area']}). `*` after a paired delta = its 95% interval excludes 0.", "",
        "## Sanity checks against earlier numbers", "",
        "| Check | Expected | Observed | Gap | Tolerance | Status |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for c in checks:
        if c["expected"] is None:
            lines.append(f"| {c['name']} | - | - | - | - | **{c['status']}** |")
        else:
            lines.append(f"| {c['name']} | {c['expected']:.4f} | {c['observed']:.4f} | "
                         f"{c['gap']:+.4f} | {c['tolerance']:.4f} | **{c['status']}** |")
    lines += [""]
    lines += [f"- {c['name']}: {c['note']}" for c in checks]
    deviations = [c for c in checks if c["status"] == "DEVIATION"]
    lines += ["", ("**Deviations: " + str(len(deviations)) + ".** Read the rows above "
                   "before using any number below.") if deviations
              else "No deviations: every check is inside its tolerance.", ""]

    lines += ["## Block A - edge map x smoothing x max_area (Otsu)", "",
              "| Edge map | Smoothing | max_area | Mean IoU [95% CI] | Std | Hit@0.5 | "
              "Delta vs reference [95% CI] | ms/image |",
              "|---|---|---:|---|---:|---:|---|---:|"]
    for r in (r for r in rows if r["block"] == "A"):
        mark = " **(reference)**" if r["is_reference"] else ""
        lines.append(f"| {r['edge_map']}{mark} | {r['smoothing']} | "
                     f"{r['max_area'] or 'none'} | {_ci(r)} | {r['std_iou']:.4f} | "
                     f"{r['hit_rate']:.3f} | {_ci(r, 'delta')} | {r['ms_per_image']:.1f} |")

    lines += ["", "## Block B - threshold tuning (Gaussian 3x3, max_area 20000)", ""]
    for edge in EDGE_MAPS:
        lines += [f"### {EDGE_LABEL[edge]}", "",
                  "| Threshold | Mean IoU [95% CI] | Std | Hit@0.5 | Foreground | "
                  "No box | Delta vs reference [95% CI] |",
                  "|---|---|---:|---:|---:|---:|---|"]
        short = {"magnitude": "MAG", "gx": "GX", "gy": "GY"}[edge]
        otsu = by_id[f"A-{short}-G3-OTSU-MA20000"]
        group = [("Otsu (Block A)", otsu)]
        for r in rows:
            if r["block"] == "B" and r["edge_map"] == edge:
                name = (f"global T={r['global_T']}" if r["threshold"] == "global"
                        else f"adaptive block={r['adaptive_block']}, C={r['adaptive_C']}")
                group.append((name, r))
        for name, r in group:
            lines.append(f"| {name} | {_ci(r)} | {r['std_iou']:.4f} | {r['hit_rate']:.3f} | "
                         f"{r['mean_foreground']:.3f} | {r['no_box_rate']:.3f} | "
                         f"{_ci(r, 'delta')} |")
        lines.append("")

    lines += ["## Ten best variants (all 72)", "",
              "| Rank | Variant | Mean IoU [95% CI] | Hit@0.5 | Delta vs reference [95% CI] |",
              "|---:|---|---|---:|---|"]
    for k, r in enumerate(ranked[:10], start=1):
        lines.append(f"| {k} | `{r['variant_id']}` | {_ci(r)} | {r['hit_rate']:.3f} | "
                     f"{_ci(r, 'delta')} |")

    lines += ["", "## Reading the results", "",
              f"- Best variant on dev: `{best['variant_id']}` with mean IoU "
              f"{best['mean_iou']:.4f} [{best['ci_low']:.4f}, {best['ci_high']:.4f}].",
              f"- Reference variant: mean IoU {reference['mean_iou']:.4f}, rank {rank} "
              f"of {len(rows)}.",
              f"- Variants whose paired delta against the reference excludes 0: "
              f"{len(better)} better, {len(worse)} worse (of {len(rows) - 1}).",
              "- Differences whose interval contains 0 are not distinguishable on "
              f"{context['n_dev']} images.", "",
              "## Caveats", "",
              "- Picking the best of 72 variants on the same 209 development images is "
              "optimistic. The only unbiased estimate is the single Week-13 run on the "
              "test split, which this study does not touch.",
              "- 72 intervals are reported without a multiple-comparison correction; "
              "treat a lone `*` among many as weak evidence.",
              "- The bootstrap resamples images, so duplicate-group label noise "
              "(median matched-box IoU 0.825) is not modelled.",
              "- Morphology, plate-shape filters and the selection rule (largest "
              "candidate) are shared by all variants; a better selection rule could "
              "change the ranking.",
              "- The old first-study files (`segmentation_study_dev.csv`, "
              "`segmentation_results.md`, `seg_01/02` figures, `W11-SEG-*` log rows) "
              "are left as they were.", "",
              "## Figures", "",
              f"![Block A](figures/{OUT_FIGURES[0]})", "",
              f"![Global threshold](figures/{OUT_FIGURES[1]})", "",
              f"![Adaptive grid](figures/{OUT_FIGURES[2]})", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    """Run the detector and threshold study on the development split."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", type=Path, default=data.RAW_DIR,
                        help="dataset folder with img/ and ann/ (default: data/raw/ds)")
    parser.add_argument("--split-path", type=Path, default=data.SPLIT_PATH,
                        help="frozen split JSON (default: data/splits/dev_test.json)")
    parser.add_argument("--out-dir", type=Path, default=data.PROJECT_ROOT / "experiments",
                        help="output folder (default: experiments/)")
    parser.add_argument("--log-csv", type=Path, default=None,
                        help="experiment log to update "
                        "(default: <out-dir>/experiment_log.csv)")
    args = parser.parse_args(argv)
    out_dir = args.out_dir
    log_csv = args.log_csv or out_dir / "experiment_log.csv"
    figures_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    samples, split, test_names = load_dev_samples(args.split_path, args.raw_dir)
    reader = DevOnlyReader([s.name for s in samples], test_names)
    variants = build_variants()
    reference_index = [v.variant_id for v in variants].index(REFERENCE_ID)
    chosen = morphology_study.load_chosen_config()
    pinned_matches = chosen == MORPH
    print(f"Segmentation study v2: {len(samples)} dev images, {len(variants)} variants "
          f"(test split not read).")
    if not pinned_matches:
        print(f"WARNING: pinned morphology {MORPH} differs from the morphology study's "
              f"chosen {chosen}")

    begin = time.perf_counter()
    results = evaluate(samples, reader, variants)
    print(f"Evaluation finished in {time.perf_counter() - begin:.0f} s.")
    rows = summarise(results, variants, reference_index)
    checks = sanity_checks(rows, results, len(samples), pinned_matches,
                           morphology_study.config_label(chosen), reference_index)

    print("\nSanity checks:")
    for c in checks:
        if c["expected"] is None:
            print(f"  [{c['status']}] {c['name']}")
        else:
            print(f"  [{c['status']}] {c['name']}: expected {c['expected']:.4f}, "
                  f"observed {c['observed']:.4f} (gap {c['gap']:+.4f}, "
                  f"tolerance {c['tolerance']:.4f})")

    date = datetime.now().astimezone().isoformat(timespec="seconds")
    write_summary_csv(out_dir / OUT_CSV, rows)
    write_per_image_csv(out_dir / OUT_PER_IMAGE, samples, variants, results)
    plot_factorial(rows, figures_dir / OUT_FIGURES[0])
    plot_global_threshold(rows, figures_dir / OUT_FIGURES[1])
    plot_adaptive_grid(rows, figures_dir / OUT_FIGURES[2])
    context = {
        "date": date, "revision": _git_revision(data.PROJECT_ROOT),
        "split_name": Path(args.split_path).name,
        "split_sha": hashlib.sha256(Path(args.split_path).read_bytes()).hexdigest()[:16],
        "n_dev": len(samples), "n_read": len(reader.read_names),
        "n_test": len(test_names),
    }
    write_report(out_dir / OUT_MD, rows, checks, context)
    kept, written = upsert_log(log_csv, _log_rows(rows, variants, date))

    best = max(rows, key=lambda r: (r["mean_iou"], r["hit_rate"]))
    print(f"\nBest: {best['variant_id']} mean IoU {best['mean_iou']:.4f}; "
          f"reference {rows[reference_index]['mean_iou']:.4f}.")
    print(f"Wrote {OUT_CSV}, {OUT_PER_IMAGE}, {OUT_MD}, 3 figures; log: {kept} existing "
          f"lines kept byte for byte, {written} {RUN_PREFIX}* rows written.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
