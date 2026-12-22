"""Single entry point: raw photo in, plate box and marked image out.

Command line::

    python -m src.run_pipeline path/to/car.png
    python -m src.run_pipeline photo1.jpg photo2.png --out results

From Python::

    from src.run_pipeline import run
    result = run("path/to/car.png")
    result["box"], result["decision"], result["output"]

The configuration is read from ``configs/final.yaml``. For every photo the marked
image and a figure with the image after each stage are saved, and one row is
added to ``measurements.csv`` in the output folder.
"""

from __future__ import annotations

import argparse
import csv
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import yaml

from . import data, fast_pipeline, pipeline

CONFIG_PATH = data.PROJECT_ROOT / "configs" / "final.yaml"
STAGE_TITLES = (
    ("input", "grayscale (uint8 0-255)"),
    ("denoised", "impulse check (uint8 0-255)"),
    ("smoothed", "Gaussian smoothing (uint8 0-255)"),
    ("edge_response", "|Sobel gx| (uint8 0-255)"),
    ("threshold_mask", "Otsu threshold (binary 0/255)"),
    ("cleaned", "closing and opening (binary 0/255)"),
)


@lru_cache(maxsize=4)
def _read_config(path: str) -> dict:
    """Parsed YAML, read once per path."""
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_settings(path: str | Path = CONFIG_PATH) -> dict:
    """Keyword arguments of ``pipeline.pipeline_final`` from the configuration file."""
    return dict(_read_config(str(path))["settings"])


def to_gray(image: np.ndarray) -> np.ndarray:
    """RGB, RGBA or grayscale ``uint8`` array -> 2-D grayscale ``uint8``."""
    image = np.asarray(image)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        return image
    return cv2.cvtColor(np.ascontiguousarray(image[..., :3]), cv2.COLOR_RGB2GRAY)


def draw_box(gray: np.ndarray, box: tuple[int, int, int, int] | None) -> np.ndarray:
    """RGB copy of the photo with the plate box in red."""
    marked = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    if box is not None:
        x1, y1, x2, y2 = box
        cv2.rectangle(marked, (x1, y1), (x2 - 1, y2 - 1), (230, 0, 0), 2)
    return marked


def run(
    image: str | Path | np.ndarray,
    settings: dict | None = None,
    *,
    fast: bool = False,
) -> dict:
    """Apply the full pipeline to one photo.

    Args:
        image: path of an image file, or an RGB / grayscale array.
        settings: keyword arguments of ``pipeline_final``; default is the saved
            final configuration.
        fast: use the accelerated implementation of the saved configuration.

    Returns:
        ``box`` (``(x1, y1, x2, y2)`` or ``None``), ``decision`` (text), ``output``
        (RGB image with the box), ``stages`` (image after each stage), ``timings``
        (ms per stage) and ``total_ms``.
    """
    if isinstance(image, (str, Path)):
        gray = data.load_image(image, color=False)
    else:
        gray = to_gray(image)
    begin = time.perf_counter()
    runner = fast_pipeline.pipeline_final_fast if fast else pipeline.pipeline_final
    result = runner(gray, **(settings or load_settings()))
    total = (time.perf_counter() - begin) * 1000.0
    box = tuple(int(v) for v in result.boxes[0]) if len(result.boxes) else None
    if box is None:
        decision = "no plate found"
    else:
        decision = (f"plate at x {box[0]}-{box[2]}, y {box[1]}-{box[3]} "
                    f"({box[2] - box[0]} x {box[3] - box[1]} px)")
    return {"box": box, "decision": decision, "output": draw_box(gray, box),
            "stages": result.stages, "timings": result.timings, "total_ms": total}


def save_stages(result: dict, path: Path, title: str = "") -> None:
    """Figure with the image after every stage and the marked output."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [(result["stages"][key], text) for key, text in STAGE_TITLES]
    panels.append((result["output"], result["decision"]))
    figure, axes = plt.subplots(2, 4, figsize=(17, 7.5))
    for axis in axes.ravel():
        axis.axis("off")
    for axis, (image, text) in zip(axes.ravel(), panels):
        axis.imshow(image, cmap="gray" if image.ndim == 2 else None, vmin=0, vmax=255)
        axis.set_title(text, fontsize=10)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    """Run the pipeline on the photos given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("images", nargs="+", type=Path, help="photo files")
    parser.add_argument("--out", type=Path, default=Path("output"), help="output folder")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument(
        "--fast", action="store_true", help="use the accelerated final configuration"
    )
    args = parser.parse_args(argv)
    missing = [str(path) for path in args.images if not path.is_file()]
    if missing:
        parser.error(f"file not found: {', '.join(missing)}")
    settings = load_settings(args.config)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in args.images:
        result = run(path, settings, fast=args.fast)
        marked = cv2.cvtColor(result["output"], cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".png", marked)
        if not ok:
            raise RuntimeError(f"could not encode the result of {path}")
        (args.out / f"{path.stem}_plate.png").write_bytes(encoded.tobytes())
        save_stages(result, args.out / f"{path.stem}_stages.png", path.name)
        x1, y1, x2, y2 = result["box"] or ("", "", "", "")
        rows.append({"image": path.name, "found": int(result["box"] is not None),
                     "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                     "total_ms": f"{result['total_ms']:.1f}"})
        print(f"{path.name}: {result['decision']} in {result['total_ms']:.0f} ms")
    with open(args.out / "measurements.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
