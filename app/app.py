"""Live demo: upload a car photo and see every pipeline stage and the plate box.

Run from the repository root:

    pip install -r app/requirements.txt
    python app/app.py            # opens http://127.0.0.1:7860 (share=True on Colab)

Stages shown: grayscale -> Gaussian 3x3 (enhancement) -> edge mask -> closing
-> opening -> selected plate box.  Until Pipeline A is merged the edge mask is
the temporary stand-in from ``src.morphology_study``; when
``src/run_pipeline.py`` exists only :func:`process` needs to call it instead.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import enhancement, morphology_study  # noqa: E402

CONFIG = morphology_study.load_chosen_config()


def to_gray(image: np.ndarray) -> np.ndarray:
    """RGB, RGBA or gray upload -> 2-D ``uint8`` gray image."""
    image = np.asarray(image)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 3 and image.shape[2] == 4:
        image = image[:, :, :3]
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return image


def process(image: np.ndarray) -> tuple[list[tuple[np.ndarray, str]], str]:
    """Run the pipeline on one uploaded image.

    Returns:
        ``(stages, message)``: a list of ``(image, caption)`` pairs for the
        gallery and a one-line result text.
    """
    gray = to_gray(image)
    smoothed = enhancement.gaussian_filter(gray, 3)
    stages = morphology_study.localize(gray, CONFIG)
    result = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    box = stages["box"]
    if box is not None:
        x1, y1, x2, y2 = box
        cv2.rectangle(result, (x1, y1), (x2 - 1, y2 - 1), (230, 0, 0), 3)
        message = (f"Plate found at x={x1}..{x2}, y={y1}..{y2} "
                   f"({x2 - x1} x {y2 - y1} px); {len(stages['candidates'])} candidates.")
    else:
        message = "No plate-shaped region found."
    gallery = [
        (gray, "1. grayscale"),
        (smoothed, "2. Gaussian 3x3 (enhancement)"),
        (stages["edges"], "3. edge mask (stand-in for segmentation)"),
        (stages["closed"], f"4. closing {CONFIG['close_w']}x{CONFIG['close_h']}"),
        (stages["cleaned"], "5. opening (noise removed)"),
        (result, "6. selected plate box"),
    ]
    return gallery, message


def build_demo():
    """Gradio interface (imported here so tests do not need Gradio installed)."""
    import gradio as gr

    examples_dir = ROOT / "data" / "raw" / "ds" / "img"
    examples = [str(examples_dir / name) for name in ("Cars233.png", "Cars299.png")
                if (examples_dir / name).is_file()]
    with gr.Blocks(title="Licence plate localization") as demo:
        gr.Markdown("# Licence plate localization (classical image processing)\n"
                    f"Morphology: {morphology_study.config_label(CONFIG)}")
        with gr.Row():
            upload = gr.Image(type="numpy", label="Car photo")
            message = gr.Textbox(label="Result")
        gallery = gr.Gallery(label="Pipeline stages", columns=3, height="auto")
        upload.change(process, inputs=upload, outputs=[gallery, message])
        if examples:
            gr.Examples(examples, inputs=upload)
    return demo


if __name__ == "__main__":
    build_demo().launch(share="google.colab" in sys.modules)
