"""Live demo: upload a car photo and see every stage of the final pipeline.

Run from the repository root:

    pip install -r app/requirements.txt
    python app/app.py            # opens http://127.0.0.1:7860 (share=True on Colab)

The app calls ``src.run_pipeline.run``, the same function as the command line, with
the configuration in ``configs/final.yaml``. The examples below the upload box are
one scene the pipeline gets right and two it gets wrong (development split).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import run_pipeline  # noqa: E402

EXAMPLES = ("Cars299.png", "Cars67.png", "Cars291.png")


def process(image: np.ndarray | None) -> tuple[list[tuple[np.ndarray, str]], str]:
    """Run the pipeline on one uploaded image.

    Returns:
        ``(stages, message)``: a list of ``(image, caption)`` pairs for the
        gallery and the result text with the time of every stage.
    """
    if image is None:
        return [], "Upload a car photo."
    result = run_pipeline.run(image)
    gallery = [(result["output"], result["decision"])]
    gallery += [(result["stages"][key], f"{number}. {title}")
                for number, (key, title) in enumerate(run_pipeline.STAGE_TITLES, start=1)]
    count = len(result["stages"]["candidates"])
    times = ", ".join(f"{name} {value:.0f}" for name, value in result["timings"].items())
    message = (f"{result['decision']}\n{count} candidates, {result['total_ms']:.0f} ms "
               f"({times})")
    return gallery, message


def build_demo():
    """Gradio interface (imported here so tests do not need Gradio installed)."""
    import gradio as gr

    folder = ROOT / "data" / "raw" / "ds" / "img"
    examples = [str(folder / name) for name in EXAMPLES if (folder / name).is_file()]
    with gr.Blocks(title="Licence plate localization") as demo:
        gr.Markdown("# Licence plate localization (classical image processing)\n"
                    "One box per photo. Wrong boxes are expected on small, tilted or "
                    "low-contrast plates; check the result before using it.")
        with gr.Row():
            upload = gr.Image(type="numpy", label="Car photo")
            message = gr.Textbox(label="Result", lines=3)
        gallery = gr.Gallery(label="Result and pipeline stages", columns=4, height="auto")
        upload.change(process, inputs=upload, outputs=[gallery, message])
        if examples:
            gr.Examples(examples, inputs=upload)
    return demo


if __name__ == "__main__":
    # Colab sets this variable; its localhost is not reachable, so ask for a link.
    build_demo().launch(share="COLAB_RELEASE_TAG" in os.environ)
