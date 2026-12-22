"""Streamlit live demo for PlateFinder (CSE281 Digital Image Processing).

Run locally from the repository root::

    pip install -r requirements.txt -r app/requirements_streamlit.txt
    streamlit run app/streamlit_app.py

Deploy publicly on Streamlit Community Cloud by selecting this repository and
setting the main file path to ``app/streamlit_app.py``.
"""

from __future__ import annotations

import inspect
import io
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import data, enhancement, run_pipeline  # noqa: E402

MAX_SIDE = 600
EXAMPLES = (
    ("Cars299.png", "Hit: clean rear (IoU 0.94)"),
    ("Cars19.png", "Hit: street view (IoU 0.97)"),
    ("Cars67.png", "Fail: grille scored higher"),
    ("Cars291.png", "Fail: fragmented dark plate"),
)
STAGE_META = (
    ("input", "1. Grayscale Input", "uint8 0-255",
     "Native RGB converted to 8-bit luminance."),
    ("denoised", "2. Impulse Check", "uint8 0-255",
     "Applies 3x3 median only if > 0.3% pixels are impulses."),
    ("smoothed", "3. Gaussian Smoothing", "uint8 0-255",
     "3x3 Gaussian (sigma = 0.8) suppresses sensor noise."),
    ("edge_response", "4. Vertical Edges |Sobel gx|", "uint8 0-255",
     "Emphasizes vertical plate strokes; drops horizontal clutter."),
    ("threshold_mask", "5. Otsu Threshold", "binary 0/255",
     "Automatic threshold adapted to each photo's edge strength."),
    ("cleaned", "6. Closing (9x5, 15x5) + Opening", "binary 0/255",
     "Elliptical closing joins strokes; 3x3 opening removes noise."),
)
NOISE_OPTIONS = {
    "None (original photo)": "clean",
    "Salt & pepper 5% (triggers impulse check)": "sp5",
    "Gaussian sigma = 20": "gauss20",
}


def find_example_path(filename: str) -> Path | None:
    """Locate an example photo in ``app/examples`` or ``data/raw``."""
    for folder in (ROOT / "app" / "examples", ROOT / "data" / "raw" / "ds" / "img"):
        candidate = folder / filename
        if candidate.is_file():
            return candidate
    return None


def decode_uploaded_rgb(raw_bytes: bytes) -> tuple[np.ndarray, tuple[int, int]]:
    """Decode uploaded image bytes to RGB ``uint8`` scaled to <= ``MAX_SIDE``."""
    pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    orig_size = pil_img.size  # (width, height)
    scale = min(1.0, MAX_SIDE / max(orig_size))
    if scale < 1.0:
        new_size = (max(1, round(orig_size[0] * scale)),
                    max(1, round(orig_size[1] * scale)))
        pil_img = pil_img.resize(new_size, Image.Resampling.LANCZOS)
    return np.asarray(pil_img, dtype=np.uint8), orig_size


def load_example_rgb(path: Path) -> tuple[np.ndarray, tuple[int, int]]:
    """Load an example PNG via the shared project loader."""
    rgb = data.load_image(path, color=True)
    return rgb, (rgb.shape[1], rgb.shape[0])


def show_image(image: np.ndarray, caption: str, *, stretch: bool = True) -> None:
    """Display an image cleanly across Streamlit 1.40+ without deprecation warnings."""
    params = inspect.signature(st.image).parameters
    if stretch and "width" in params and "use_container_width" not in params:
        st.image(image, caption=caption, width="stretch")
    elif stretch and "use_container_width" in params:
        st.image(image, caption=caption, use_container_width=True)
    else:
        st.image(image, caption=caption)


def encode_png(rgb: np.ndarray) -> bytes:
    """Encode an RGB ``uint8`` array as downloadable PNG bytes."""
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Could not encode output image as PNG.")
    return buf.tobytes()


def evaluate_image(
    rgb: np.ndarray,
    *,
    fast_mode: bool,
    noise_mode: str,
    show_candidates: bool,
) -> dict:
    """Run controlled noise (optional) and the frozen pipeline on one RGB photo."""
    work = rgb.copy()
    if noise_mode == "sp5":
        work = data.degrade_image(work, "salt_pepper", 0.05, seed=42)
    elif noise_mode == "gauss20":
        work = data.degrade_image(work, "gaussian", 20.0, seed=42)

    result = run_pipeline.run(work, fast=fast_mode)
    gray_in = result["stages"]["input"]
    imp_pct = float(enhancement.impulse_fraction(gray_in) * 100.0)
    imp_triggered = not np.array_equal(gray_in, result["stages"]["denoised"])

    marked = work.copy()
    candidates = result["stages"]["candidates"]
    if show_candidates and len(candidates):
        for cx1, cy1, cx2, cy2 in candidates:
            cv2.rectangle(
                marked,
                (int(cx1), int(cy1)),
                (int(cx2) - 1, int(cy2) - 1),
                (245, 158, 11),
                1,
            )

    box = result["box"]
    crop = None
    if box is not None:
        x1, y1, x2, y2 = box
        cv2.rectangle(marked, (x1, y1), (x2 - 1, y2 - 1), (220, 38, 38), 2)
        h, w = work.shape[:2]
        region = work[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        if region.size > 0:
            crop = region

    return {
        "decision": result["decision"],
        "box": box,
        "candidates": candidates,
        "total_ms": float(result["total_ms"]),
        "timings": result["timings"],
        "stages": result["stages"],
        "marked": marked,
        "crop": crop,
        "imp_pct": imp_pct,
        "imp_triggered": imp_triggered,
    }


def render_sidebar() -> tuple[np.ndarray | None, str, tuple[int, int], bool, str, bool]:
    """Render sidebar controls and return the selected RGB image and options."""
    st.sidebar.header("Input & Pipeline Controls")
    uploaded = st.sidebar.file_uploader(
        "Upload a car photo (JPG / PNG)",
        type=["png", "jpg", "jpeg", "webp"],
    )

    available = [
        (label, path)
        for name, label in EXAMPLES
        if (path := find_example_path(name)) is not None
    ]
    labels = [label for label, _ in available]
    choice = st.sidebar.radio(
        "Or pick a development-split example (2 hits + 2 failure cases):",
        labels,
        index=0,
    ) if labels else None

    st.sidebar.divider()
    engine = st.sidebar.radio(
        "Implementation",
        ("Reference (NumPy-first)", "Accelerated (OpenCV, 3.46x)"),
        index=0,
    )
    noise_label = st.sidebar.selectbox(
        "Controlled noise test",
        list(NOISE_OPTIONS.keys()),
        index=0,
    )
    show_candidates = st.sidebar.checkbox(
        "Show all candidate boxes (amber)",
        value=False,
    )

    st.sidebar.divider()
    st.sidebar.caption(
        "Honest limitation: 38.9% Hit@0.5 on 90 held-out test scenes. "
        "Small, dark, or tilted plates often fail; human review is required."
    )
    st.sidebar.markdown(
        "[GitHub Repository & Report]"
        "(https://github.com/A7meddfayadd/Automatic-License-Plate-Detection)"
    )

    fast_mode = engine.startswith("Accelerated")
    noise_mode = NOISE_OPTIONS[noise_label]

    if uploaded is not None:
        rgb, orig_size = decode_uploaded_rgb(uploaded.getvalue())
        return rgb, uploaded.name, orig_size, fast_mode, noise_mode, show_candidates

    if choice is not None:
        path = dict(available)[choice]
        rgb, orig_size = load_example_rgb(path)
        return rgb, path.name, orig_size, fast_mode, noise_mode, show_candidates

    return None, "", (0, 0), fast_mode, noise_mode, show_candidates


def main() -> None:
    """Render the PlateFinder Streamlit application."""
    st.set_page_config(
        page_title="PlateFinder — Classical License Plate Localization",
        page_icon="\U0001f697",
        layout="wide",
    )

    st.title("PlateFinder — Classical License Plate Localization")
    st.caption(
        "CSE281 Digital Image Processing · Alamein International University · "
        "100% classical image processing (zero machine learning), frozen in "
        "configs/final.yaml."
    )

    k1, k2, k3 = st.columns(3)
    k1.metric("Held-out Test IoU (90 scenes)", "0.343 +/- 0.333")
    k2.metric("Test Hit Rate (IoU >= 0.5)", "38.9%")
    k3.metric("Classical Pipeline", "NumPy + OpenCV (No ML)")

    rgb, name, orig_size, fast_mode, noise_mode, show_candidates = render_sidebar()
    if rgb is None:
        st.info("Upload a car photo from the sidebar to run the pipeline.")
        return

    out = evaluate_image(
        rgb,
        fast_mode=fast_mode,
        noise_mode=noise_mode,
        show_candidates=show_candidates,
    )

    h, w = rgb.shape[:2]
    mode_tag = "Accelerated OpenCV" if fast_mode else "Reference NumPy"
    imp_text = (
        f"Impulse check: {out['imp_pct']:.2f}% -> median 3x3 applied"
        if out["imp_triggered"]
        else f"Impulse check: {out['imp_pct']:.2f}% (clean, skipped)"
    )
    summary = (
        f"**{name}**: {out['decision']} "
        f"({out['total_ms']:.1f} ms, {mode_tag}) · {imp_text}"
    )
    if orig_size != (w, h):
        summary += f" · scaled {orig_size[0]}x{orig_size[1]} -> {w}x{h}"
    if out["box"] is not None:
        st.success(summary)
    else:
        st.warning(summary)

    left, right = st.columns([1.45, 1.0], gap="large")
    with left:
        st.subheader("Final Localization Output")
        caption = (
            "Red = selected box, amber = all geometric candidates"
            if show_candidates
            else "Red = selected plate bounding box"
        )
        show_image(out["marked"], caption=caption, stretch=True)
        st.download_button(
            "Download Marked PNG",
            data=encode_png(out["marked"]),
            file_name=f"{Path(name).stem}_plate.png",
            mime="image/png",
        )

    with right:
        st.subheader("Extracted Plate Region")
        if out["crop"] is not None:
            show_image(out["crop"], caption="Cropped detected region", stretch=False)
        else:
            st.info("No candidate passed the geometric filters.")

        box = out["box"]
        m1, m2 = st.columns(2)
        m1.metric("Bounding Box", f"{box}" if box else "None")
        m2.metric(
            "Plate Size",
            f"{box[2] - box[0]} x {box[3] - box[1]} px" if box else "-",
        )
        m3, m4 = st.columns(2)
        m3.metric("Candidates", str(len(out["candidates"])))
        m4.metric("Total Runtime", f"{out['total_ms']:.1f} ms")

        st.subheader("Time per Stage (ms)")
        timings = out["timings"]
        max_ms = max(0.1, max(timings.values()))
        for stage_name, ms_val in timings.items():
            st.progress(
                min(1.0, ms_val / max_ms),
                text=f"{stage_name}: {ms_val:.1f} ms",
            )

    st.divider()
    st.subheader("Image After Every Pipeline Stage")
    for row_start in (0, 3):
        cols = st.columns(3)
        for col, (key, title, dtype_tag, desc) in zip(
            cols, STAGE_META[row_start:row_start + 3]
        ):
            with col:
                show_image(
                    out["stages"][key],
                    caption=f"{title} ({dtype_tag})",
                    stretch=True,
                )
                st.caption(desc)

    with st.expander("Frozen pipeline configuration (configs/final.yaml)"):
        cfg_text = (ROOT / "configs" / "final.yaml").read_text(encoding="utf-8")
        st.code(cfg_text, language="yaml")


if __name__ == "__main__":
    main()
