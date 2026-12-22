"""Write the public demo as a static Hugging Face Space bundle.

Run from the repository root:

    python app/build_static.py

This writes ``output/public_demo/index.html`` and ``output/public_demo/README.md``.
The page loads Python in the visitor's browser (Pyodide) and runs the real
``src/`` modules with ``configs/final.yaml`` unchanged. No server is needed,
so the two files can be uploaded directly to a free static Hugging Face Space.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = (
    "__init__",
    "run_pipeline",
    "fast_pipeline",
    "pipeline",
    "data",
    "enhancement",
    "segmentation",
    "morphology",
    "frequency",
    "restoration",
    "metrics",
)
EXAMPLES = (
    ("Cars299.png", "Hit: clean rear (IoU 0.94)", "hit"),
    ("Cars19.png", "Hit: street view (IoU 0.97)", "hit"),
    ("Cars67.png", "Fail: grille scored higher", "fail"),
    ("Cars291.png", "Fail: fragmented dark plate", "fail"),
)
HF_SPACE_README = """---
title: PlateFinder - Classical License Plate Localization
emoji: 🚗
colorFrom: blue
colorTo: slate
sdk: static
pinned: false
license: cc0-1.0
short_description: Classical DIP license plate pipeline running in the browser
---

# PlateFinder — Classical License Plate Localization (CSE281)

Interactive live demo of our **CSE281 Digital Image Processing** course project
at **Alamein International University**.

- **100% classical image processing** (no machine learning or neural networks).
- Runs the exact frozen repository pipeline (`src/` + `configs/final.yaml`)
  directly inside your browser via Pyodide (WebAssembly).
- Uploaded photos stay on your device and are never sent to a server.
- Supports both the **Reference NumPy** implementation and the **Accelerated
  OpenCV** implementation, controlled noise injection (Gaussian & salt-and-pepper),
  stage-by-stage visualization, and per-stage timing breakdown.

Repository, report, and unit tests:
<https://github.com/A7meddfayadd/Automatic-License-Plate-Detection>
"""


def to_script(value: object) -> str:
    """Serialize JSON safely for embedding inside a ``<script>`` tag."""
    return json.dumps(value).replace("</", "<\\/")


def build(target: Path) -> Path:
    """Build ``index.html`` and the Hugging Face Space ``README.md``."""
    files = {
        f"src/{name}.py": (ROOT / "src" / f"{name}.py").read_text(encoding="utf-8")
        for name in MODULES
    }
    files["configs/final.yaml"] = (
        ROOT / "configs" / "final.yaml"
    ).read_text(encoding="utf-8")
    folder = ROOT / "data" / "raw" / "ds" / "img"
    examples = [
        (
            name,
            label,
            kind,
            "data:image/png;base64,"
            + base64.b64encode((folder / name).read_bytes()).decode("ascii"),
        )
        for name, label, kind in EXAMPLES
        if (folder / name).is_file()
    ]
    page = (ROOT / "app" / "static_template.html").read_text(encoding="utf-8")
    page = page.replace("__FILES__", to_script(files))
    page = page.replace("__EXAMPLES__", to_script(examples))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(page, encoding="utf-8", newline="\n")
    readme_path = target.parent / "README.md"
    readme_path.write_text(HF_SPACE_README, encoding="utf-8", newline="\n")
    return target


if __name__ == "__main__":
    path = build(ROOT / "output" / "public_demo" / "index.html")
    print(f"{path.relative_to(ROOT)}: {path.stat().st_size / 1e6:.2f} MB")
    print(f"{(path.parent / 'README.md').relative_to(ROOT)}: ready for HF Space")
