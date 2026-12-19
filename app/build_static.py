"""Write the public demo as one HTML file that runs in the visitor's browser.

Run from the repository root:

    python app/build_static.py            # writes output/public_demo/index.html

The page loads Python for the browser (Pyodide) and runs the files in ``src/`` with
``configs/final.yaml``, unchanged. It needs no server, so any free static host works,
for example a static Hugging Face Space.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("__init__", "run_pipeline", "pipeline", "data", "enhancement", "segmentation",
           "morphology", "frequency", "restoration", "metrics")
EXAMPLES = (("Cars299.png", "Correct"), ("Cars67.png", "Wrong: grille"),
            ("Cars291.png", "Wrong: dark plate"))


def to_script(value: object) -> str:
    """JSON that is safe inside a ``<script>`` element."""
    return json.dumps(value).replace("</", "<\\/")


def build(target: Path) -> Path:
    """Fill the template with the source files and the example photos."""
    files = {f"src/{name}.py": (ROOT / "src" / f"{name}.py").read_text(encoding="utf-8")
             for name in MODULES}
    files["configs/final.yaml"] = (ROOT / "configs" / "final.yaml").read_text(encoding="utf-8")
    folder = ROOT / "data" / "raw" / "ds" / "img"
    examples = [(label, "data:image/png;base64,"
                 + base64.b64encode((folder / name).read_bytes()).decode("ascii"))
                for name, label in EXAMPLES if (folder / name).is_file()]
    page = (ROOT / "app" / "static_template.html").read_text(encoding="utf-8")
    page = page.replace("__FILES__", to_script(files))
    page = page.replace("__EXAMPLES__", to_script(examples))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(page, encoding="utf-8", newline="\n")
    return target


if __name__ == "__main__":
    path = build(ROOT / "output" / "public_demo" / "index.html")
    print(f"{path.relative_to(ROOT)}: {path.stat().st_size / 1e6:.1f} MB")
