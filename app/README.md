# Demo applications

Upload a car photo and see the plate box, the extracted plate crop, the image
after every pipeline stage, and the time each stage took.

## 1. Streamlit demo (recommended for public deployment)

Run locally from the repository root:

```bash
pip install -r requirements.txt -r app/requirements_streamlit.txt
streamlit run app/streamlit_app.py
```

Deploy publicly on **Streamlit Community Cloud** (<https://share.streamlit.io>):
1. Connect the GitHub repository (`A7meddfayadd/Automatic-License-Plate-Detection`).
2. Set **Branch** to `main` and **Main file path** to `app/streamlit_app.py`.
3. Click **Deploy** (root `requirements.txt` and `packages.txt` install OpenCV and
   all pinned dependencies automatically; the 4 curated CC0 examples are bundled
   in `app/examples/`).

Features:
- Reference NumPy vs. Accelerated OpenCV (3.46x) implementation toggle.
- Controlled noise injection (`Salt & pepper 5%` and `Gaussian sigma = 20`) to
  demonstrate the automatic impulse check live.
- Optional amber overlay of all geometric candidates alongside the winning box.
- 4 development-split examples: 2 hits (`Cars299`, `Cars19`) and 2 failure cases
  (`Cars67` grille selection error, `Cars291` fragmented dark plate).

## 2. Gradio demo

```bash
pip install -r requirements.txt -r app/requirements.txt
python app/app.py        # http://127.0.0.1:7860 ; on Colab a public link is printed
```

`process()` in `app/app.py` calls `src.run_pipeline.run` with `configs/final.yaml`.
`tests/test_final_pipeline.py` covers both `app/app.py` and the CLI.

## 3. Command line

```bash
python -m src.run_pipeline path/to/car.png --out output
```

## 4. Static browser demo (Pyodide)

`python app/build_static.py` writes `output/public_demo/index.html` and
`output/public_demo/README.md`, a self-contained static page that runs the real
`src/` files and `configs/final.yaml` in the visitor's browser with Pyodide.
