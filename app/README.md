# Demo applications

Upload a car photo and see the plate box, the extracted plate crop, the image
after every pipeline stage, and the time each stage took.

## 1. Gradio demo

```bash
pip install -r requirements.txt -r app/requirements.txt
python app/app.py        # http://127.0.0.1:7860 ; on Colab a public link is printed
```

`process()` in `app/app.py` calls `src.run_pipeline.run` with `configs/final.yaml`.
`tests/test_final_pipeline.py` covers both `app/app.py` and the CLI.

## 2. Command line

```bash
python -m src.run_pipeline path/to/car.png --out output
```

## 3. Static browser demo (Pyodide)

`python app/build_static.py` writes `output/public_demo/index.html` and
`output/public_demo/README.md`, a self-contained static page that runs the real
`src/` files and `configs/final.yaml` in the visitor's browser with Pyodide.
