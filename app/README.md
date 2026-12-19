# Demo application

Upload a car photo and see the plate box, the image after every pipeline stage
and the time each stage took.

Public version, no installation: https://huggingface.co/spaces/Hanin12/car-plate-demo

To run it on your own computer:

```bash
pip install -r requirements.txt -r app/requirements.txt
python app/app.py        # http://127.0.0.1:7860 ; on Colab a public link is printed
```

`process()` in `app/app.py` calls `src.run_pipeline.run`, the same function as
the command line, with the settings in `configs/final.yaml`. If the dataset is
extracted, three development photos appear as examples: `Cars299.png` is found
correctly, `Cars67.png` (the radiator grille is chosen instead of the plate) and
`Cars291.png` (dark plate on a dark bumper) are failures worth showing.

Without a browser:

```bash
python -m src.run_pipeline path/to/car.png --out output
```

`tests/test_final_pipeline.py` covers both paths; Gradio is not needed there.

## Public demo

`python app/build_static.py` writes `output/public_demo/index.html`, one page that
runs the same `src/` files and `configs/final.yaml` in the visitor's browser with
Pyodide. The page is hosted as a free static Space; the uploaded photo stays on the
visitor's device. Photos larger than 600 pixels are reduced first, because 600 is
the largest side in the dataset. On the three example photos it returns the same
boxes as `app/app.py`.
