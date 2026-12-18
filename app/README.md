# Demo application

Upload a car photo and see the plate box, the image after every pipeline stage
and the time each stage took.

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
