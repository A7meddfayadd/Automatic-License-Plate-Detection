# Demo application

Live demo (Weeks 13-14): upload a car photo and see the image after every
pipeline stage and the selected plate box.

```bash
pip install -r requirements.txt -r app/requirements.txt
python app/app.py        # http://127.0.0.1:7860 ; on Colab a public link is printed
```

Stages: grayscale -> Gaussian 3x3 -> edge mask -> closing -> opening -> plate box.
The edge mask is a temporary stand-in until the segmentation stage is merged;
when `src/run_pipeline.py` exists only `process()` in `app/app.py` changes.
`process()` itself has no Gradio dependency and is tested in
`tests/test_morphology_study.py`.
