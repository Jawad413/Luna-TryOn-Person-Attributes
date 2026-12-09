# Luna Try-On | Person Attribute Extractor

Image-to-table preprocessing module for the downstream Luna Try-On classifier. This repository does **not** train or implement that classifier. It loads the selected pretrained models once and returns one row per single-person image. CPU inference by default.

## Feature contract (v1)

Exact column order: `gender,skin_color,hair_color,upper_clothes,pants,dress,skirt,hat,shoes`.

| Feature | Allowed string values |
|---|---|
| gender | Male, Female, Unknown |
| skin_color | White, Wheatish, Brown, Black, Unknown |
| hair_color | Black, Dark brown, Brown, Light brown, Blonde, Red / auburn, Gray, White, Unknown |
| each of the six garment columns | Black, Gray, White, Red, Orange, Yellow, Green, Blue, Cyan / teal, Purple, Pink, Brown, Beige, None, Unknown |

`None` is a literal string meaning the garment was not detected above thresholds (possibly out of frame); not proof it is absent. `Unknown` means a detected attribute has no reliable/available color or appearance label. Gender denotes a fallible model estimate of presentation, not gender identity. Skin denotes visible color under the image lighting, not ethnicity. Color names are heuristic, not calibrated physical measurements. Use only consensually provided images for this fashion application; do not use these estimates for identification, consequential decisions, or demographic profiling. Unknown should be handled by the downstream classifier, not forced into a category.

See `example_features.csv` for four illustrative rows (not measured predictions). Train with exactly these column names and vocabulary. Read CSV with `pd.read_csv(path, dtype=str, keep_default_na=False)` so `None` is preserved. The downstream developer is responsible for target labels, categorical encoding and fitting/validating the classifier. No image ID or scores are included in the features. Diagnostics are separate.

## Installation (Windows, Python 3.11)

Clone the repository into your preferred directory, then open PowerShell there. For a new installation, a dedicated environment is recommended; the original developer may reuse the existing environment without reinstalling anything.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python download_models.py
python verify_models.py
python -m unittest discover -s tests -v
```

The requirements record observed package versions from the original Windows environment; pandas and OpenCV are ranges because exact usable distributions were not confirmed. A fresh installation has not been tested. If pip cannot resolve a package or its wheel, check platform/version availability rather than upgrading a shared environment. Use only one OpenCV distribution. No TensorFlow, FairFace, CUDA, scikit-learn or training dataset is needed. PyTorch CPU inference is supported; for CPU-specific PyTorch installation use the official instructions at https://pytorch.org/get-started/locally/ . An existing TensorFlow/NumPy conflict was worked around by temporarily blocking optional TensorFlow imports during model initialization; start a fresh Python process if TensorFlow has already been loaded. Do not use this module's initialization concurrently with other imports.

### Original developer: reuse existing models on D:

Extract the archive to `D:\Luna_TryOn_Person_Attributes`. From that folder run `powershell -ExecutionPolicy Bypass -File .\copy_models.ps1`, then `& 'C:\translator_app\venv\Scripts\python.exe' .\verify_models.py`. This copies eight files from their known C: locations without moving, modifying or reinstalling originals. The default download script is an alternative for colleagues without those local assets. Models, private test images and generated predictions are excluded from Git by default.

## Running inference

```powershell
python person_attribute_extractor.py --image "input_images/person.jpg"
python person_attribute_extractor.py --input-dir input_images --output output/person_attributes.csv
```

Supported extensions: JPG, JPEG, PNG, BMP, WEBP. Batch mode reads the immediate folder (not recursively) in sorted filename order. Supply images containing only one adult person. Multiple detected faces cause an explicit error (this does not guarantee there is only one person). A cropped photo can yield missing garments; no face yields Unknown. Inference errors do not create bogus feature rows. CLI writes successful rows plus a separate `.diagnostics.json` mapping row numbers to filenames, scores and errors; a batch with errors exits nonzero. CSV and diagnostics are overwritten for the chosen output path on a new run. Original images are never modified.

## Integration in the classifier

From the project directory (or add it to the import path):

```python
from person_attribute_extractor import PersonAttributeExtractor
from schema import FEATURE_COLUMNS

with PersonAttributeExtractor() as extractor:
    features = extractor.predict('input_images/person.jpg')
    print(features.to_string(index=False))
    assert list(features.columns) == list(FEATURE_COLUMNS)
    # predictions = trained_classifier_pipeline.predict(features)
    # The pipeline must include the same preprocessing used during training.
```

For repeated inference, instantiate once and reuse sequentially; close when finished. `predict_batch(paths)` returns rows in supplied order and raises on failure. `predict_with_details(path)` returns `(features, diagnostics)` for debugging. Default model paths are relative to the project, independent of the current directory; `model_dir=` or `--model-dir` can override them.

## Models and methods

| Component | Selected baseline | Method |
|---|---|---|
| Skin/hair | MediaPipe Selfie Multiclass + Color V2 | Category + confidence >= 0.70, face skin first, body fallback, LAB midtone representative and fixed palette |
| Appearance | OpenVINO Gender V4 | 0.85 face threshold, eight crop/flip views, >= 0.75 mean score and >= 0.75 agreement |
| Garments | SegFormer Clothes V3 | Pixel score >= 0.45, mean region score >= 0.75, small component suppression, working mask max side 1024, nearest-neighbor mask resize, Color V2 LAB clustering, dominant candidate only |

Six garment types: Upper clothes (4), Pants (6), Dress (7), Skirt (5), Hat (1), Shoes (9 and 10 combined). Other model classes are not exported. A skirt is a separate lower-body garment; a dress is one upper/lower garment. Upper clothes does not distinguish T-shirts from sweaters. Same-type multiple garments and patterns are reduced to one dominant color. No height estimation. Scores are not calibrated accuracy estimates. FairFace is not selected.

Baseline results: the individual modules ran locally on a small set of four or five images; appearance V4 accepted four of five, not a validated accuracy measure. The unified project reuses their algorithms but needs an end-to-end local regression test. Test on diverse adult photographs and consented ground truth before deployment.

## Repository contents and model sources

- `person_attribute_extractor.py`: integrated inference + CLI
- `color_v2.py`: preserved tested color routines
- `appearance_v4.py`: crop/flip routines and V4 settings
- `schema.py`: feature order, vocabulary, validation
- `requirements.txt`: dependency specification
- `download_models.py`, `copy_models.ps1`, `verify_models.py`: setup and model inventory
- `tests/test_schema.py`: offline feature contract tests
- `example_features.csv`: illustrative input table

Pretrained weights (about 135 MiB total, excluding dependencies) are installed locally in `models/`, not committed. See `MODEL_SOURCES.md` for origins and licensing. `verify_models.py` records local SHA-256 checksums, allowing collaborators to compare exact weights. Do not redistribute model files without confirming terms. No independent rights to upstream weights or datasets are granted by this project.
