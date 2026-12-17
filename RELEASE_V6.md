# V6 prototype — classifier integration

The default extractor now uses the validated V4 color and hair improvements with optional V5 multicolor export. The default CLI emits one dominant color per garment, for classifier compatibility. No model weights or dependencies have changed. The original extractor is retained as `person_attribute_extractor_original.py`.

## Existing classifier API (unchanged)

```python
from person_attribute_extractor import PersonAttributeExtractor

with PersonAttributeExtractor() as extractor:
    features = extractor.predict("person.jpg")
# Pass the DataFrame to the existing trained classifier:
# trained_classifier_pipeline.predict(features)
```

The nine columns remain `gender, skin_color, hair_color, upper_clothes, pants, dress, skirt, hat, shoes`. All remain scalar strings; `None` and `Unknown` retain their original semantics. The appearance label is a model estimate, not a person's actual gender.

## Optional multicolor output (not classifier input)

```python
with PersonAttributeExtractor() as extractor:
    features, multicolor = extractor.predict_with_multicolor("person.jpg")
# trained_classifier_pipeline.predict(features)
print(multicolor["features"])
```

Do not pass lists of colors directly to the existing classifier. Use the multicolor record for UI or future multicolor-aware scoring. Secondary groups can represent shadows and are not verified fabric colors.

## CLI

```powershell
python person_attribute_extractor.py --image person.jpg --output output/result.csv
```

By default produces `result.csv` and `result.diagnostics.json`. The CSV is the classifier input; the diagnostics are not classifier input. Also supports `--input-dir` instead of `--image`.

Add `--multicolor` only for optional UI/debug output: this additionally creates `result.multicolor.json`. The classifier CSV is identical in both modes. Use a new output filename to avoid confusing earlier files with the current run. The primary color is the first ranked color candidate by pixel share, after the V4 color processing. The existing model encoder must accept the emitted category values; this release does not test the teammate’s classifier itself.

## Regression evidence

Six previously tested photos, original and V4: 6/6 completed, no errors; 45/45 categorical predictions unchanged on the five prior photos; three changes on the Zein test (hair Unknown to Black, upper Gray to White, pants Black to Blue). Hair output coverage 4/6 to 5/6. Mean inference time 7.3051 s to 7.4822 s, excluding initialization. This is a regression check, not an independent accuracy benchmark. No test photos or personal results are included in the release.

Run `python test_color_v4.py` for synthetic color checks and `python validate_luna_v5.py --input-dir input_images` for the original vs V4 benchmark.
