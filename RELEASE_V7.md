# V7 prototype — charcoal pants correction

V7 retains V6 (commit 67fed05) model weights, dependencies, hair fallback,
color processing and nine-column single-value classifier interface. Only the
pants classifier label may change, from Black to Gray, using the exact
heuristic from the offline V7 experiment. No skin labels or other garments
are modified by this new rule. It is a heuristic, not calibrated intrinsic
fabric-color estimation.

## Usage (unchanged)

```python
from person_attribute_extractor import PersonAttributeExtractor
with PersonAttributeExtractor() as extractor:
    features = extractor.predict('person.jpg')
# trained_classifier_pipeline.predict(features)
```

```powershell
python person_attribute_extractor.py --image person.jpg --output output/result_v7.csv
```

Default CSV: gender, skin_color, hair_color, upper_clothes, pants, dress,
skirt, hat, shoes. One categorical string per field. Confirm that the
teammate's encoder accepts Gray and other existing categories.

Diagnostics preserve raw V4 color candidates and their shares. When the
V7 rule changes a label, `garments.pants.classifier_color_decision` records
baseline, selected color, rule name and manual-review recommendation.
Optional `--multicolor` still reports candidates in descending measured
pixel share, which may differ from the classifier-selected color. The
optional garment_details includes classifier_color and the decision.

## Evidence and limitations

Offline replay of nine previously tested photos changed two targeted pants
labels from Black to Gray and preserved the other seven pants labels.
Six V7 unit tests and eight existing V4 synthetic color checks passed.
Unit tests include representative reconstructed summaries and safeguards;
no independent real black-pants validation or end-to-end model-weight
inference was performed in the patch build environment. A truly black
fabric under some lighting may still trigger the new rule. Before pushing,
run local inference and compare with the saved V6 predictions. Keep V6
recoverable through Git history. Do not commit personal test photos or
outputs.

```powershell
python test_color_v7.py
python test_color_v4.py
```
