"""Export V4 results as multicolor JSON without rerunning inference."""
import argparse
import csv
import json
from pathlib import Path

FEATURES = ('gender', 'skin_color', 'hair_color', 'upper_clothes', 'pants', 'dress', 'skirt', 'hat', 'shoes')
GARMENTS = FEATURES[3:]


def multicolor_record(row, item):
    """Convert one categorical row and its matching diagnostics without inference."""
    features = dict(row)
    garment_details = {}
    for key in GARMENTS:
        detail = item.get('garments', {}).get(key, {})
        candidates = sorted(detail.get('color_candidates', []), key=lambda c: c['share_percent'], reverse=True)
        # Keep the same V4 color candidates (including its existing cutoff).
        if candidates:
            decision = detail.get('classifier_color_decision', {})
            if candidates[0]['name'].casefold() != row[key].casefold():
                allowed = (key == 'pants' and decision.get('rule') == 'v7_charcoal_pants'
                           and decision.get('baseline') == 'black'
                           and decision.get('selected') == 'gray'
                           and candidates[0]['name'].casefold() == 'black'
                           and row[key].casefold() == 'gray'
                           and any(c['name'].casefold() == 'gray' for c in candidates))
                if not allowed:
                    raise ValueError(f'Primary color mismatch for row {item["csv_row"]}, {key}.')
            features[key] = [c['name'].capitalize() for c in candidates]
            garment_details[key] = {'region_score': detail.get('region_score'), 'colors': candidates,
                                    'classifier_color': row[key]}
            if decision:
                garment_details[key]['classifier_color_decision'] = decision
        else:
            features[key] = []
            if row[key].casefold() not in ('none', 'unknown', ''):
                raise ValueError(f'Missing color candidates for row {item["csv_row"]}, {key}.')
    return {'image': item['image'], 'features': features, 'garment_details': garment_details}


def export(csv_path, diagnostics_path, output_path):
    with csv_path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != FEATURES:
            raise ValueError('Unexpected CSV schema; expected the original nine columns.')
        rows = list(reader)
    data = json.loads(diagnostics_path.read_text(encoding='utf-8-sig'))
    items = data['successful']
    if sorted(item['csv_row'] for item in items) != list(range(1, len(rows) + 1)):
        raise ValueError('CSV and diagnostics row counts or indices do not match.')
    results = []
    for item in sorted(items, key=lambda x: x['csv_row']):
        row = rows[item['csv_row'] - 1]
        results.append(multicolor_record(row, item))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.resolve() in (csv_path.resolve(), diagnostics_path.resolve()):
        raise ValueError('Output must not overwrite the source files.')
    output_path.write_text(json.dumps({'successful': results, 'errors': data.get('errors', [])}, indent=2, ensure_ascii=False), encoding='utf-8')
    for result in results:
        print(f'{result["image"]}: {result["features"]}')
    print(f'Exported {len(results)} images. JSON: {output_path}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv', type=Path, required=True)
    p.add_argument('--diagnostics', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    export(a.csv, a.diagnostics, a.output)
