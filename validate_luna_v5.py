"""Run original vs V4 + V5 on the same images; never overwrite earlier runs."""
import argparse
import csv
import json
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from export_multicolor_v5 import export, FEATURES, GARMENTS

ROOT = Path(__file__).resolve().parent
EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

def write_csv(path, fields, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def load_run(path, expected):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != FEATURES:
            raise ValueError(f'Unexpected schema: {path}')
        rows = list(reader)
    d = json.loads(path.with_suffix('.diagnostics.json').read_text(encoding='utf-8-sig'))
    if sorted(x['csv_row'] for x in d['successful']) != list(range(1, len(rows)+1)):
        raise ValueError(f'Row index mismatch: {path}')
    ok, errors = {}, {}
    for item in d['successful']:
        key = str(Path(item['image']).resolve())
        if key in ok: raise ValueError(f'Duplicate image: {key}')
        ok[key] = (rows[item['csv_row']-1], item)
    for item in d['errors']:
        key = str(Path(item['image']).resolve())
        if key in errors or key in ok: raise ValueError(f'Duplicate image: {key}')
        errors[key] = item['error']
    if set(ok) | set(errors) != expected:
        raise ValueError(f'Image inventory mismatch: {path}')
    return ok, errors

def present(v):
    return v.strip().casefold() not in ('unknown', 'none', '', 'not detected')

def stats(ok, errors, total):
    times = [x[1]['elapsed_ms']/1000 for x in ok.values()]
    return {'attempted':total, 'successful':len(ok), 'failed':len(errors),
            'coverage_counts':{k:sum(present(x[0][k]) for x in ok.values()) for k in FEATURES},
            'mean_seconds_per_success':round(statistics.mean(times), 4) if times else None,
            'median_seconds_per_success':round(statistics.median(times), 4) if times else None,
            'min_seconds':round(min(times),4) if times else None,
            'max_seconds':round(max(times),4) if times else None}

def summarize(paths, old, old_errors, new, new_errors, multi, out):
    mult = {str(Path(x['image']).resolve()):x['features'] for x in multi['successful']}
    if set(mult) != set(new): raise ValueError('Multicolor image inventory mismatch')
    report, review = [], []
    changes = dict.fromkeys(FEATURES, 0)
    comparable = 0
    for p in paths:
        key = str(p.resolve())
        a, b = old.get(key), new.get(key)
        rec = {'image':p.name, 'original_error':old_errors.get(key,''), 'v4_error':new_errors.get(key,''),
               'original_ms':a[1]['elapsed_ms'] if a else '', 'v4_ms':b[1]['elapsed_ms'] if b else ''}
        if a and b:
            comparable += 1
        changed = []
        for f in FEATURES:
            rec['original_'+f] = a[0][f] if a else ''
            rec['v4_'+f] = b[0][f] if b else ''
            if a and b and a[0][f].casefold()!=b[0][f].casefold():
                changed.append(f); changes[f]+=1
        for f in GARMENTS:
            rec['v5_'+f] = '; '.join(mult[key][f]) if b else ''
        rec['changed_fields'] = '; '.join(changed)
        report.append(rec)
        # Leave reference annotations blank for independent human review.
        review.append({'image':p.name, **{'expected_'+f:'' for f in FEATURES if f != 'gender'}, 'notes':''})
    write_csv(out/'comparison.csv', list(report[0]), report)
    write_csv(out/'manual_review_template.csv', list(review[0]), review)
    summary = {'original':stats(old,old_errors,len(paths)), 'v4':stats(new,new_errors,len(paths)),
               'comparable_images':comparable, 'changed_fields_counts':changes,
               'v4_hair_head_crop_count':sum(x[1].get('skin_hair',{}).get('hair_mask_diagnostics',{}).get('source')=='head_crop' for x in new.values()),
               'v5_multicolor_garment_counts':{f:sum(len(x[f])>1 for x in mult.values()) for f in GARMENTS},
               'note':'Coverage and differences are not accuracy. Timing excludes initialization. Manually review visible colors; secondary clusters can be shadows. None can be a correct absent garment.'}
    (out/'summary.json').write_text(json.dumps(summary, indent=2),encoding='utf-8')
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,default=ROOT/'validation_images')
    p.add_argument('--model-dir',type=Path,default=ROOT/'models')
    p.add_argument('--output-root',type=Path,default=ROOT/'output'/'validation')
    a=p.parse_args()
    folder=a.input_dir.resolve()
    if not folder.is_dir(): p.error(f'Input directory does not exist: {folder}')
    paths=sorted(x for x in folder.iterdir() if x.is_file() and x.suffix.lower() in EXT)
    if not paths: p.error('No supported images in input directory')
    scripts=[ROOT/'person_attribute_extractor_original.py',ROOT/'person_attribute_extractor_v4.py']
    for s in scripts:
        if not s.is_file(): p.error(f'Missing script: {s}')
    out=a.output_root.resolve()/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    print(f'Validating {len(paths)} images. Output: {out}',flush=True)
    expected={str(x.resolve()) for x in paths}
    results=[]
    for script,name in zip(scripts,('original','v4')):
        dest=out/f'{name}.csv'
        print(f'\n=== {name.upper()} ===',flush=True)
        r=subprocess.run([sys.executable,'-u',str(script),'--input-dir',str(folder),'--model-dir',str(a.model_dir.resolve()),'--output',str(dest)],cwd=ROOT)
        if not dest.is_file() or not dest.with_suffix('.diagnostics.json').is_file():
            raise RuntimeError(f'{name} stopped before writing results (exit {r.returncode}). Partial run: {out}')
        results.append(load_run(dest, expected))
    print('\n=== V5 EXPORT ===',flush=True)
    export(out/'v4.csv',out/'v4.diagnostics.json',out/'v5.json')
    multi=json.loads((out/'v5.json').read_text(encoding='utf-8'))
    summary=summarize(paths,*results[0],*results[1],multi,out)
    print('\n=== VALIDATION SUMMARY ===\n'+json.dumps(summary,indent=2))
    print(f'\nResults: {out}')
    return int(bool(results[0][1] or results[1][1]))

if __name__=='__main__':
    raise SystemExit(main())
