"""Inventory local model files and record SHA-256 for reproducibility."""
from pathlib import Path
import hashlib
import json
ROOT=Path(__file__).resolve().parent/'models'
FILES=['selfie_multiclass_256x256.tflite','gender/face-detection-retail-0004.xml','gender/face-detection-retail-0004.bin','gender/age-gender-recognition-retail-0013.xml','gender/age-gender-recognition-retail-0013.bin','clothes/config.json','clothes/preprocessor_config.json','clothes/model.safetensors']
def main():
    items={}
    for f in FILES:
        p=ROOT/f
        if not p.is_file() or p.stat().st_size==0: raise FileNotFoundError(p)
        with p.open('rb') as stream:
            digest=hashlib.file_digest(stream,'sha256').hexdigest()
        items[f]={'bytes':p.stat().st_size,'sha256':digest}
        print(f'{f}: {p.stat().st_size:,} bytes')
    (ROOT/'manifest.local.json').write_text(json.dumps(items,indent=2),encoding='utf-8')
    print('Local inventory written. Hashes record identity, not authenticity; inference is the runtime check.')
if __name__=='__main__':main()
