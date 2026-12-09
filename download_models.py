"""Download official pretrained assets; review upstream terms before use."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
import shutil
from huggingface_hub import snapshot_download
ROOT=Path(__file__).resolve().parent/'models'
BASE='https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1'
SELFIE='https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite'
HF_REV='584abc1e1d260e23c0fc627c5217a09b2b461046'
def fetch(url,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.is_file():
        print('Exists:',dest); return
    temp=dest.with_suffix(dest.suffix+'.part')
    try:
        with urlopen(url,timeout=120) as source,temp.open('wb') as target:
            shutil.copyfileobj(source,target)
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
    print('Downloaded:',dest)

def main():
    fetch(SELFIE,ROOT/'selfie_multiclass_256x256.tflite')
    for model in ('face-detection-retail-0004','age-gender-recognition-retail-0013'):
        for ext in ('xml','bin'):
            fetch(f'{BASE}/{model}/FP32/{model}.{ext}',ROOT/'gender'/f'{model}.{ext}')
    snapshot_download(repo_id='mattmdjaga/segformer_b2_clothes',revision=HF_REV,local_dir=ROOT/'clothes',allow_patterns=['config.json','preprocessor_config.json','model.safetensors'])
    from verify_models import main as verify
    verify()
if __name__=='__main__': main()
