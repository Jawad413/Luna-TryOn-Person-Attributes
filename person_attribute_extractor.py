"""Single-person image -> fixed nine-column categorical Pandas DataFrame."""
from pathlib import Path
import argparse
import json
import sys
import time
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from schema import FEATURE_COLUMNS, make_row
from export_multicolor_v5 import export, multicolor_record
from color_v7 import apply_pants_correction
from color_v4 import sample, representative, clothing_colors, MIN_PIXELS, MIN_FRACTION
from appearance_v4 import prepare, classify_tta, FACE_THRESHOLD, APPEARANCE_THRESHOLD, MIN_AGREEMENT, MIN_FACE_SIDE

ROOT = Path(__file__).resolve().parent
EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
GARMENTS = {'upper_clothes': (4,), 'pants': (6,), 'dress': (7,), 'skirt': (5,), 'hat': (1,), 'shoes': (9, 10)}
EXPECTED = {1:'Hat',4:'Upper-clothes',5:'Skirt',6:'Pants',7:'Dress',9:'Left-shoe',10:'Right-shoe'}
MODEL_FILES = ['selfie_multiclass_256x256.tflite', 'gender/face-detection-retail-0004.xml', 'gender/face-detection-retail-0004.bin', 'gender/age-gender-recognition-retail-0013.xml', 'gender/age-gender-recognition-retail-0013.bin', 'clothes/config.json', 'clothes/preprocessor_config.json', 'clothes/model.safetensors']

class PersonAttributeExtractor:
    def __init__(self, model_dir=ROOT/'models'):
        model_dir = Path(model_dir)
        missing = [str(model_dir / f) for f in MODEL_FILES if not (model_dir/f).is_file()]
        if missing:
            raise FileNotFoundError('Missing model files; see README and verify_models.py:\n'+'\n'.join(missing))
        # Avoid the optional TensorFlow import that conflicted with NumPy on the original PC.
        # Only during import; do not alter installed packages or leave sys.modules patched.
        absent = 'tensorflow' not in sys.modules
        if absent:
            sys.modules['tensorflow'] = None
        try:
            import mediapipe as mp
            import torch
            import torch.nn.functional as F
            import openvino as ov
            from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
        finally:
            if absent:
                sys.modules.pop('tensorflow', None)
        self.mp, self.torch, self.F = mp, torch, F
        self.core = ov.Core()
        self.detector = self.core.compile_model(str(model_dir/'gender/face-detection-retail-0004.xml'), 'CPU')
        self.classifier = self.core.compile_model(str(model_dir/'gender/age-gender-recognition-retail-0013.xml'), 'CPU')
        self.prob_port = self.classifier.output('prob')
        self.processor = SegformerImageProcessor.from_pretrained(str(model_dir/'clothes'), local_files_only=True)
        self.clothes_model = SegformerForSemanticSegmentation.from_pretrained(str(model_dir/'clothes'), local_files_only=True).to('cpu').eval()
        for idx, name in EXPECTED.items():
            if self.clothes_model.config.id2label.get(idx) != name:
                raise ValueError(f'Unexpected SegFormer label {idx}')
        options = mp.tasks.vision.ImageSegmenterOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model_dir/'selfie_multiclass_256x256.tflite')), running_mode=mp.tasks.vision.RunningMode.IMAGE, output_category_mask=True, output_confidence_masks=True)
        self.segmenter = mp.tasks.vision.ImageSegmenter.create_from_options(options)
        if list(self.segmenter.labels) != ['background','hair','body-skin','face-skin','clothes','others']:
            self.close()
            raise ValueError('Unexpected MediaPipe model labels')

    def close(self):
        if getattr(self, 'segmenter', None) is not None:
            self.segmenter.close()
            self.segmenter = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _appearance(self, rgb):
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h,w = bgr.shape[:2]
        detections = self.detector([prepare(bgr, (300,300))])[self.detector.output(0)].reshape(-1,7)
        faces = []
        for image_id, _, score, x1,y1,x2,y2 in detections:
            if image_id < 0 or score < FACE_THRESHOLD:
                continue
            x1,x2 = np.clip([np.floor(x1*w),np.ceil(x2*w)],0,w).astype(int)
            y1,y2 = np.clip([np.floor(y1*h),np.ceil(y2*h)],0,h).astype(int)
            if x2>x1 and y2>y1:
                faces.append((float(score),int(x1),int(y1),int(x2),int(y2)))
        if len(faces)>1:
            raise ValueError('Multiple faces detected; supply a single-person image or crop')
        info = {'face_count':len(faces)}
        if not faces:
            return 'Unknown', info
        score,x1,y1,x2,y2 = faces[0]
        info['face_detection_score'] = score
        info['face_bbox_xyxy'] = [x1,y1,x2,y2]
        if min(x2-x1,y2-y1)<MIN_FACE_SIDE:
            return 'Unknown', info
        probs,idx,agreement,_ = classify_tta(bgr,(x1,y1,x2,y2),self.classifier,self.prob_port)
        info.update(model_score=float(probs[idx]), agreement=agreement)
        return (('Female','Male')[idx] if probs[idx]>=APPEARANCE_THRESHOLD and agreement>=MIN_AGREEMENT else 'Unknown'),info

    def _segment_masks(self, rgb):
        h,w = rgb.shape[:2]
        result = self.segmenter.segment(self.mp.Image(
            image_format=self.mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb)))
        cat = result.category_mask.numpy_view().copy().squeeze()
        if cat.shape != (h,w):
            cat = cv2.resize(cat,(w,h),interpolation=cv2.INTER_NEAREST)
        confs = {}
        for idx in (1,2,3):
            conf = result.confidence_masks[idx].numpy_view().copy().squeeze()
            if conf.shape != (h,w):
                conf = cv2.resize(conf,(w,h),interpolation=cv2.INTER_LINEAR)
            confs[idx] = conf
        return cat, confs

    def _skin_hair(self, rgb, face_box=None):
        h,w = rgb.shape[:2]
        cat, confs = self._segment_masks(rgb)
        regions = {k: sample(rgb, (cat==idx)&(confs[idx]>=0.70))
                   for k,idx in [('face',3),('body',2),('hair',1)]}
        source = 'face' if regions['face'][1]>=MIN_PIXELS else 'body' if regions['body'][1]>=MIN_PIXELS else None
        skin = representative(regions[source][0],'skin') if source else None
        hp,n = regions['hair']
        minimum = max(MIN_PIXELS, int(np.ceil(h*w*MIN_FRACTION)))
        hair = representative(hp,'hair') if n>=minimum else None
        diagnostic = {'full_image': {'category_pixels': int(np.count_nonzero(cat==1)),
                                     'accepted_pixels': int(n),
                                     'minimum_pixels': minimum,
                                     'confidence_threshold': 0.70,
                                     'max_hair_confidence': float(confs[1].max())},
                      'source': 'full_image' if hair else None,
                      'head_crop': None}
        # Retry ONLY if the strict original mask failed and a single face was found.
        # A crop makes small heads larger relative to the 256x256 segmenter input.
        if hair is None and face_box is not None:
            x1,y1,x2,y2 = map(int,face_box)
            fw,fh = x2-x1,y2-y1
            left = max(0, int(np.floor(x1-0.30*fw)))
            right = min(w, int(np.ceil(x2+0.30*fw)))
            top = max(0, int(np.floor(y1-0.70*fh)))
            bottom = min(h, int(np.ceil(y2+0.15*fh)))
            crop = rgb[top:bottom,left:right]
            if min(crop.shape[:2]) >= 16:
                try:
                    cc, cf = self._segment_masks(crop)
                    mask = (cc==1)&(cf[1]>=0.55)
                    # Reject tiny isolated fragments, and require a coherent region.
                    nc, components, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
                    if nc > 1:
                        largest = 1 + int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
                        mask = components == largest
                    pixels, count = sample(crop,mask)
                    crop_min = max(60, int(np.ceil(crop.shape[0]*crop.shape[1]*0.003)))
                    mean_conf = float(cf[1][mask].mean()) if count else None
                    diagnostic['head_crop'] = {'bbox_xyxy':[left,top,right,bottom],
                        'category_pixels':int(np.count_nonzero(cc==1)),
                        'accepted_pixels':int(count),'minimum_pixels':crop_min,
                        'confidence_threshold':0.55,'mean_confidence':mean_conf}
                    if count>=crop_min and mean_conf is not None and mean_conf>=0.65:
                        hair = representative(pixels,'hair')
                        diagnostic['source'] = 'head_crop'
                except (ValueError, RuntimeError, cv2.error) as exc:
                    diagnostic['head_crop'] = {'error':str(exc)}
        return skin,hair,{'skin_source':source,'skin':skin,'hair':hair,
                          'hair_mask_diagnostics':diagnostic}

    def _clothes(self,rgb):
        h,w=rgb.shape[:2]
        scale=min(1.,1024/max(h,w))
        wh,ww=max(1,round(h*scale)),max(1,round(w*scale))
        inputs=self.processor(images=Image.fromarray(rgb),return_tensors='pt')
        with self.torch.inference_mode():
            logits=self.clothes_model(**inputs).logits
            logits=self.F.interpolate(logits,size=(wh,ww),mode='bilinear',align_corners=False)
            scores,labels=logits.softmax(dim=1).max(dim=1)
        labels,scores=labels[0].cpu().numpy(),scores[0].cpu().numpy()
        min_pixels=max(12,int(np.ceil(np.count_nonzero(labels!=0)*0.0005)))
        garments,details={},{}
        for key,ids in GARMENTS.items():
            mask=np.isin(labels,ids)&(scores>=0.45)
            n,components,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
            keep=np.zeros(n,dtype=bool)
            keep[1:]=stats[1:,cv2.CC_STAT_AREA]>=max(4,min_pixels//4)
            mask=keep[components]
            if int(mask.sum())<min_pixels:
                continue
            confidence=float(scores[mask].mean())
            if confidence<0.75:
                continue
            full=cv2.resize(mask.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST).astype(bool)
            pixels,count=sample(rgb,full)
            colors,color_info=clothing_colors(pixels, return_details=True) if len(pixels)>=100 else ([], {})
            garments[key]=colors[0]['name'] if colors else None
            details[key]={'region_score':confidence,'pixels':count,'color_candidates':colors,'color_diagnostics':color_info}
        return garments,details

    def predict_with_details(self,image_path):
        start=time.perf_counter()
        with Image.open(image_path) as im:
            rgb=np.array(ImageOps.exif_transpose(im).convert('RGB'))
        gender,gender_info=self._appearance(rgb)
        skin,hair,skin_info=self._skin_hair(rgb,gender_info.get('face_bbox_xyxy'))
        garments,clothes_info=self._clothes(rgb)
        apply_pants_correction(garments, clothes_info)
        row=make_row(gender,skin['name'] if skin else None,hair['name'] if hair else None,garments)
        return pd.DataFrame([row],columns=FEATURE_COLUMNS,dtype=str), {'image':str(image_path),'appearance':gender_info,'skin_hair':skin_info,'garments':clothes_info,'elapsed_ms':round((time.perf_counter()-start)*1000,2)}

    def predict_with_multicolor(self, image_path):
        """Return (nine-column classifier DataFrame, multicolor record) from one inference."""
        features, details = self.predict_with_details(image_path)
        record = multicolor_record(features.iloc[0].to_dict(), {**details, 'csv_row': 1})
        return features, record

    def predict(self,image_path):
        """One row, exactly nine columns; no model scores or IDs."""
        return self.predict_with_details(image_path)[0]

    def predict_batch(self,paths):
        """Fail explicitly on errors; output row order matches supplied paths."""
        frames=[self.predict(p) for p in paths]
        return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(columns=FEATURE_COLUMNS,dtype=str)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--image',type=Path)
    group.add_argument('--input-dir',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'output/person_attributes.csv')
    parser.add_argument('--model-dir',type=Path,default=ROOT/'models')
    parser.add_argument('--multicolor', action='store_true', help='Also export optional multicolor JSON; never changes classifier CSV')
    args=parser.parse_args()
    paths=[args.image] if args.image else sorted(p for p in args.input_dir.iterdir() if p.is_file() and p.suffix.lower() in EXT)
    if not paths:
        parser.error('No supported input images')
    rows,details,errors=[],[],[]
    with PersonAttributeExtractor(args.model_dir) as extractor:
        for p in paths:
            try:
                df,info=extractor.predict_with_details(p)
                rows.append(df)
                details.append({'csv_row':len(rows),**info})
                print(f'{p.name}: {df.iloc[0].to_dict()}',flush=True)
            except Exception as e:
                errors.append({'image':str(p),'error':str(e)})
                print(f'ERROR {p}: {e}',file=sys.stderr,flush=True)
    result=pd.concat(rows,ignore_index=True) if rows else pd.DataFrame(columns=FEATURE_COLUMNS,dtype=str)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(args.output,index=False,encoding='utf-8')
    sidecar=args.output.with_suffix('.diagnostics.json')
    sidecar.write_text(json.dumps({'successful':details,'errors':errors},indent=2),encoding='utf-8')
    print(f'Completed {len(rows)}/{len(paths)}. CSV: {args.output}\nDiagnostics: {sidecar}')
    if args.multicolor:
        multicolor_path = args.output.with_suffix('.multicolor.json')
        export(args.output, sidecar, multicolor_path)
        print(f'Multicolor: {multicolor_path}')
    return int(bool(errors))

if __name__=='__main__':
    raise SystemExit(main())
