"""Face crop preprocessing and TTA reused from tested V3; V4 thresholds."""
import cv2
import numpy as np
FACE_THRESHOLD = 0.85
APPEARANCE_THRESHOLD = 0.75
MIN_FACE_SIDE = 40
CROP_SCALES = (1.0, 0.95, 1.05, 1.15)
MIN_AGREEMENT = 0.75

def prepare(bgr, size):
    return np.ascontiguousarray(cv2.resize(bgr, size).transpose(2, 0, 1)[None], dtype=np.float32)

def classify_tta(bgr, box, classifier, prob_port):
    """Average scores from small crop variations and horizontal reflections."""
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    bw, bh = x2 - x1, y2 - y1
    details = []
    for scale in CROP_SCALES:
        if scale == 1.0:
            a, b, c, d = x1, y1, x2, y2
        else:
            a = max(0, int(np.floor(cx - bw * scale / 2)))
            b = max(0, int(np.floor(cy - bh * scale / 2)))
            c = min(w, int(np.ceil(cx + bw * scale / 2)))
            d = min(h, int(np.ceil(cy + bh * scale / 2)))
        crop = bgr[b:d, a:c]
        if crop.size == 0:
            raise ValueError('Empty face crop')
        for flipped in (False, True):
            view = cv2.flip(crop, 1) if flipped else crop
            probs = classifier([prepare(view, (62, 62))])[prob_port].reshape(-1)
            if len(probs) != 2 or not np.isfinite(probs).all():
                raise ValueError('Unexpected classifier output')
            if np.any(probs < 0) or not np.isclose(probs.sum(), 1, atol=0.01):
                raise ValueError('Expected two softmax scores')
            details.append({'scale': scale, 'flipped': flipped,
                            'box_xyxy': [a,b,c,d],
                            'scores': {'Female': float(probs[0]), 'Male': float(probs[1])}})
    scores = np.array([[v['scores']['Female'], v['scores']['Male']] for v in details])
    mean = scores.mean(axis=0)
    idx = int(mean.argmax())
    agreement = float(np.mean(scores[:, idx] > scores[:, 1-idx]))
    return mean, idx, agreement, details

