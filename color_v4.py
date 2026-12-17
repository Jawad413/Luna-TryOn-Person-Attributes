"""Predict visible skin, hair and clothing colors from saved segmentation masks.

Run from any directory. No MediaPipe/TensorFlow import or new packages needed.
Writes color_predictions_v4.json and color_predictions_v4.csv in output_results.
Four visible skin color categories; heuristic shade merging for clothing.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
SAMPLE_SIZE = 30000
MIN_PIXELS = 100
MIN_FRACTION = 0.001  # 0.1% of image area (hair only)
MIN_CLOTHES_SHARE = 0.12  # secondary color threshold

# Reference swatches: multiple shades can share the same color family.
SKIN = {
    "white": ["F3D4C3", "EAC5B2", "DDBAA3", "D5B4A1", "C9AA98"],
    "wheatish": ["C69A7C", "D2A181", "BB8664", "B98570", "AC7957"],
    "brown": ["91634F", "996D59", "A37B6C", "684739", "79513F", "583B32"],
    "black": ["3A2822", "493128"],
}
HAIR = {
    "black": ["111111", "242323", "343332", "17191D"],
    "dark brown": ["21140F", "352319", "493125", "523D33"],
    "brown": ["694630", "895D3E", "755646"],
    "light brown": ["A37B53", "B48F68"],
    "blonde": ["D4BA79", "C6A564", "E7D5A0", "B69B67"],
    "red / auburn": ["873D22", "B5572F", "6D3024"],
    "gray": ["777777", "999999", "B8B8B6", "535659"],
    "white": ["E5E3DF", "F2F2ED"],
}
CLOTHES = {
    "black": ["111111", "252525"],
    "gray": ["555555", "888888", "B5B5B5", "D0D0D0"],
    "white": ["F5F5F5", "E9E9E9", "FFFDFC"],
    "red": ["CB2529", "8F2029", "EE5751", "641A23"],
    "orange": ["E87C27", "B85C26", "FFAA5D"],
    "yellow": ["EACC37", "FAE886", "B5A15B", "9B853E",
               "D5CE9A", "8D8664", "ADA57E", "F1E9C0"],
    "green": ["268341", "66A34A", "14552D", "758A3A", "37561E",
              "A4B969", "B2D5AE"],
    "blue": ["0055AA", "004A9E", "011D43", "324964", "4F79AE",
             "79ABDA", "CDE9FA", "A1C4E4", "14283D", "222F58"],
    "cyan / teal": ["16A9B8", "267C80", "075F65", "90D5D4"],
    "purple": ["743C99", "493268", "B192CB", "9B67B0"],
    "pink": ["E39DB3", "C98D91", "D8BAC1", "A26665", "874543",
             "F1D4DA", "E65F9B"],
    "brown": ["69442B", "966846", "4A3022", "B48761"],
    "beige": ["D3BEA5", "A89880", "EFE2CE", "C3B7A2"],
}

def lab(rgb):
    a = np.asarray(rgb, dtype=np.float32).reshape(-1, 1, 3) / 255.0
    return cv2.cvtColor(a, cv2.COLOR_RGB2LAB).reshape(-1, 3)

def palette_arrays(palette):
    names, colors = [], []
    for name, swatches in palette.items():
        for h in swatches:
            names.append(name)
            colors.append([int(h[i:i+2], 16) for i in (0, 2, 4)])
    return names, lab(colors)

PALETTES = {key: palette_arrays(p) for key,p in
            [("skin", SKIN), ("hair", HAIR), ("clothes", CLOTHES)]}

def classify(rgb, kind):
    names, refs = PALETTES[kind]
    distances = np.linalg.norm(refs - lab([rgb])[0], axis=1)
    nearest = names[int(np.argmin(distances))]
    # Preserve chromatic evidence in very dark blue clusters. Do not force
    # near-black pixels with weak channel differences into a hue category.
    if kind == "clothes" and nearest == "black":
        r, g, b = map(float, rgb)
        hue, sat, value = cv2.cvtColor(
            np.asarray([[rgb]], dtype=np.float32) / 255.0,
            cv2.COLOR_RGB2HSV)[0, 0]
        if (190 <= hue <= 250 and sat >= 0.40 and
                b >= 24 and b - r >= 16 and b - g >= 5):
            return "blue"
    return nearest

def sample(rgb, mask, seed=42):
    if mask.shape != rgb.shape[:2]:
        raise ValueError("Mask and original image dimensions differ")
    indices = np.flatnonzero(mask)
    count = len(indices)
    if count > SAMPLE_SIZE:
        indices = np.random.default_rng(seed).choice(
            indices, SAMPLE_SIZE, replace=False)
    return rgb.reshape(-1, 3)[indices], count

def read_mask(folder, name):
    with Image.open(folder / name) as im:
        return np.asarray(im.convert("L")) > 127

def swatch(pixels, kind, name=None):
    rgb = np.rint(np.median(pixels, axis=0)).astype(int).tolist()
    return {"name": name or classify(rgb, kind), "rgb": rgb,
            "hex": "#{:02X}{:02X}{:02X}".format(*rgb)}

def representative(pixels, kind):
    # Discard extreme shadows/highlights by LAB lightness. Retain midtones.
    light = lab(pixels)[:, 0]
    lo, hi = np.percentile(light, [10, 90])
    kept = pixels[(light >= lo) & (light <= hi)]
    return swatch(kept if len(kept) else pixels, kind)

def clothing_colors(pixels, return_details=False):
    points = lab(pixels)
    k = min(7, len(points), len(np.unique(pixels, axis=0)))
    cv2.setRNGSeed(42)
    _, labels, _ = cv2.kmeans(
        points, k, None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.1),
        3, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    groups = {}
    for i in range(k):
        part = pixels[labels == i]
        if not len(part):
            continue
        name = swatch(part, "clothes")["name"]
        groups.setdefault(name, []).append(part)
    # Estimate shaded white only from evidence inside the garment mask.
    # Do not globally brighten the image or change skin/hair RGB values.
    # Observed swatches remain raw; the inferred color name can differ.
    chroma = np.linalg.norm(points[:, 1:], axis=1)
    neutral = chroma <= 15
    bright = neutral & (points[:, 0] >= 82)
    neutral_n = int(neutral.sum())
    bright_n = int(bright.sum())
    anchor_ok = (bright_n >= max(30, 0.05 * len(points)) and
                 bright_n >= 0.10 * neutral_n)
    diagnostic = {'sampled_pixels': len(pixels),
                  'neutral_percent': round(100*neutral_n/len(points), 2),
                  'bright_neutral_percent': round(100*bright_n/len(points), 2),
                  'white_anchor_accepted': bool(anchor_ok),
                  'clusters_before_merging': [], 'white_merge_decisions': []}
    for name, parts in groups.items():
        for part in parts:
            center = np.median(lab(part), axis=0)
            diagnostic['clusters_before_merging'].append({**swatch(part, 'clothes', name),
                'share_percent': round(100*len(part)/len(points), 2),
                'lab_median': [round(float(x), 2) for x in center]})
    if anchor_ok and groups.get('gray'):
        anchor_ab = np.median(points[bright, 1:], axis=0)
        kept = []
        for part in groups['gray']:
            center = np.median(lab(part), axis=0)
            lightness = float(center[0])
            chroma_gap = float(np.linalg.norm(center[1:] - anchor_ab))
            # Continuous neutral tones between this cluster and the highlight
            # support shading. A gap suggests distinct gray and white fabric.
            compatible = neutral & (np.linalg.norm(points[:, 1:] - anchor_ab, axis=1) <= 12)
            edges = np.linspace(lightness, 82, 5)
            counts = [int(np.count_nonzero(compatible & (points[:,0]>=lo) & (points[:,0]<hi)))
                      for lo,hi in zip(edges[:-1],edges[1:])] if lightness < 82 else []
            connected = bool(counts and min(counts) >= max(5, 0.003*neutral_n))
            merge = (57 <= lightness < 82 and np.linalg.norm(center[1:]) <= 15
                     and chroma_gap <= 12 and (connected or lightness >= 78))
            diagnostic['white_merge_decisions'].append({
                'rgb': swatch(part,'clothes','gray')['rgb'],
                'lightness': round(lightness,2), 'anchor_chroma_gap':round(chroma_gap,2),
                'intermediate_tone_counts':counts, 'merged_into_white':bool(merge)})
            if merge:
                groups.setdefault('white', []).append(part)
            else:
                kept.append(part)
        if kept:
            groups['gray'] = kept
        else:
            groups.pop('gray', None)
    # A yellow garment can look beige or brown under varying light.
    # Merge compatible chromatic clusters only when yellow is dominant.
    # Keep neutral colors and unrelated hues separate; this is a heuristic,
    # not a garment-instance detector.
    dominant = max(groups, key=lambda n: sum(len(p) for p in groups[n]))
    if dominant == "yellow":
        primary = np.concatenate(groups[dominant])
        ref = np.median(lab(primary), axis=0)[1:]
        ref_hue = np.degrees(np.arctan2(ref[1], ref[0])) % 360
        for name in ("beige", "brown"):
            kept = []
            for part in groups.get(name, []):
                ab = np.median(lab(part), axis=0)[1:]
                hue = np.degrees(np.arctan2(ab[1], ab[0])) % 360
                gap = abs((hue - ref_hue + 180) % 360 - 180)
                if np.linalg.norm(ab) >= 8 and gap <= 30:
                    groups[dominant].append(part)
                else:
                    kept.append(part)
            if kept:
                groups[name] = kept
            else:
                groups.pop(name, None)
    results = []
    for name, parts in groups.items():
        part = np.concatenate(parts)
        item = swatch(part, "clothes", name)
        item["share_percent"] = round(100 * len(part) / len(pixels), 2)
        results.append(item)
    results.sort(key=lambda item: item["share_percent"], reverse=True)
    candidates = [item for i,item in enumerate(results)
                  if i == 0 or item["share_percent"] >= MIN_CLOTHES_SHARE * 100]
    diagnostic['all_color_groups'] = results
    diagnostic['white_inference_applied'] = any(d['merged_into_white'] for d in diagnostic['white_merge_decisions'])
    return (candidates, diagnostic) if return_details else candidates

def predict(folder):
    with Image.open(folder / "01_original.png") as im:
        rgb = np.asarray(im.convert("RGB"))
    total = rgb.shape[0] * rgb.shape[1]
    masks = {}
    for key, file in [
        ("face", "mask_3_face-skin.png"),
        ("body", "mask_2_body-skin.png"),
        ("hair", "mask_1_hair.png"),
        ("clothes", "mask_4_clothes.png"),
    ]:
        pixels, count = sample(rgb, read_mask(folder, file))
        masks[key] = (pixels, count)
    face, nf = masks["face"]
    body, nb = masks["body"]
    hair, nh = masks["hair"]
    clothes, nc = masks["clothes"]
    skin_source = "face" if nf >= MIN_PIXELS else "body" if nb >= MIN_PIXELS else None
    skin = representative(masks[skin_source][0], "skin") if skin_source else None
    if skin:
        skin["source"] = skin_source
    hair_result = representative(hair, "hair") if nh >= max(MIN_PIXELS, total * MIN_FRACTION) else None
    return {
        "image": folder.name,
        "skin": skin,
        "hair": hair_result,
        "clothes": clothing_colors(clothes) if nc >= MIN_PIXELS else [],
        "mask_coverage_percent": {key: round(count / total * 100, 3)
                                  for key, (_, count) in masks.items()},
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "output_results")
    args = parser.parse_args()
    root = args.results
    if not root.is_dir():
        parser.error(f"Results directory not found: {root}")
    folders = sorted(p for p in root.iterdir()
                     if p.is_dir() and (p / "01_original.png").is_file())
    if not folders:
        parser.error(f"No segmentation results found in {root}")
    predictions = []
    errors = []
    for folder in folders:
        try:
            row = predict(folder)
            predictions.append(row)
            print("\n" + "=" * 65)
            print(row["image"])
            for key in ("skin", "hair"):
                item = row[key]
                print(f"{key.upper():8s}: {item['name']} {item['hex']}"
                      if item else f"{key.upper():8s}: Not detected")
            for i, item in enumerate(row["clothes"], 1):
                print(f"CLOTHES {i}: {item['name']} {item['hex']} "
                      f"({item['share_percent']:.1f}% of clothing pixels)")
            if not row["clothes"]:
                print("CLOTHES : Not detected")
        except (OSError, ValueError, cv2.error) as exc:
            errors.append({"image": folder.name, "error": str(exc)})
            print(f"ERROR {folder.name}: {exc}")
    json_path = root / "color_predictions_v4.json"
    csv_path = root / "color_predictions_v4.csv"
    json_path.write_text(json.dumps({"predictions": predictions, "errors": errors},
                                    indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8-sig") as out:
        fields = ["image", "skin_color", "skin_hex", "skin_source",
                  "hair_color", "hair_hex", "clothes_colors", "clothes_hex",
                  "clothes_percent"]
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        for p in predictions:
            s, h, c = p["skin"] or {}, p["hair"] or {}, p["clothes"]
            writer.writerow({
                "image": p["image"],
                "skin_color": s.get("name", "Not detected"),
                "skin_hex": s.get("hex", ""),
                "skin_source": s.get("source", ""),
                "hair_color": h.get("name", "Not detected"),
                "hair_hex": h.get("hex", ""),
                "clothes_colors": "; ".join(x["name"] for x in c),
                "clothes_hex": "; ".join(x["hex"] for x in c),
                "clothes_percent": "; ".join(str(x["share_percent"]) for x in c),
            })
    print(f"\nCompleted {len(predictions)}/{len(folders)} images.")
    print(f"JSON: {json_path}\nCSV: {csv_path}")

if __name__ == "__main__":
    main()
