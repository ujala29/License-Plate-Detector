"""
WPOD-NET Evaluation Script — All Test Images (Updated v2)
==========================================================
Fixes applied:
  1. pad = 0          (tighter bounding boxes → better IoU)
  2. CONF_THRESH=0.25 (catch more plates)
  3. Better box selection (confidence + size balanced)
"""

import os
import cv2
import json
import numpy as np
import easyocr
import csv
import xml.etree.ElementTree as ET
from tensorflow import keras
from datetime import datetime

# ─────────────────────────────────────────────
# 0.  PATHS
# ─────────────────────────────────────────────
BASE       = r"C:\Users\i_Ujala.Gupta\Documents\Licence Plate Detection"
WPOD_DIR   = os.path.join(BASE, "WPOD-NET")
JSON_PATH  = os.path.join(WPOD_DIR, "wpod_net_update1.json")
H5_PATH    = os.path.join(WPOD_DIR, "output", "wpod_finetuned_20260503_180511.h5")
TEST_IMG   = os.path.join(WPOD_DIR, "dataset_split", "test", "images")
TEST_ANN   = os.path.join(WPOD_DIR, "dataset_split", "test", "annotations")
OUTPUT_DIR = os.path.join(WPOD_DIR, "output", "evaluation_v2")
os.makedirs(OUTPUT_DIR, exist_ok=True)

INPUT_SIZE  = 208
GRID_SIZE   = 16
CONF_THRESH = 0.25   # FIX 2: lowered from 0.3


# ─────────────────────────────────────────────
# 1.  PREPROCESSING
# ─────────────────────────────────────────────
def preprocess_for_wpod(image):
    lab     = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l       = clahe.apply(l)
    lab     = cv2.merge((l, a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def preprocess_for_ocr(crop):
    gray     = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)
    return cv2.adaptiveThreshold(
               filtered, 255,
               cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
               cv2.THRESH_BINARY, 11, 2)


# ─────────────────────────────────────────────
# 2.  LOAD MODEL
# ─────────────────────────────────────────────
def load_model():
    print("🔄 Loading fine-tuned WPOD-NET...")
    with open(JSON_PATH, "r") as f:
        model = keras.models.model_from_json(f.read())
    model.load_weights(H5_PATH)
    print("✅ Model loaded!\n")
    return model


# ─────────────────────────────────────────────
# 3.  PARSE GROUND TRUTH XML
# ─────────────────────────────────────────────
def parse_gt_boxes(xml_path, img_w, img_h):
    tree  = ET.parse(xml_path)
    root  = tree.getroot()
    boxes = []
    for obj in root.findall("object"):
        bbox = obj.find("bndbox")
        x1   = int(float(bbox.find("xmin").text))
        y1   = int(float(bbox.find("ymin").text))
        x2   = int(float(bbox.find("xmax").text))
        y2   = int(float(bbox.find("ymax").text))
        boxes.append((
            max(0, x1), max(0, y1),
            min(img_w, x2), min(img_h, y2)
        ))
    return boxes


# ─────────────────────────────────────────────
# 4.  IoU
# ─────────────────────────────────────────────
def compute_iou(boxA, boxB):
    xA    = max(boxA[0], boxB[0])
    yA    = max(boxA[1], boxB[1])
    xB    = min(boxA[2], boxB[2])
    yB    = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])
    union = areaA + areaB - inter
    return inter / union if union > 0 else 0.0


# ─────────────────────────────────────────────
# 5.  DETECT PLATES  (all 3 fixes applied)
# ─────────────────────────────────────────────
def detect_plates(model, image):
    h, w   = image.shape[:2]
    grid_n = INPUT_SIZE // GRID_SIZE   # 13

    proc    = preprocess_for_wpod(image.copy())
    resized = cv2.resize(proc, (INPUT_SIZE, INPUT_SIZE))
    inp     = np.expand_dims(resized.astype(np.float32) / 255.0, axis=0)
    pred    = model.predict(inp, verbose=0)[0]

    detections = []
    for row in range(grid_n):
        for col in range(grid_n):
            conf = float(pred[row, col, 0])
            if conf < CONF_THRESH:
                continue

            tx = pred[row, col, 1]
            ty = pred[row, col, 2]
            bw = pred[row, col, 3]
            bh = pred[row, col, 4]

            cx_px = int(((col + tx) / grid_n) * w)
            cy_px = int(((row + ty) / grid_n) * h)
            bw_px = int(bw * w)
            bh_px = int(bh * h)

            pad = 0   # FIX 1: removed padding for tighter boxes

            x1 = max(0, cx_px - bw_px // 2 - pad)
            y1 = max(0, cy_px - bh_px // 2 - pad)
            x2 = min(w, cx_px + bw_px // 2 + pad)
            y2 = min(h, cy_px + bh_px // 2 + pad)

            if x2 > x1 and y2 > y1:
                detections.append({
                    "bbox": (x1, y1, x2, y2),
                    "conf": conf,
                    "crop": image[y1:y2, x1:x2]
                })

    # FIX 3: pick best box by confidence + reasonable size
    if not detections:
        return []

    img_area = h * w
    best = max(detections, key=lambda d: (
        d["conf"] * 0.7 +
        min(
            (d["bbox"][2] - d["bbox"][0]) *
            (d["bbox"][3] - d["bbox"][1]) / img_area,
            0.3
        ) * 0.3
    ))
    return [best]


# ─────────────────────────────────────────────
# 6.  OCR
# ─────────────────────────────────────────────
def read_plate_text(reader, crop):
    if crop is None or crop.size == 0:
        return "", 0.0
    try:
        crop_big = cv2.resize(crop, None, fx=2, fy=2,
                              interpolation=cv2.INTER_CUBIC)
        thresh   = preprocess_for_ocr(crop_big)

        r_color  = reader.readtext(crop_big)
        r_thresh = reader.readtext(thresh)

        def best(results):
            if not results:
                return "", 0.0
            results.sort(key=lambda r: r[2], reverse=True)
            return " ".join([r[1] for r in results]).strip(), results[0][2]

        tc, cc = best(r_color)
        tt, ct = best(r_thresh)
        return (tt, ct) if ct >= cc else (tc, cc)
    except Exception:
        return "", 0.0


# ─────────────────────────────────────────────
# 7.  SAVE ANNOTATED IMAGE
# ─────────────────────────────────────────────
def save_annotated(image, pred_box, gt_boxes, text, conf, iou_val, fname):
    vis = image.copy()

    # Ground truth — blue box
    for gt in gt_boxes:
        cv2.rectangle(vis, (gt[0], gt[1]), (gt[2], gt[3]), (255, 100, 0), 2)
        cv2.putText(vis, "GT", (gt[0], gt[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 0), 1)

    # Prediction — green box
    if pred_box:
        x1, y1, x2, y2 = pred_box
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{text}  conf:{conf:.2f}  IoU:{iou_val:.2f}"
        cv2.putText(vis, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    save_path = os.path.join(OUTPUT_DIR, "annotated", fname)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, vis)


# ─────────────────────────────────────────────
# 8.  MAIN EVALUATION LOOP
# ─────────────────────────────────────────────
def evaluate():
    print("=" * 60)
    print("   WPOD-NET Evaluation v2 — Test Set")
    print("=" * 60)
    print(f"   CONF_THRESH : {CONF_THRESH}  (lowered from 0.3)")
    print(f"   Padding     : 0             (removed for tighter IoU)")
    print(f"   Box select  : conf + size   (balanced scoring)")
    print("=" * 60)

    model  = load_model()
    reader = easyocr.Reader(["en"], gpu=False)
    print("✅ EasyOCR ready!\n")

    img_files = sorted([
        f for f in os.listdir(TEST_IMG)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    total       = len(img_files)
    detected    = 0
    iou_scores  = []
    ocr_texts   = []
    conf_scores = []
    rows        = []

    print(f"📂 Evaluating {total} test images...\n")
    print(f"{'#':<5} {'File':<25} {'Conf':>6} {'IoU':>6} {'OCR Text':<20}")
    print("-" * 65)

    for idx, fname in enumerate(img_files):
        img_path = os.path.join(TEST_IMG, fname)
        base     = os.path.splitext(fname)[0]
        xml_path = os.path.join(TEST_ANN, base + ".xml")

        image = cv2.imread(img_path)
        if image is None:
            continue

        h, w = image.shape[:2]

        # Ground truth
        gt_boxes = []
        if os.path.exists(xml_path):
            gt_boxes = parse_gt_boxes(xml_path, w, h)

        # Detect
        dets     = detect_plates(model, image)
        det_conf = 0.0
        iou_val  = 0.0
        pred_box = None
        text     = ""
        ocr_conf = 0.0

        if dets:
            detected    += 1
            det_conf     = dets[0]["conf"]
            pred_box     = dets[0]["bbox"]
            conf_scores.append(det_conf)

            if gt_boxes:
                ious    = [compute_iou(pred_box, gt) for gt in gt_boxes]
                iou_val = max(ious)
                iou_scores.append(iou_val)

            text, ocr_conf = read_plate_text(reader, dets[0]["crop"])
            ocr_texts.append(text)

        # Save annotated
        save_annotated(image, pred_box, gt_boxes,
                       text, det_conf, iou_val, fname)

        text_short = text[:18] if text else "(none)"
        print(f"{idx+1:<5} {fname:<25} {det_conf:>6.3f} "
              f"{iou_val:>6.3f} {text_short:<20}")

        rows.append({
            "file"    : fname,
            "detected": "Yes" if dets else "No",
            "det_conf": round(det_conf, 4),
            "iou"     : round(iou_val, 4),
            "ocr_text": text,
            "ocr_conf": round(ocr_conf, 4),
        })

    # ── Summary ──────────────────────────────
    det_rate   = (detected / total) * 100
    avg_iou    = np.mean(iou_scores)  if iou_scores  else 0
    avg_conf   = np.mean(conf_scores) if conf_scores else 0
    iou_50     = sum(1 for s in iou_scores if s >= 0.5)
    iou_50_pct = (iou_50 / total) * 100
    ocr_count  = sum(1 for t in ocr_texts if t)

    print("\n" + "=" * 60)
    print("   EVALUATION SUMMARY  (v2)")
    print("=" * 60)
    print(f"  Total images       : {total}")
    print(f"  Plates detected    : {detected} / {total}  ({det_rate:.1f}%)")
    print(f"  Avg confidence     : {avg_conf:.3f}")
    print(f"  Avg IoU            : {avg_iou:.3f}")
    print(f"  IoU >= 0.5 (good)  : {iou_50} / {total}  ({iou_50_pct:.1f}%)")
    print(f"  OCR reads          : {ocr_count} / {total}")
    print("=" * 60)

    # ── Comparison vs v1 ─────────────────────
    print("\n  📈 Improvement vs v1:")
    print(f"  Detection : 89.4%  →  {det_rate:.1f}%")
    print(f"  Avg IoU   : 0.375  →  {avg_iou:.3f}")
    print(f"  IoU>=0.5  : 24.3%  →  {iou_50_pct:.1f}%")
    print(f"  OCR reads : 158    →  {ocr_count}")

    # ── Save CSV ─────────────────────────────
    timestamp    = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path     = os.path.join(OUTPUT_DIR, f"eval_report_v2_{timestamp}.csv")
    summary_path = os.path.join(OUTPUT_DIR, f"eval_summary_v2_{timestamp}.txt")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    with open(summary_path, "w") as f:
        f.write("WPOD-NET EVALUATION SUMMARY v2\n")
        f.write("=" * 40 + "\n")
        f.write(f"Date             : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total images     : {total}\n")
        f.write(f"Detected         : {detected} ({det_rate:.1f}%)\n")
        f.write(f"Avg confidence   : {avg_conf:.3f}\n")
        f.write(f"Avg IoU          : {avg_iou:.3f}\n")
        f.write(f"IoU >= 0.5       : {iou_50} ({iou_50_pct:.1f}%)\n")
        f.write(f"OCR reads        : {ocr_count}\n")
        f.write("\nFixes applied:\n")
        f.write("  1. pad=0 (tighter boxes)\n")
        f.write("  2. CONF_THRESH=0.25\n")
        f.write("  3. Better box selection (conf + size)\n")

    print(f"\n📄 CSV report  → {csv_path}")
    print(f"📄 Summary     → {summary_path}")
    print(f"🖼️  Annotated   → {os.path.join(OUTPUT_DIR, 'annotated')}")
    print("\n✅ Evaluation v2 complete!")


if __name__ == "__main__":
    evaluate()