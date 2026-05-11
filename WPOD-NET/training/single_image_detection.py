"""
Licence Plate Detection + OCR — Single Image
=============================================
Pipeline:
  Image → CLAHE → WPOD-NET → Crop → Adaptive Threshold → EasyOCR → Result
"""

import os
import cv2
import json
import numpy as np
import easyocr
from tensorflow import keras

# ─────────────────────────────────────────────
# 0.  PATHS — edit these
# ─────────────────────────────────────────────
BASE         = r"C:\Users\i_Ujala.Gupta\Documents\Licence Plate Detection"
WPOD_DIR     = os.path.join(BASE, "WPOD-NET")
JSON_PATH    = os.path.join(WPOD_DIR, "wpod_net_update1.json")
H5_PATH      = os.path.join(WPOD_DIR, "output", "wpod_finetuned_20260503_180511.h5")
OUTPUT_DIR   = os.path.join(WPOD_DIR, "output", "detections")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── Change this to your test image path ───
INPUT_IMAGE  = r"C:\Users\i_Ujala.Gupta\Documents\Licence Plate Detection\WPOD-NET\dataset_split\test\images\Cars102.png"
# ───────────────────────────────────────────

INPUT_SIZE   = 208
GRID_SIZE    = 16
CONF_THRESH  = 0.3     # Minimum confidence to accept a detection


# ─────────────────────────────────────────────
# 1.  PREPROCESSING FUNCTIONS
# ─────────────────────────────────────────────
def preprocess_for_wpod(image):
    """CLAHE on LAB colorspace — for plate detection."""
    lab      = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b  = cv2.split(lab)
    clahe    = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l        = clahe.apply(l)
    lab      = cv2.merge((l, a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def preprocess_for_ocr(plate_crop):
    """Adaptive Threshold — for OCR text reading."""
    gray     = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)
    thresh   = cv2.adaptiveThreshold(
                   filtered, 255,
                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                   cv2.THRESH_BINARY, 11, 2)
    return thresh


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
# 3.  DETECT PLATE  (returns all detections)
# ─────────────────────────────────────────────
def detect_plates(model, image):
    """
    Returns list of detected plates:
    [{"bbox": (x1,y1,x2,y2), "conf": float, "crop": np.array}, ...]
    """
    h, w     = image.shape[:2]
    grid_n   = INPUT_SIZE // GRID_SIZE   # 13

    # Preprocess + resize
    proc     = preprocess_for_wpod(image.copy())
    resized  = cv2.resize(proc, (INPUT_SIZE, INPUT_SIZE))
    inp      = resized.astype(np.float32) / 255.0
    inp      = np.expand_dims(inp, axis=0)

    # Predict
    pred     = model.predict(inp, verbose=0)[0]   # (13, 13, 8)
    conf_map = pred[..., 0]                        # objectness scores

    detections = []

    # Collect all cells above threshold
    for row in range(grid_n):
        for col in range(grid_n):
            conf = conf_map[row, col]
            if conf < CONF_THRESH:
                continue

            tx = pred[row, col, 1]
            ty = pred[row, col, 2]
            bw = pred[row, col, 3]
            bh = pred[row, col, 4]

            # Convert to image pixel coordinates
            cx_norm = (col + tx) / grid_n
            cy_norm = (row + ty) / grid_n

            cx_px   = int(cx_norm * w)
            cy_px   = int(cy_norm * h)
            bw_px   = int(bw * w)
            bh_px   = int(bh * h)

            # Add padding around plate
            pad  = 10
            x1   = max(0, cx_px - bw_px // 2 - pad)
            y1   = max(0, cy_px - bh_px // 2 - pad)
            x2   = min(w, cx_px + bw_px // 2 + pad)
            y2   = min(h, cy_px + bh_px // 2 + pad)

            if x2 > x1 and y2 > y1:
                crop = image[y1:y2, x1:x2]
                detections.append({
                    "bbox": (x1, y1, x2, y2),
                    "conf": float(conf),
                    "crop": crop
                })

    # Sort by confidence (highest first)
    detections.sort(key=lambda d: d["conf"], reverse=True)

    # Non-maximum suppression — keep best non-overlapping box
    detections = nms(detections, iou_thresh=0.4)

    return detections


# ─────────────────────────────────────────────
# 4.  SIMPLE NMS  (remove duplicate boxes)
# ─────────────────────────────────────────────
def iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2]-box1[0]) * (box1[3]-box1[1])
    area2 = (box2[2]-box2[0]) * (box2[3]-box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0


def nms(detections, iou_thresh=0.4):
    kept = []
    for det in detections:
        keep = True
        for k in kept:
            if iou(det["bbox"], k["bbox"]) > iou_thresh:
                keep = False
                break
        if keep:
            kept.append(det)
    return kept


# ─────────────────────────────────────────────
# 5.  OCR ON PLATE CROP
# ─────────────────────────────────────────────
def read_plate_text(reader, crop):
    """Preprocesses crop and runs EasyOCR."""
    # Resize for better OCR accuracy
    crop_resized = cv2.resize(crop, None, fx=2, fy=2,
                              interpolation=cv2.INTER_CUBIC)

    # Adaptive threshold version
    thresh       = preprocess_for_ocr(crop_resized)

    # Try both versions, pick the one with higher confidence
    results_color  = reader.readtext(crop_resized)
    results_thresh = reader.readtext(thresh)

    def best_text(results):
        if not results:
            return "", 0.0
        results.sort(key=lambda r: r[2], reverse=True)
        texts = " ".join([r[1] for r in results])
        conf  = results[0][2]
        return texts.strip(), conf

    text_c, conf_c = best_text(results_color)
    text_t, conf_t = best_text(results_thresh)

    if conf_t >= conf_c:
        return text_t, conf_t, thresh
    else:
        return text_c, conf_c, crop_resized


# ─────────────────────────────────────────────
# 6.  DRAW RESULTS ON IMAGE
# ─────────────────────────────────────────────
def draw_results(image, detections, ocr_results):
    result_img = image.copy()

    for i, (det, (text, ocr_conf)) in enumerate(zip(detections, ocr_results)):
        x1, y1, x2, y2 = det["bbox"]
        det_conf        = det["conf"]

        # Draw bounding box
        cv2.rectangle(result_img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Label background
        label     = f"{text}  [{det_conf:.2f}]"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(result_img,
                      (x1, y1 - th - 10),
                      (x1 + tw + 6, y1),
                      (0, 255, 0), -1)

        # Label text
        cv2.putText(result_img, label,
                    (x1 + 3, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 0), 2)

    return result_img


# ─────────────────────────────────────────────
# 7.  MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 55)
    print("   Licence Plate Detection + OCR")
    print("=" * 55)

    # ── Validate input ──
    if not os.path.exists(INPUT_IMAGE):
        print(f"\n❌ Image not found: {INPUT_IMAGE}")
        print("   Please update INPUT_IMAGE path in the script.")
        return

    # ── Load image ──
    image = cv2.imread(INPUT_IMAGE)
    print(f"\n📷 Image loaded : {INPUT_IMAGE}")
    print(f"   Size         : {image.shape[1]}×{image.shape[0]}")

    # ── Load model ──
    model = load_model()

    # ── Load EasyOCR ──
    print("🔄 Loading EasyOCR (first time may download model)...")
    reader = easyocr.Reader(["en"], gpu=False)
    print("✅ EasyOCR ready!\n")

    # ── Detect plates ──
    print("🔍 Detecting licence plates...")
    detections = detect_plates(model, image)
    print(f"   Found {len(detections)} plate(s)\n")

    if not detections:
        print("⚠️  No plates detected above confidence threshold.")
        print(f"   Try lowering CONF_THRESH (currently {CONF_THRESH})")
        return

    # ── OCR each plate ──
    ocr_results = []
    print("📖 Reading plate text:")
    print("-" * 40)

    for i, det in enumerate(detections):
        text, ocr_conf, proc_crop = read_plate_text(reader, det["crop"])

        ocr_results.append((text, ocr_conf))

        print(f"  Plate {i+1}:")
        print(f"    Detection conf : {det['conf']:.3f}")
        print(f"    OCR text       : {text if text else '(no text read)'}")
        print(f"    OCR confidence : {ocr_conf:.3f}")
        print(f"    Bounding box   : {det['bbox']}")

        # Save individual crop
        crop_path = os.path.join(OUTPUT_DIR,
                    f"plate_{i+1}_{text.replace(' ','_')}.jpg")
        cv2.imwrite(crop_path, det["crop"])

        # Save preprocessed crop
        proc_path = os.path.join(OUTPUT_DIR,
                    f"plate_{i+1}_preprocessed.jpg")
        cv2.imwrite(proc_path, proc_crop)

        print(f"    Crop saved     : {crop_path}")
        print()

    # ── Draw + save final result ──
    result_img  = draw_results(image, detections, ocr_results)
    fname       = os.path.basename(INPUT_IMAGE)
    result_path = os.path.join(OUTPUT_DIR, f"result_{fname}")
    cv2.imwrite(result_path, result_img)

    print("-" * 40)
    print(f"\n✅ Result image saved → {result_path}")

    # ── Show result ──
    cv2.imshow("Licence Plate Detection", result_img)
    print("\n   Press any key to close the window...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("\n" + "=" * 55)
    print("✅ Done!")
    print("=" * 55)


if __name__ == "__main__":
    main()