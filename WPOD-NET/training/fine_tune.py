"""
WPOD-NET Fine-Tuning Script
============================
Dataset  : Pascal VOC format (XML annotations)
Model    : WPOD-NET (loaded from JSON + H5)
Hardware : CPU (no GPU required)
"""

import os
import cv2
import json
import numpy as np
import xml.etree.ElementTree as ET
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from datetime import datetime

# ─────────────────────────────────────────────
# 0.  PATHS  —  edit if your structure differs
# ─────────────────────────────────────────────
BASE        = r"C:\Users\i_Ujala.Gupta\Documents\Licence Plate Detection"
WPOD_DIR    = os.path.join(BASE, "WPOD-NET")
JSON_PATH   = os.path.join(WPOD_DIR, "wpod_net_update1.json")
H5_PATH     = os.path.join(WPOD_DIR, "wpod_net_update1.h5")
TRAIN_IMG   = os.path.join(WPOD_DIR, "dataset_split", "train", "images")
TRAIN_ANN   = os.path.join(WPOD_DIR, "dataset_split", "train", "annotations")
TEST_IMG    = os.path.join(WPOD_DIR, "dataset_split", "test",  "images")
TEST_ANN    = os.path.join(WPOD_DIR, "dataset_split", "test",  "annotations")
OUTPUT_DIR  = os.path.join(WPOD_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# 1.  HYPER-PARAMETERS
# ─────────────────────────────────────────────
INPUT_SIZE   = 208      # WPOD-NET standard input size
GRID_SIZE    = 16       # Each cell = 16×16 pixels  →  208/16 = 13 cells
BATCH_SIZE   = 4        # Low value for CPU safety
EPOCHS       = 30
LR           = 1e-4     # Small LR for fine-tuning (not training from scratch)
PATIENCE     = 5        # Early-stopping patience


# ─────────────────────────────────────────────
# 2.  PREPROCESSING  (same as your pipeline)
# ─────────────────────────────────────────────
def preprocess_for_wpod(image):
    """CLAHE on LAB colorspace — best for WPOD-NET detection."""
    lab         = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b     = cv2.split(lab)
    clahe       = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l           = clahe.apply(l)
    lab         = cv2.merge((l, a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ─────────────────────────────────────────────
# 3.  ANNOTATION PARSER  (Pascal VOC XML)
# ─────────────────────────────────────────────
def parse_annotation(xml_path, img_w, img_h):
    """
    Returns list of normalised bounding boxes: [(cx, cy, w, h), ...]
    All values are in 0-1 range relative to image dimensions.
    """
    tree   = ET.parse(xml_path)
    root   = tree.getroot()
    boxes  = []

    for obj in root.findall("object"):
        bbox = obj.find("bndbox")
        xmin = int(float(bbox.find("xmin").text))
        ymin = int(float(bbox.find("ymin").text))
        xmax = int(float(bbox.find("xmax").text))
        ymax = int(float(bbox.find("ymax").text))

        # Clamp to image boundaries
        xmin = max(0, min(xmin, img_w - 1))
        xmax = max(0, min(xmax, img_w - 1))
        ymin = max(0, min(ymin, img_h - 1))
        ymax = max(0, min(ymax, img_h - 1))

        cx = ((xmin + xmax) / 2.0) / img_w
        cy = ((ymin + ymax) / 2.0) / img_h
        bw = (xmax - xmin) / float(img_w)
        bh = (ymax - ymin) / float(img_h)

        if bw > 0 and bh > 0:
            boxes.append((cx, cy, bw, bh))

    return boxes


# ─────────────────────────────────────────────
# 4.  TARGET GRID BUILDER
# ─────────────────────────────────────────────
def build_target(boxes, grid_h, grid_w):
    """
    Creates a (grid_h, grid_w, 8) target tensor.

    Channel layout (matches WPOD-NET output):
        0       : objectness (1 if plate present in cell)
        1-6     : affine transform coefficients (simplified as bbox here)
        7       : objectness duplicate (some WPOD variants use this)
    """
    target = np.zeros((grid_h, grid_w, 8), dtype=np.float32)

    for (cx, cy, bw, bh) in boxes:
        col = int(cx * grid_w)
        row = int(cy * grid_h)

        col = min(col, grid_w - 1)
        row = min(row, grid_h - 1)

        # Local offset within the cell
        tx  = cx * grid_w - col
        ty  = cy * grid_h - row

        target[row, col, 0] = 1.0          # objectness
        target[row, col, 1] = tx           # x offset
        target[row, col, 2] = ty           # y offset
        target[row, col, 3] = bw           # width
        target[row, col, 4] = bh           # height
        target[row, col, 5] = 1.0          # affine (identity scale x)
        target[row, col, 6] = 1.0          # affine (identity scale y)
        target[row, col, 7] = 1.0          # objectness copy

    return target


# ─────────────────────────────────────────────
# 5.  DATA LOADER
# ─────────────────────────────────────────────
def load_dataset(img_dir, ann_dir, input_size=INPUT_SIZE):
    """Loads all images + builds targets. Returns numpy arrays."""
    images, targets = [], []
    grid_cells      = input_size // GRID_SIZE      # 208 // 16 = 13

    img_files = [f for f in os.listdir(img_dir)
                 if f.lower().endswith((".jpg", ".jpeg", ".png"))]

    print(f"\n📂 Loading from : {img_dir}")
    print(f"   Found        : {len(img_files)} images")

    skipped = 0
    for fname in img_files:
        img_path = os.path.join(img_dir, fname)
        base_name = os.path.splitext(fname)[0]
        xml_path  = os.path.join(ann_dir, base_name + ".xml")

        if not os.path.exists(xml_path):
            skipped += 1
            continue

        img = cv2.imread(img_path)
        if img is None:
            skipped += 1
            continue

        h, w = img.shape[:2]

        # Preprocess
        img = preprocess_for_wpod(img)
        img = cv2.resize(img, (input_size, input_size))
        img = img.astype(np.float32) / 255.0

        # Parse annotations
        boxes  = parse_annotation(xml_path, w, h)
        target = build_target(boxes, grid_cells, grid_cells)

        images.append(img)
        targets.append(target)

    print(f"   Loaded  : {len(images)} | Skipped: {skipped}")
    return np.array(images), np.array(targets)


# ─────────────────────────────────────────────
# 6.  CUSTOM LOSS
# ─────────────────────────────────────────────
def wpod_loss(y_true, y_pred):
    """
    Combined loss:
      - BCE  for objectness  (channel 0 and 7)
      - MSE  for coordinates (channels 1-6)
    """
    obj_true  = y_true[..., 0:1]
    obj_pred  = y_pred[..., 0:1]
    coord_true = y_true[..., 1:7]
    coord_pred = y_pred[..., 1:7]

    # Objectness loss (all cells)
    obj_loss   = keras.losses.binary_crossentropy(obj_true, obj_pred)

    # Coordinate loss (only where object exists)
    coord_mask = tf.broadcast_to(obj_true, tf.shape(coord_true))
    coord_loss = tf.reduce_sum(
        coord_mask * tf.square(coord_true - coord_pred)
    ) / (tf.reduce_sum(coord_mask) + 1e-6)

    return tf.reduce_mean(obj_loss) + coord_loss


# ─────────────────────────────────────────────
# 7.  LOAD MODEL
# ─────────────────────────────────────────────
def load_wpod_model():
    print("\n🔄 Loading WPOD-NET model...")

    with open(JSON_PATH, "r") as f:
        model = keras.models.model_from_json(f.read())

    model.load_weights(H5_PATH)
    print("✅ Model loaded!")
    print(f"   Input  shape : {model.input_shape}")
    print(f"   Output shape : {model.output_shape}")
    return model


# ─────────────────────────────────────────────
# 8.  FREEZE EARLY LAYERS  (transfer learning)
# ─────────────────────────────────────────────
def prepare_for_finetuning(model, freeze_ratio=0.6):
    """
    Freeze first 60% of layers — they already learned general features.
    Only fine-tune the later layers on your custom data.
    """
    total  = len(model.layers)
    freeze = int(total * freeze_ratio)

    for i, layer in enumerate(model.layers):
        layer.trainable = (i >= freeze)

    trainable     = sum(1 for l in model.layers if l.trainable)
    non_trainable = total - trainable

    print(f"\n🔒 Layer freeze summary:")
    print(f"   Total layers      : {total}")
    print(f"   Frozen (locked)   : {non_trainable}")
    print(f"   Trainable         : {trainable}")

    return model


# ─────────────────────────────────────────────
# 9.  TRAINING
# ─────────────────────────────────────────────
def train(model, X_train, y_train, X_test, y_test):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LR),
        loss=wpod_loss
    )

    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    best_path   = os.path.join(OUTPUT_DIR, f"wpod_finetuned_{timestamp}.h5")

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=best_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        ),
        keras.callbacks.TensorBoard(
            log_dir=os.path.join(OUTPUT_DIR, "logs"),
            histogram_freq=0
        )
    ]

    print(f"\n🚀 Starting fine-tuning...")
    print(f"   Epochs     : {EPOCHS}")
    print(f"   Batch size : {BATCH_SIZE}")
    print(f"   LR         : {LR}")
    print(f"   Train size : {len(X_train)}")
    print(f"   Test size  : {len(X_test)}")
    print(f"   Best model → {best_path}\n")

    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    return history, best_path


# ─────────────────────────────────────────────
# 10. PLOT TRAINING CURVES
# ─────────────────────────────────────────────
def plot_history(history):
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"],     label="Train Loss")
    plt.plot(history.history["val_loss"], label="Val Loss")
    plt.title("Loss over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plot_path = os.path.join(OUTPUT_DIR, "training_curves.png")
    plt.savefig(plot_path)
    plt.show()
    print(f"\n📊 Training curves saved → {plot_path}")


# ─────────────────────────────────────────────
# 11. QUICK DETECTION TEST  (visual check)
# ─────────────────────────────────────────────
def test_detection(model, img_dir, num_samples=3):
    """Run detection on a few test images and save visualisations."""
    print(f"\n🔍 Running visual detection test on {num_samples} images...")

    img_files = [f for f in os.listdir(img_dir)
                 if f.lower().endswith((".jpg", ".jpeg", ".png"))][:num_samples]

    for fname in img_files:
        img_path = os.path.join(img_dir, fname)
        img_orig = cv2.imread(img_path)
        if img_orig is None:
            continue

        h, w = img_orig.shape[:2]

        # Preprocess
        img_proc = preprocess_for_wpod(img_orig.copy())
        img_resized = cv2.resize(img_proc, (INPUT_SIZE, INPUT_SIZE))
        inp = img_resized.astype(np.float32) / 255.0
        inp = np.expand_dims(inp, axis=0)    # (1, 208, 208, 3)

        # Predict
        pred = model.predict(inp, verbose=0)[0]  # (13, 13, 8)

        # Find best cell
        conf_map  = pred[..., 0]
        best_cell = np.unravel_index(np.argmax(conf_map), conf_map.shape)
        row, col  = best_cell
        conf      = conf_map[row, col]

        if conf > 0.3:
            grid_cells = INPUT_SIZE // GRID_SIZE
            tx = pred[row, col, 1]
            ty = pred[row, col, 2]
            bw = pred[row, col, 3]
            bh = pred[row, col, 4]

            # Convert back to pixel coordinates
            cx_norm = (col + tx) / grid_cells
            cy_norm = (row + ty) / grid_cells
            cx_px   = int(cx_norm * w)
            cy_px   = int(cy_norm * h)
            bw_px   = int(bw * w)
            bh_px   = int(bh * h)

            x1 = max(0, cx_px - bw_px // 2)
            y1 = max(0, cy_px - bh_px // 2)
            x2 = min(w, cx_px + bw_px // 2)
            y2 = min(h, cy_px + bh_px // 2)

            cv2.rectangle(img_orig, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img_orig, f"Plate {conf:.2f}",
                        (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2)
        else:
            cv2.putText(img_orig, "No plate detected",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 255), 2)

        save_path = os.path.join(OUTPUT_DIR, f"detection_{fname}")
        cv2.imwrite(save_path, img_orig)
        print(f"   ✅ Saved → {save_path}  (conf={conf:.3f})")


# ─────────────────────────────────────────────
# 12. MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("   WPOD-NET Fine-Tuning — Licence Plate Detection")
    print("=" * 55)

    # Step 1 — Load data
    X_train, y_train = load_dataset(TRAIN_IMG, TRAIN_ANN)
    X_test,  y_test  = load_dataset(TEST_IMG,  TEST_ANN)

    if len(X_train) == 0:
        print("\n❌ No training data found! Check paths.")
        exit(1)

    print(f"\n📦 Dataset ready:")
    print(f"   X_train : {X_train.shape}  y_train : {y_train.shape}")
    print(f"   X_test  : {X_test.shape}   y_test  : {y_test.shape}")

    # Step 2 — Load model
    model = load_wpod_model()

    # Step 3 — Freeze early layers
    model = prepare_for_finetuning(model, freeze_ratio=0.6)

    # Step 4 — Train
    history, best_model_path = train(model, X_train, y_train, X_test, y_test)

    # Step 5 — Plot curves
    plot_history(history)

    # Step 6 — Visual test
    test_detection(model, TEST_IMG, num_samples=3)

    print("\n" + "=" * 55)
    print("✅ Fine-tuning complete!")
    print(f"   Best model saved → {best_model_path}")
    print("=" * 55)