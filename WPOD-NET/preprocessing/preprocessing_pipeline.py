import cv2
import numpy as np
import os

# =============================================
# PATH SETUP
# =============================================
base = r"C:\Users\i_Ujala.Gupta\Documents\Licence Plate Detection\WPOD-NET"
image_folder    = os.path.join(base, "dataset", "images")
output_folder   = os.path.join(base, "preprocessing", "output")
os.makedirs(output_folder, exist_ok=True)

# =============================================
# STEP 1 — WPOD-NET ke liye (CLAHE)
# =============================================
def preprocess_for_wpod(image):
    """
    WPOD-NET detection ke liye preprocessing
    - CLAHE on LAB colorspace
    - Color image return karta hai
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return result

# =============================================
# STEP 2 — OCR ke liye (Adaptive Threshold)
# =============================================
def preprocess_for_ocr(plate_crop):
    """
    EasyOCR ke liye preprocessing
    - Grayscale + Adaptive Threshold
    - Binary image return karta hai
    """
    # Grayscale
    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)

    # Bilateral filter - noise remove karo, edges preserve karo
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)

    # Adaptive Threshold - text black, background white
    binary = cv2.adaptiveThreshold(
        filtered, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )

    return binary

# =============================================
# FULL PIPELINE FUNCTION
# =============================================
def full_pipeline(image):
    """
    Complete pipeline:
    Original → WPOD-NET ready → OCR ready
    """
    # Step 1: WPOD-NET ke liye
    wpod_ready = preprocess_for_wpod(image)

    # Step 2: OCR ke liye (plate crop pe apply hoga baad mein)
    # Abhi full image pe demo ke liye
    ocr_ready = preprocess_for_ocr(wpod_ready)

    return wpod_ready, ocr_ready

# =============================================
# TEST — Dataset se image lo aur process karo
# =============================================
if __name__ == "__main__":
    # Dataset se pehli image lo
    image_files = [f for f in os.listdir(image_folder)
                   if f.endswith((".jpg", ".png"))]

    if not image_files:
        print("❌ Koi image nahi mili!")
        exit()

    for img_file in image_files[:5]:  # Pehli 5 images test karo
        img_path = os.path.join(image_folder, img_file)
        original = cv2.imread(img_path)

        if original is None:
            print(f"❌ Image load nahi hui: {img_file}")
            continue

        # Pipeline chalao
        wpod_ready, ocr_ready = full_pipeline(original)

        # Save karo
        name = img_file.split(".")[0]
        cv2.imwrite(os.path.join(output_folder, f"{name}_original.jpg"),  original)
        cv2.imwrite(os.path.join(output_folder, f"{name}_wpod.jpg"),      wpod_ready)
        cv2.imwrite(os.path.join(output_folder, f"{name}_ocr.jpg"),       ocr_ready)

        print(f"✅ Processed: {img_file}")
        print(f"   → Original  : {name}_original.jpg")
        print(f"   → WPOD-NET  : {name}_wpod.jpg")
        print(f"   → OCR Ready : {name}_ocr.jpg")

    print(f"\n✅ All done! Output saved in:")
    print(f"   {output_folder}")