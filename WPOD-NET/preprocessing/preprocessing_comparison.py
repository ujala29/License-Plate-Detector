import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# =============================================
# PATH SETUP
# =============================================
base = r"C:\Users\i_Ujala.Gupta\Documents\Licence Plate Detection\WPOD-NET"
image_folder = os.path.join(base, "dataset", "images")
output_folder = os.path.join(base, "preprocessing")
os.makedirs(output_folder, exist_ok=True)

# Dataset se pehli image lo automatically
image_files = [f for f in os.listdir(image_folder) if f.endswith((".jpg", ".png"))]
if not image_files:
    print("❌ Koi image nahi mili!")
    exit()

image_path = os.path.join(image_folder, image_files[0])
print(f"✅ Image selected: {image_files[0]}")

# Image load karo
original = cv2.imread(image_path)
original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

print(f"✅ Image loaded: {original.shape}")

# =============================================
# PREPROCESSING FUNCTIONS
# =============================================

# --- Group 1: Basic ---
def resize_image(img):
    return cv2.resize(img, (608, 608))

def grayscale(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def normalize(img):
    norm = img.astype(np.float32) / 255.0
    return (norm * 255).astype(np.uint8)

def bgr_to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# --- Group 2: Contrast & Brightness ---
def clahe(img):
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe_obj = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe_obj.apply(gray_img)

def histogram_eq(img):
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.equalizeHist(gray_img)

def gamma_correction(img, gamma=1.5):
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255
                      for i in np.arange(256)]).astype(np.uint8)
    return cv2.LUT(img, table)

def auto_brightness(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe_obj = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l = clahe_obj.apply(l)
    lab = cv2.merge((l, a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

# --- Group 3: Noise Removal ---
def gaussian_blur(img):
    return cv2.GaussianBlur(img, (5, 5), 0)

def median_blur(img):
    return cv2.medianBlur(img, 5)

def bilateral_filter(img):
    return cv2.bilateralFilter(img, 9, 75, 75)

def nlm_denoise(img):
    return cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)

# --- Group 4: Sharpening ---
def laplacian_sharpen(img):
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray_img, cv2.CV_64F)
    return np.uint8(np.absolute(laplacian))

def unsharp_mask(img):
    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    return cv2.addWeighted(img, 1.5, blurred, -0.5, 0)

def custom_sharpen(img):
    kernel = np.array([[0, -1,  0],
                       [-1,  5, -1],
                       [0, -1,  0]])
    return cv2.filter2D(img, -1, kernel)

# --- Group 5: Thresholding ---
def binary_threshold(img):
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray_img, 127, 255, cv2.THRESH_BINARY)
    return thresh

def otsu_threshold(img):
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray_img, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh

def adaptive_threshold(img):
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.adaptiveThreshold(gray_img, 255,
                                 cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 11, 2)

# --- Group 6: Edge Detection ---
def canny_edge(img):
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Canny(gray_img, 100, 200)

def sobel_filter(img):
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sobelx = cv2.Sobel(gray_img, cv2.CV_64F, 1, 0, ksize=5)
    sobely = cv2.Sobel(gray_img, cv2.CV_64F, 0, 1, ksize=5)
    return np.uint8(np.absolute(sobelx) + np.absolute(sobely))

def laplacian_edge(img):
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return np.uint8(np.absolute(cv2.Laplacian(gray_img, cv2.CV_64F)))

# --- Group 7: Morphological ---
def dilation(img):
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kernel = np.ones((3, 3), np.uint8)
    return cv2.dilate(gray_img, kernel, iterations=1)

def erosion(img):
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kernel = np.ones((3, 3), np.uint8)
    return cv2.erode(gray_img, kernel, iterations=1)

def opening(img):
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kernel = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(gray_img, cv2.MORPH_OPEN, kernel)

def closing(img):
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kernel = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(gray_img, cv2.MORPH_CLOSE, kernel)

# --- Group 8: Low Light ---
def clahe_lab(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe_obj = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l = clahe_obj.apply(l)
    lab = cv2.merge((l, a, b))
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

def retinex(img):
    img_float = img.astype(np.float32) + 1.0
    log_img = np.log(img_float)
    blur = cv2.GaussianBlur(img_float, (15, 15), 0)
    log_blur = np.log(blur + 1.0)
    retinex_img = log_img - log_blur
    retinex_img = cv2.normalize(retinex_img, None, 0, 255,
                                cv2.NORM_MINMAX)
    return np.uint8(retinex_img)

# --- Group 9: Deblur ---
def motion_deblur(img):
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kernel = np.zeros((15, 15))
    kernel[7, :] = np.ones(15)
    kernel /= 15
    return cv2.filter2D(gray_img, -1, kernel)

def dehazing(img):
    img_float = img.astype(np.float64) / 255.0
    dark = np.min(img_float, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    dark_channel = cv2.erode(dark, kernel)
    atm = np.max(img_float[dark_channel >= np.percentile(dark_channel, 99)])
    transmission = 1 - 0.95 * dark_channel / (atm + 1e-6)
    transmission = np.maximum(transmission, 0.1)
    result = np.zeros_like(img_float)
    for c in range(3):
        result[:, :, c] = (img_float[:, :, c] - atm) / transmission + atm
    result = np.clip(result, 0, 1)
    return np.uint8(result * 255)

# --- Group 10: Geometric ---
def deskew(img):
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    coords = np.column_stack(np.where(gray_img > 0))
    if len(coords) == 0:
        return gray_img
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    (h, w) = gray_img.shape
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(gray_img, M, (w, h),
                          flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)

# =============================================
# ALL PREPROCESSING TECHNIQUES LIST
# =============================================
techniques = [
    # (Group Name, Technique Name, Function)

    # Group 1 - Basic
    ("Basic",        "Original",           lambda img: cv2.cvtColor(img, cv2.COLOR_BGR2RGB)),
    ("Basic",        "Resize 608x608",     lambda img: cv2.cvtColor(resize_image(img), cv2.COLOR_BGR2RGB)),
    ("Basic",        "Grayscale",          grayscale),
    ("Basic",        "Normalize",          normalize),

    # Group 2 - Contrast
    ("Contrast",     "CLAHE",              clahe),
    ("Contrast",     "Histogram EQ",       histogram_eq),
    ("Contrast",     "Gamma (1.5)",        lambda img: cv2.cvtColor(gamma_correction(img), cv2.COLOR_BGR2RGB)),
    ("Contrast",     "Auto Brightness",    lambda img: cv2.cvtColor(auto_brightness(img), cv2.COLOR_BGR2RGB)),

    # Group 3 - Noise Removal
    ("Noise",        "Gaussian Blur",      lambda img: cv2.cvtColor(gaussian_blur(img), cv2.COLOR_BGR2RGB)),
    ("Noise",        "Median Blur",        lambda img: cv2.cvtColor(median_blur(img), cv2.COLOR_BGR2RGB)),
    ("Noise",        "Bilateral Filter",   lambda img: cv2.cvtColor(bilateral_filter(img), cv2.COLOR_BGR2RGB)),
    ("Noise",        "NLM Denoise",        lambda img: cv2.cvtColor(nlm_denoise(img), cv2.COLOR_BGR2RGB)),

    # Group 4 - Sharpening
    ("Sharpen",      "Laplacian Sharpen",  laplacian_sharpen),
    ("Sharpen",      "Unsharp Mask",       lambda img: cv2.cvtColor(unsharp_mask(img), cv2.COLOR_BGR2RGB)),
    ("Sharpen",      "Custom Sharpen",     lambda img: cv2.cvtColor(custom_sharpen(img), cv2.COLOR_BGR2RGB)),

    # Group 5 - Thresholding
    ("Threshold",    "Binary Thresh",      binary_threshold),
    ("Threshold",    "Otsu Thresh",        otsu_threshold),
    ("Threshold",    "Adaptive Thresh",    adaptive_threshold),

    # Group 6 - Edge Detection
    ("Edge",         "Canny Edge",         canny_edge),
    ("Edge",         "Sobel Filter",       sobel_filter),
    ("Edge",         "Laplacian Edge",     laplacian_edge),

    # Group 7 - Morphological
    ("Morph",        "Dilation",           dilation),
    ("Morph",        "Erosion",            erosion),
    ("Morph",        "Opening",            opening),
    ("Morph",        "Closing",            closing),

    # Group 8 - Low Light
    ("LowLight",     "CLAHE LAB",          clahe_lab),
    ("LowLight",     "Retinex",            retinex),

    # Group 9 - Weather/Blur
    ("Weather",      "Motion Deblur",      motion_deblur),
    ("Weather",      "Dehazing",           lambda img: cv2.cvtColor(dehazing(img), cv2.COLOR_BGR2RGB)),

    # Group 10 - Geometric
    ("Geometric",    "Deskew",             deskew),
]

# =============================================
# COMPARISON PLOT - GROUP WISE
# =============================================
groups = {}
for group, name, func in techniques:
    if group not in groups:
        groups[group] = []
    groups[group].append((name, func))

print("\n🔄 Applying all preprocessing techniques...")

for group_name, items in groups.items():
    cols = 4
    rows = (len(items) + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols,
                             figsize=(20, rows * 5))
    fig.suptitle(f"Group: {group_name} Preprocessing",
                 fontsize=18, fontweight='bold', y=1.02)

    axes = axes.flatten() if rows > 1 else [axes] if cols == 1 else axes.flatten()

    for idx, (name, func) in enumerate(items):
        try:
            result = func(original.copy())
            if len(result.shape) == 2:
                axes[idx].imshow(result, cmap='gray')
            else:
                axes[idx].imshow(result)
            axes[idx].set_title(name, fontsize=11,
                                fontweight='bold')
            axes[idx].axis('off')
            print(f"  ✅ {group_name} - {name}")
        except Exception as e:
            axes[idx].set_title(f"{name}\n(Error)", fontsize=10)
            axes[idx].axis('off')
            print(f"  ❌ {name}: {e}")

    # Extra axes hide karo
    for idx in range(len(items), len(axes)):
        axes[idx].axis('off')

    plt.tight_layout()

    # Save karo
    save_path = os.path.join(output_folder,
                             f"preprocessing_{group_name}.png")
    plt.savefig(save_path, dpi=150,
                bbox_inches='tight')
    plt.close()
    print(f"  💾 Saved: preprocessing_{group_name}.png")

print("\n" + "="*50)
print("✅ ALL PREPROCESSING COMPLETE!")
print(f"📁 Results saved in: {output_folder}")
print("="*50)
print("\nFiles saved:")
for group_name in groups.keys():
    print(f"  → preprocessing_{group_name}.png")