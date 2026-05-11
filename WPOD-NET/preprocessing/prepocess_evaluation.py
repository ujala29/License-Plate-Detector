import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

base = r"C:\Users\i_Ujala.Gupta\Documents\Licence Plate Detection\WPOD-NET"
image_folder = os.path.join(base, "dataset", "images")

# Pehli image lo
image_files = [f for f in os.listdir(image_folder) 
               if f.endswith((".jpg", ".png"))]
img_path = os.path.join(image_folder, image_files[0])
original = cv2.imread(img_path)
gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

def sharpness_score(img):
    """Higher = sharper = better for OCR"""
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(img, cv2.CV_64F).var()

def contrast_score(img):
    """Higher = better contrast"""
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.std()

def noise_score(img):
    """Lower = less noise = better"""
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(img, (5,5), 0)
    diff = cv2.absdiff(img, blur)
    return diff.mean()

def text_clarity_score(img):
    """Higher = text more readable"""
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(img, 0, 255,
                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary.std()

# Saari techniques
techniques = {
    "Original":          lambda: gray,
    "CLAHE":             lambda: cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(gray),
    "Histogram EQ":      lambda: cv2.equalizeHist(gray),
    "Bilateral":         lambda: cv2.cvtColor(cv2.bilateralFilter(original,9,75,75), cv2.COLOR_BGR2GRAY),
    "Gaussian Blur":     lambda: cv2.GaussianBlur(gray,(5,5),0),
    "Median Blur":       lambda: cv2.medianBlur(gray,5),
    "Otsu Threshold":    lambda: cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1],
    "Adaptive Thresh":   lambda: cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,11,2),
    "Custom Sharpen":    lambda: cv2.filter2D(gray,-1,np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])),
    "Unsharp Mask":      lambda: cv2.cvtColor(cv2.addWeighted(original,1.5,cv2.GaussianBlur(original,(5,5),0),-0.5,0), cv2.COLOR_BGR2GRAY),
    "Canny Edge":        lambda: cv2.Canny(gray,100,200),
    "Retinex":           lambda: cv2.normalize(
                             cv2.convertScaleAbs(
                                 np.log(cv2.add(original.astype(np.float32), 1)) -
                                 np.log(cv2.add(cv2.GaussianBlur(original.astype(np.float32),(15,15),0), 1))
                             ), None, 0, 255, cv2.NORM_MINMAX),
}

# Score calculate karo
results = []
for name, func in techniques.items():
    try:
        if callable(func):
            img = func()
        else:
            img = func
            
        sharp  = sharpness_score(img)
        cont   = contrast_score(img)
        noise  = noise_score(img)
        text   = text_clarity_score(img)
        
        # Combined score (weightage) - Adjusted for license plate detection
        # Contrast 40% + Text Clarity 35% + Sharpness 20% - Noise 5%
        # Lower weight on sharpness to avoid favoring edge detection
        combined = (cont * 0.4) + (text * 0.35) + (sharp * 0.2) - (noise * 0.05)
        
        results.append({
            "Technique":  name,
            "Sharpness":  round(sharp, 2),
            "Contrast":   round(cont, 2),
            "Noise":      round(noise, 2),
            "Text":       round(text, 2),
            "Score":      round(combined, 2)
        })
    except Exception as e:
        print(f"Skip {name}: {e}")

# Sort by score
results.sort(key=lambda x: x["Score"], reverse=True)

# Print table
print("\n" + "="*70)
print(f"{'Rank':<5} {'Technique':<20} {'Sharp':>8} {'Contrast':>9} {'Noise':>7} {'Text':>7} {'Score':>8}")
print("="*70)
for i, r in enumerate(results, 1):
    print(f"{i:<5} {r['Technique']:<20} {r['Sharpness']:>8} {r['Contrast']:>9} {r['Noise']:>7} {r['Text']:>7} {r['Score']:>8}")
print("="*70)

# Bar chart banao
names  = [r["Technique"] for r in results]
scores = [r["Score"] for r in results]
colors = ["gold" if i == 0 else "silver" if i == 1 else 
          "peru" if i == 2 else "steelblue" 
          for i in range(len(results))]

plt.figure(figsize=(14, 6))
bars = plt.barh(names, scores, color=colors)
plt.xlabel("Combined Score", fontsize=12)
plt.title("Preprocessing Technique Comparison\n(Higher = Better for License Plate)", 
          fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()

# Top 3 label
for i, (bar, score) in enumerate(zip(bars, scores)):
    label = " [BEST]" if i==0 else " [2nd]" if i==1 else " [3rd]" if i==2 else ""
    plt.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
             f"{score:.1f}{label}", va='center', fontsize=9)

plt.tight_layout()
save_path = os.path.join(base, "preprocessing", "score_comparison.png")
plt.savefig(save_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"\n✅ Chart saved: score_comparison.png")
print(f"\n🏆 BEST Technique: {results[0]['Technique']} (Score: {results[0]['Score']})")
print(f"🥈 2nd Best      : {results[1]['Technique']} (Score: {results[1]['Score']})")
print(f"🥉 3rd Best      : {results[2]['Technique']} (Score: {results[2]['Score']})")