import os

base = r"C:\Users\i_Ujala.Gupta\Documents\Licence Plate Detection\WPOD-NET"

folders = [
    f"{base}\\dataset\\images",
    f"{base}\\dataset\\annotations",
    f"{base}\\dataset_augmented\\images",
    f"{base}\\dataset_augmented\\annotations",
    f"{base}\\dataset_split\\train\\images",
    f"{base}\\dataset_split\\train\\annotations",
    f"{base}\\dataset_split\\test\\images",
    f"{base}\\dataset_split\\test\\annotations",
    f"{base}\\models",
    f"{base}\\output"
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)
    print(f"✅ Created: {folder}")