import os
import random
import shutil

def split_dataset(ratio=0.8):
    img_dir = "../dataset/images"
    ann_dir = "../dataset/annotations"
    images = [f for f in os.listdir(img_dir)
              if f.endswith((".jpg", ".png"))]
    print(f"Found {len(images)} images")
    random.shuffle(images)

    split = int(len(images) * ratio)
    train = images[:split]
    test  = images[split:]

    for img in train:
        name = img.split(".")[0]
        shutil.copy(f"{img_dir}/{img}",
            "../dataset_split/train/images/")
        shutil.copy(f"{ann_dir}/{name}.xml",
            "../dataset_split/train/annotations/")

    for img in test:
        name = img.split(".")[0]
        shutil.copy(f"{img_dir}/{img}",
            "../dataset_split/test/images/")
        shutil.copy(f"{ann_dir}/{name}.xml",
            "../dataset_split/test/annotations/")

    print(f"✅ Train: {len(train)} images")
    print(f"✅ Test : {len(test)} images")

split_dataset()