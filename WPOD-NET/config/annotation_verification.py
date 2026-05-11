import os
import xml.etree.ElementTree as ET
import cv2

image_folder = "../dataset/images"
anno_folder = "../dataset/annotations"

images = set([f.split(".")[0] 
              for f in os.listdir(image_folder)])
xmls = set([f.split(".")[0] 
            for f in os.listdir(anno_folder)])

matched = images & xmls
print(f"✅ Total matched pairs : {len(matched)}")
print(f"❌ Images without XML  : {len(images - xmls)}")
print(f"❌ XML without image   : {len(xmls - images)}")