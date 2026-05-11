import tensorflow as tf
from tensorflow import keras
import json, os

base = r"C:\Users\i_Ujala.Gupta\Documents\Licence Plate Detection\WPOD-NET"

json_path = os.path.join(base, "wpod_net_update1.json")
h5_path   = os.path.join(base, "wpod_net_update1.h5")

# Load architecture from JSON
with open(json_path, "r") as f:
    model = keras.models.model_from_json(f.read())

# Load weights from H5
model.load_weights(h5_path)

print("✅ Model loaded successfully!")
print(f"Input shape : {model.input_shape}")
print(f"Output shape: {model.output_shape}")