import tensorflow as tf
import numpy as np
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
print(BASE_DIR)

with open(BASE_DIR/ "model/class_names.json", "r") as f:
    classes = json.load(f)

cnn = tf.keras.models.load_model(
    BASE_DIR / "model" / "cnn_checkpoint.keras",
    compile=False
)

def predict(image):
    image = image.convert("RGB")
    image = np.array(image, dtype=np.float32)
    image = np.expand_dims(image, axis=0)
    batch_size = cnn.input_shape[0]

    if batch_size is not None and batch_size > 1:
        image = np.repeat(image, batch_size, axis=0)

    results = cnn.predict(image, verbose=0)
    predicted_index = np.argmax(results[0])
    confidence = np.max(results[0])

    return {
        "disease": classes[int(predicted_index)],
        "confidence": float(confidence)
    }
