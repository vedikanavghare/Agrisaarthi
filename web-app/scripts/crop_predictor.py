import numpy as np
import tensorflow as tf

from pathlib import Path
from PIL import Image

MODEL_PATH = Path("models/mobilenetv2_improved.keras")
CLASS_PATH = Path("models/class_names.txt")

CONFIDENCE_THRESHOLD = 0.70


def load_crop_model():
    """Load the trained model."""
    return tf.keras.models.load_model(MODEL_PATH)


def load_class_names():
    """Load the 38 disease and healthy class names."""
    with open(CLASS_PATH, "r", encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]


def predict_disease(image, model, class_names):

    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))
    confidence = float(predictions[predicted_index])

    predicted_class = class_names[predicted_index]

    parts = predicted_class.split("___", 1)

    if len(parts) != 2:
        return {
            "success": False,
            "message": "Could not identify crop and disease."
        }

    crop = parts[0].replace("_", " ").strip()
    disease = parts[1].replace("_", " ").strip()

    top_indices = np.argsort(predictions)[-5:][::-1]

    top_predictions = []

    for index in top_indices:
        top_predictions.append({
            "class": class_names[int(index)],
            "confidence": float(predictions[index])
        })

    return {
        "success": True,
        "crop": crop,
        "disease": disease,
        "confidence": confidence,
        "is_confident": confidence >= CONFIDENCE_THRESHOLD,
        "top_predictions": top_predictions
    }
