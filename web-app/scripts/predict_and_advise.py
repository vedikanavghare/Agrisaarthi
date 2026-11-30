import sys
import numpy as np
import tensorflow as tf
from pathlib import Path
from tensorflow.keras.utils import load_img, img_to_array

from agrisaarthi_advisor import generate_advice

MODEL_PATH = "models/mobilenetv2_improved.keras"
CLASS_PATH = "models/class_names.txt"

CONFIDENCE_THRESHOLD = 0.70


def predict_disease(image_path):

    model = tf.keras.models.load_model(MODEL_PATH)

    with open(CLASS_PATH, "r") as f:
        class_names = [line.strip() for line in f if line.strip()]

    image = load_img(image_path, target_size=(224, 224))
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0)

    predictions = model.predict(image, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))
    confidence = float(predictions[predicted_index])

    return class_names[predicted_index], confidence


if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Usage: python scripts/predict_and_advise.py <image_path>")
        sys.exit(1)

    image_path = Path(sys.argv[1])

    if not image_path.is_file():
        print("Image file not found.")
        sys.exit(1)

    print("\nAnalyzing crop image...\n")

    disease, confidence = predict_disease(str(image_path))

    print("Predicted class:", disease)
    print(f"Confidence: {confidence * 100:.2f}%")

    if confidence < CONFIDENCE_THRESHOLD:
        print("\nPrediction uncertain. Please consult an agricultural expert.")
        sys.exit(0)

    # PlantVillage labels contain crop and disease together.
    parts = disease.split("___", 1)

    if len(parts) != 2:
        print("\nCould not identify crop and disease separately.")
        sys.exit(0)

    crop = parts[0].replace("_", " ")
    disease_name = parts[1].replace("_", " ")

    print("\nGenerating agricultural advisory...\n")

    print(generate_advice(crop, disease_name))
