import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

KERAS_PATH = ROOT / "models/mobilenetv2_improved.keras"
TFLITE_PATH = ROOT / "models/agrisaarthi_model.tflite"
CLASS_PATH = ROOT / "models/class_names.txt"

IMAGE_PATH = next(
    (ROOT / "datasets/plantvillage/raw/color/Tomato___Early_blight").glob("*.JPG")
)

# Load class names
with open(CLASS_PATH, "r") as file:
    class_names = [line.strip() for line in file if line.strip()]

# Load and preprocess image
image = Image.open(IMAGE_PATH).convert("RGB").resize((224, 224))
image_array = np.array(image, dtype=np.float32)
input_data = np.expand_dims(image_array, axis=0)

# Original Keras prediction
keras_model = tf.keras.models.load_model(
    KERAS_PATH, compile=False
)
keras_prediction = keras_model.predict(input_data, verbose=0)[0]

# TensorFlow Lite prediction
interpreter = tf.lite.Interpreter(model_path=str(TFLITE_PATH))
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

interpreter.set_tensor(input_details[0]["index"], input_data)
interpreter.invoke()

tflite_prediction = interpreter.get_tensor(
    output_details[0]["index"]
)[0]

# Compare predictions
keras_index = int(np.argmax(keras_prediction))
tflite_index = int(np.argmax(tflite_prediction))

print("\nIMAGE:", IMAGE_PATH.name)
print("\nKERAS MODEL")
print("Prediction:", class_names[keras_index])
print("Score:", float(keras_prediction[keras_index]))

print("\nTFLITE MODEL")
print("Prediction:", class_names[tflite_index])
print("Score:", float(tflite_prediction[tflite_index]))

print("\nPREDICTION MATCH:",
      keras_index == tflite_index)

print("MAXIMUM SCORE DIFFERENCE:",
      float(np.max(np.abs(keras_prediction - tflite_prediction))))
