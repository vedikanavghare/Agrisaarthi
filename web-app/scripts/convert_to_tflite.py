import tensorflow as tf
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "mobilenetv2_improved.keras"
OUTPUT_PATH = PROJECT_ROOT / "models" / "agrisaarthi_model.tflite"

print("Loading Agrisaarthi model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Converting model to TensorFlow Lite...")

converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Keep the original floating-point precision initially
converter.optimizations = []

tflite_model = converter.convert()

print("Saving TensorFlow Lite model...")

OUTPUT_PATH.write_bytes(tflite_model)

print("Conversion successful!")
print("Output:", OUTPUT_PATH)
print("Size:", round(OUTPUT_PATH.stat().st_size / (1024 * 1024), 2), "MB")
