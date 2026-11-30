import tensorflow as tf
from pathlib import Path

MODEL_PATH = Path("models/agrisaarthi_model.tflite")

print("Loading TensorFlow Lite model...")

interpreter = tf.lite.Interpreter(
    model_path=str(MODEL_PATH)
)

interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("\nModel loaded successfully!")

print("\nInput details:")
for item in input_details:
    print(item["shape"], item["dtype"])

print("\nOutput details:")
for item in output_details:
    print(item["shape"], item["dtype"])

print("\nNumber of output classes:", output_details[0]["shape"][-1])

