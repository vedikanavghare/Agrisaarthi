import pandas as pd
import tensorflow as tf

from pathlib import Path
from tensorflow.keras import layers, models

PROJECT = Path.home() / "agrisaarthi"
DATA = PROJECT / "advisory"
MODEL_DIR = PROJECT / "models"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

test_df = pd.read_csv(DATA / "test.csv")

classes = (
    MODEL_DIR / "class_names.txt"
).read_text().splitlines()

class_to_index = {
    name: i for i, name in enumerate(classes)
}

paths = test_df["image_path"].astype(str).values
labels = test_df["label"].map(class_to_index).values

def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(
        image, channels=3, expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE)
    return image, label

test_ds = tf.data.Dataset.from_tensor_slices(
    (paths, labels)
)

test_ds = test_ds.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

test_ds = test_ds.batch(BATCH_SIZE).prefetch(
    tf.data.AUTOTUNE
)

print("\nLoading original model...")

original = tf.keras.models.load_model(
    MODEL_DIR / "mobilenetv2_best.keras",
    compile=False
)

original_input = layers.Input(shape=(224, 224, 3))

scaled = layers.Rescaling(
    1.0 / 127.5,
    offset=-1
)(original_input)

original_output = original(scaled)

baseline = models.Model(original_input, original_output)

baseline.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nEvaluating original model...")

baseline_loss, baseline_acc = baseline.evaluate(
    test_ds, verbose=1
)

print("\nLoading improved model...")

improved = tf.keras.models.load_model(
    MODEL_DIR / "mobilenetv2_improved.keras"
)

improved.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nEvaluating improved model...")

improved_loss, improved_acc = improved.evaluate(
    test_ds, verbose=1
)

print("\n========== FINAL RESULTS ==========")

print("Original accuracy:", round(baseline_acc * 100, 2), "%")
print("Improved accuracy:", round(improved_acc * 100, 2), "%")

print(
    "Difference:",
    round((improved_acc - baseline_acc) * 100, 2),
    "percentage points"
)

