import os
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TEST_CSV = os.path.join(PROJECT_DIR, "advisory", "test.csv")
MODEL_PATH = os.path.join(PROJECT_DIR, "models", "mobilenetv2_best.keras")
CLASS_NAMES_PATH = os.path.join(PROJECT_DIR, "models", "class_names.txt")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

print("Loading class names...")
with open(CLASS_NAMES_PATH, "r") as f:
    class_names = [line.strip() for line in f if line.strip()]

print("Number of classes:", len(class_names))

print("Loading test dataset...")
test_df = pd.read_csv(TEST_CSV)

test_df = test_df[
    test_df["image_path"].apply(os.path.exists)
].copy()

class_to_index = {
    name: index for index, name in enumerate(class_names)
}

test_df = test_df[
    test_df["label"].isin(class_to_index)
].copy()

print("Test images:", len(test_df))

def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(
        image, channels=3, expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
    return image, label

paths = test_df["image_path"].astype(str).values
labels = np.array(
    [class_to_index[label] for label in test_df["label"]],
    dtype=np.int32
)

dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
dataset = dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)
dataset = dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

print("Loading trained model...")
model = tf.keras.models.load_model(MODEL_PATH)

print("Evaluating model...")
predictions = model.predict(dataset, verbose=1)
predicted_labels = np.argmax(predictions, axis=1)

accuracy = accuracy_score(labels, predicted_labels)

print("\nTEST ACCURACY:", round(accuracy * 100, 2), "%")

report = classification_report(
    labels,
    predicted_labels,
    labels=list(range(len(class_names))),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_path = os.path.join(
    PROJECT_DIR, "advisory", "classification_report.csv"
)
report_df.to_csv(report_path)

matrix = confusion_matrix(
    labels,
    predicted_labels,
    labels=list(range(len(class_names)))
)

matrix_df = pd.DataFrame(
    matrix,
    index=class_names,
    columns=class_names
)

matrix_path = os.path.join(
    PROJECT_DIR, "advisory", "confusion_matrix.csv"
)
matrix_df.to_csv(matrix_path)

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    labels,
    predicted_labels,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
))

print("\nEvaluation completed!")
print("Classification report saved:", report_path)
print("Confusion matrix saved:", matrix_path)

