import pandas as pd
import numpy as np
import tensorflow as tf

from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix

PROJECT = Path.home() / "agrisaarthi"
DATA = PROJECT / "advisory"
MODEL_DIR = PROJECT / "models"
REPORT_DIR = DATA / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

# Load test data
test_df = pd.read_csv(DATA / "test.csv")

classes = (MODEL_DIR / "class_names.txt").read_text().splitlines()

class_to_index = {name: i for i, name in enumerate(classes)}

paths = test_df["image_path"].astype(str).values
y_true = test_df["label"].map(class_to_index).values

# Load images
def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(
        image, channels=3, expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE)
    return image, label

test_ds = tf.data.Dataset.from_tensor_slices((paths, y_true))

test_ds = test_ds.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

test_ds = test_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# Load improved model
print("Loading improved model...")

model = tf.keras.models.load_model(
    MODEL_DIR / "mobilenetv2_improved.keras"
)

# Generate predictions
print("Generating predictions...")

y_prob = model.predict(test_ds)
y_pred = np.argmax(y_prob, axis=1)

# Classification report
report = classification_report(
    y_true,
    y_pred,
    target_names=classes,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()
report_path = REPORT_DIR / "classification_report.csv"
report_df.to_csv(report_path)

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

cm_df = pd.DataFrame(cm, index=classes, columns=classes)
cm_path = REPORT_DIR / "confusion_matrix.csv"
cm_df.to_csv(cm_path)

# Show weakest classes
class_results = report_df.loc[classes]
weakest = class_results.sort_values("f1-score").head(10)

print("\n10 WEAKEST CLASSES")
print(weakest[["precision", "recall", "f1-score", "support"]])

print("\nREPORTS SAVED:")
print(report_path)
print(cm_path)
