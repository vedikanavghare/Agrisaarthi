import pandas as pd
import numpy as np
import tensorflow as tf

from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT = Path.home() / "agrisaarthi"
DATA = PROJECT / "advisory"
MODEL_DIR = PROJECT / "models"

MODEL_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 42

INITIAL_EPOCHS = 5
FINE_TUNE_EPOCHS = 10

tf.keras.utils.set_random_seed(SEED)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

train_df = pd.read_csv(DATA / "train.csv")
val_df = pd.read_csv(DATA / "validation.csv")
test_df = pd.read_csv(DATA / "test.csv")

classes = sorted(train_df["label"].unique())

class_to_index = {
    name: i for i, name in enumerate(classes)
}

assert set(val_df["label"]) == set(classes)
assert set(test_df["label"]) == set(classes)

NUM_CLASSES = len(classes)

print("Number of classes:", NUM_CLASSES)
print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))

# --------------------------------------------------
# 3. CLASS BALANCING
# --------------------------------------------------

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.array(classes),
    y=train_df["label"].values
)

class_weights = {
    i: float(weight)
    for i, weight in enumerate(weights)
}

print("\nClass balancing completed.")

# --------------------------------------------------
# 4. DATA AUGMENTATION
# --------------------------------------------------

augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.15),
], name="data_augmentation")

# --------------------------------------------------
# 5. IMAGE LOADING
# --------------------------------------------------

def create_dataset(df, training=False):

    paths = df["image_path"].astype(str).values

    labels = (
        df["label"]
        .map(class_to_index)
        .values
    )

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    def load_image(path, label):

        image = tf.io.read_file(path)

        image = tf.io.decode_image(
            image,
            channels=3,
            expand_animations=False
        )

        image.set_shape([None, None, 3])

        image = tf.image.resize(
            image,
            IMAGE_SIZE
        )

        image = preprocess_input(image)

        return image, label

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    if training:
        dataset = dataset.shuffle(
            min(len(df), 5000),
            seed=SEED
        )

    return dataset.batch(
        BATCH_SIZE
    ).prefetch(tf.data.AUTOTUNE)


train_ds = create_dataset(
    train_df,
    training=True
)

val_ds = create_dataset(val_df)
test_ds = create_dataset(test_df)

# --------------------------------------------------
# 6. BUILD MODEL
# --------------------------------------------------

base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

inputs = layers.Input(
    shape=(224, 224, 3)
)

x = augmentation(inputs)

x = base_model(
    x,
    training=False
)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.35)(x)

outputs = layers.Dense(
    NUM_CLASSES,
    activation="softmax"
)(x)

model = models.Model(
    inputs,
    outputs
)

# --------------------------------------------------
# 7. INITIAL TRAINING
# --------------------------------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(
            MODEL_DIR / "mobilenetv2_improved.keras"
        ),
        monitor="val_loss",
        save_best_only=True
    )
]

print("\nStarting initial training...")

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=INITIAL_EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# --------------------------------------------------
# 8. FINE-TUNING
# --------------------------------------------------

print("\nStarting fine-tuning...")

base_model.trainable = True

# Freeze earlier layers; fine-tune deeper layers.
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Keep Batch Normalization layers frozen.
for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

fine_tune_callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(
            MODEL_DIR / "mobilenetv2_improved.keras"
        ),
        monitor="val_loss",
        save_best_only=True
    )
]

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=FINE_TUNE_EPOCHS,
    class_weight=class_weights,
    callbacks=fine_tune_callbacks
)

# --------------------------------------------------
# 9. LOAD BEST MODEL AND EVALUATE
# --------------------------------------------------

print("\nEvaluating improved model...")

best_model = tf.keras.models.load_model(
    MODEL_DIR / "mobilenetv2_improved.keras"
)

test_loss, test_accuracy = best_model.evaluate(
    test_ds
)

print(
    "\nImproved test accuracy:",
    round(test_accuracy * 100, 2),
    "%"
)

# --------------------------------------------------
# 10. SAVE CLASS NAMES
# --------------------------------------------------

with open(
    MODEL_DIR / "improved_class_names.txt",
    "w"
) as file:
    file.write("\n".join(classes))

print("\nIMPROVED TRAINING COMPLETED!")
print("Model:", MODEL_DIR / "mobilenetv2_improved.keras")
print("Class names:", MODEL_DIR / "improved_class_names.txt")

