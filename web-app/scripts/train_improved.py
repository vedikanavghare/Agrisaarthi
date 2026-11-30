import pandas as pd
import numpy as np
import tensorflow as tf

from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

PROJECT = Path.home() / "agrisaarthi"
DATA = PROJECT / "advisory"
MODEL_DIR = PROJECT / "models"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 42

STAGE1_EPOCHS = 3
STAGE2_EPOCHS = 8

tf.keras.utils.set_random_seed(SEED)

# --------------------------------------------------
# 2. LOAD DATA AND ORIGINAL MODEL
# --------------------------------------------------

train_df = pd.read_csv(DATA / "train.csv")
val_df = pd.read_csv(DATA / "validation.csv")
test_df = pd.read_csv(DATA / "test.csv")

classes = sorted(train_df["label"].unique())

original_classes = (
    MODEL_DIR / "class_names.txt"
).read_text().splitlines()

assert classes == original_classes, "Class order mismatch!"
assert set(val_df["label"]) == set(classes)
assert set(test_df["label"]) == set(classes)

class_to_index = {
    name: i for i, name in enumerate(classes)
}

NUM_CLASSES = len(classes)

print("Classes:", NUM_CLASSES)
print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))

original_model = tf.keras.models.load_model(
    MODEL_DIR / "mobilenetv2_best.keras",
    compile=False
)

base_model = original_model.get_layer(
    "mobilenetv2_1.00_224"
)

print("\nOriginal trained model loaded successfully.")

# --------------------------------------------------
# 3. CLASS BALANCING
# --------------------------------------------------

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.array(classes),
    y=train_df["label"].values
)

# Limit extreme weights to avoid overcorrecting rare classes.
weights = np.minimum(weights, 3.0)

class_weights = {
    i: float(weight)
    for i, weight in enumerate(weights)
}

print("Class weights:", round(weights.min(), 2),
      "to", round(weights.max(), 2))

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
        .values.astype("int32")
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

        # Keep pixel values in the 0-255 range.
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


train_ds = create_dataset(train_df, training=True)
val_ds = create_dataset(val_df)
test_ds = create_dataset(test_df)

# --------------------------------------------------
# 6. BUILD MODEL FROM ORIGINAL WEIGHTS
# --------------------------------------------------

inputs = layers.Input(
    shape=(224, 224, 3)
)

x = augmentation(inputs)

# MobileNetV2 preprocessing: [0,255] -> [-1,1].
x = layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1
)(x)

outputs = original_model(x)

model = models.Model(
    inputs,
    outputs,
    name="improved_mobilenetv2"
)

# Stage 1: freeze feature extractor.
original_model.trainable = True
base_model.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(0.0001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# --------------------------------------------------
# 7. STAGE 1 TRAINING
# --------------------------------------------------

stage1_path = MODEL_DIR / "improved_stage1.keras"

stage1_callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(stage1_path),
        monitor="val_loss",
        save_best_only=True
    )
]

print("\nStarting Stage 1 training...")

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=STAGE1_EPOCHS,
    class_weight=class_weights,
    callbacks=stage1_callbacks
)

# --------------------------------------------------
# 8. STAGE 2 FINE-TUNING
# --------------------------------------------------

print("\nStarting Stage 2 fine-tuning...")

base_model.trainable = True

# Unfreeze only the final 30 layers.
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Batch normalization remains frozen.
for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(0.00001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

stage2_path = MODEL_DIR / "improved_stage2.keras"

stage2_callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(stage2_path),
        monitor="val_loss",
        save_best_only=True
    )
]

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=STAGE2_EPOCHS,
    class_weight=class_weights,
    callbacks=stage2_callbacks
)

# --------------------------------------------------
# 9. SELECT BEST VALIDATION MODEL
# --------------------------------------------------

print("\nComparing validation performance...")

stage1_model = tf.keras.models.load_model(stage1_path)
stage2_model = tf.keras.models.load_model(stage2_path)

stage1_loss = stage1_model.evaluate(
    val_ds, verbose=0
)[0]

stage2_loss = stage2_model.evaluate(
    val_ds, verbose=0
)[0]

print("Stage 1 validation loss:", stage1_loss)
print("Stage 2 validation loss:", stage2_loss)

if stage1_loss <= stage2_loss:
    best_model = stage1_model
    print("Stage 1 selected.")
else:
    best_model = stage2_model
    print("Stage 2 selected.")

improved_path = MODEL_DIR / "mobilenetv2_improved.keras"

best_model.save(improved_path)

# --------------------------------------------------
# 10. COMPARE BOTH MODELS ON SAME TEST DATA
# --------------------------------------------------

print("\nEvaluating original baseline...")

# Reload untouched baseline directly from disk.
fresh_baseline = tf.keras.models.load_model(
    MODEL_DIR / "mobilenetv2_best.keras",
    compile=False
)

baseline_input = layers.Input(
    shape=(224, 224, 3)
)

baseline_scaled = layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1
)(baseline_input)

baseline_output = fresh_baseline(baseline_scaled)

baseline_model = models.Model(
    baseline_input,
    baseline_output
)

baseline_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

baseline_loss, baseline_accuracy = baseline_model.evaluate(
    test_ds,
    verbose=1
)
# Restore original model's frozen feature extractor.
# This does not change its saved baseline file.
original_model.trainable = False

baseline_loss, baseline_accuracy = baseline_model.evaluate(
    verbose=1
)

print("\nEvaluating improved model...")

improved_loss, improved_accuracy = best_model.evaluate(
    test_ds,
    verbose=1
)

print("\n========== FINAL COMPARISON ==========")

print(
    "Original accuracy:",
    round(baseline_accuracy * 100, 2), "%"
)

print(
    "Improved accuracy:",
    round(improved_accuracy * 100, 2), "%"
)

print(
    "Accuracy difference:",
    round(
        (improved_accuracy - baseline_accuracy) * 100,
        2
    ),
    "percentage points"
)

# --------------------------------------------------
# 11. SAVE CLASS NAMES
# --------------------------------------------------

with open(
    MODEL_DIR / "improved_class_names.txt",
    "w"
) as file:
    file.write("\n".join(classes))

print("\nTRAINING COMPLETED!")
print("Improved model:", improved_path)
