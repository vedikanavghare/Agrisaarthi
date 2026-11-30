import pandas as pd
import tensorflow as tf
from pathlib import Path
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Project paths
PROJECT = Path.home() / "agrisaarthi"
DATA = PROJECT / "advisory"
MODEL_DIR = PROJECT / "models"

MODEL_DIR.mkdir(exist_ok=True)

# Configuration
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 5
SEED = 42

# Load CSV files
train_df = pd.read_csv(DATA / "train.csv")
val_df = pd.read_csv(DATA / "validation.csv")
test_df = pd.read_csv(DATA / "test.csv")

# Consistent class mapping
classes = sorted(train_df["label"].unique())
class_to_index = {name: i for i, name in enumerate(classes)}

assert set(val_df["label"]) == set(classes)
assert set(test_df["label"]) == set(classes)

NUM_CLASSES = len(classes)

print("Number of classes:", NUM_CLASSES)
print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))


def create_dataset(df, shuffle=False):

    paths = df["image_path"].astype(str).values
    labels = df["label"].map(class_to_index).values

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    def load_image(path, label):
        image = tf.io.read_file(path)

        image = tf.io.decode_image(
            image,
            channels=3,
            expand_animations=False
        )

        image.set_shape([None, None, 3])

        image = tf.image.resize(image, IMAGE_SIZE)
        image = preprocess_input(image)

        return image, label

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=min(len(df), 5000),
            seed=SEED
        )

    return dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


print("\nPreparing image datasets...")

train_ds = create_dataset(train_df, shuffle=True)
val_ds = create_dataset(val_df)
test_ds = create_dataset(test_df)

# Load MobileNetV2 pretrained on ImageNet
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

# Build classification model
inputs = layers.Input(shape=(224, 224, 3))

x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    NUM_CLASSES,
    activation="softmax"
)(x)

model = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Train
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_DIR / "mobilenetv2_best.keras"),
        monitor="val_accuracy",
        save_best_only=True
    )
]

print("\nStarting training...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# Evaluate on independent test set
print("\nEvaluating test dataset...")

test_loss, test_accuracy = model.evaluate(test_ds)

print("Test accuracy:", round(test_accuracy * 100, 2), "%")

# Save final model and class labels
model.save(MODEL_DIR / "mobilenetv2_final.keras")

with open(MODEL_DIR / "class_names.txt", "w") as file:
    file.write("\n".join(classes))

print("\nTraining complete!")
print("Model saved in:", MODEL_DIR)
