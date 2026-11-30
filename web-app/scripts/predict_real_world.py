import os
import numpy as np
import pandas as pd
import tensorflow as tf

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BASE_DIR = os.path.join(
    PROJECT_DIR, "advisory", "real_world_test"
)

INPUT_FILE = os.path.join(BASE_DIR, "clean_real_world.csv")

MODEL_PATH = os.path.join(
    PROJECT_DIR, "models", "mobilenetv2_best.keras"
)

CLASS_NAMES_PATH = os.path.join(
    PROJECT_DIR, "models", "class_names.txt"
)

OUTPUT_FILE = os.path.join(BASE_DIR, "predictions.csv")

IMG_SIZE = (224, 224)

print("Loading trained MobileNetV2 model...")

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_NAMES_PATH, "r") as file:
    class_names = [line.strip() for line in file if line.strip()]

df = pd.read_csv(INPUT_FILE)

print("Total photographs:", len(df))
print("Model classes:", len(class_names))


def predict_image(image_path):

    image = tf.keras.utils.load_img(
        image_path,
        target_size=IMG_SIZE
    )

    image = tf.keras.utils.img_to_array(image)

    image = tf.keras.applications.mobilenet_v2.preprocess_input(
        image
    )

    image = np.expand_dims(image, axis=0)

    probabilities = model.predict(image, verbose=0)[0]

    top_indices = np.argsort(probabilities)[::-1][:3]

    results = []

    for index in top_indices:
        results.append({
            "class": class_names[index],
            "confidence": round(
                float(probabilities[index]) * 100, 2
            )
        })

    return results


records = []

print("\nStarting real-world predictions...\n")

for _, row in df.iterrows():

    results = predict_image(row["image_path"])

    top_prediction = results[0]

    record = {
        "filename": row["filename"],
        "actual_condition": row["actual_condition"],
        "predicted_class": top_prediction["class"],
        "confidence": top_prediction["confidence"],
        "top_2": results[1]["class"],
        "top_2_confidence": results[1]["confidence"],
        "top_3": results[2]["class"],
        "top_3_confidence": results[2]["confidence"]
    }

    records.append(record)

    print("\nImage:", row["filename"])
    print("Actual condition:", row["actual_condition"])

    for rank, result in enumerate(results, start=1):
        print(
            f"Top {rank}: {result['class']} "
            f"({result['confidence']}%)"
        )


results_df = pd.DataFrame(records)

results_df.to_csv(OUTPUT_FILE, index=False)

print("\nREAL-WORLD PREDICTION COMPLETED!")
print("Total predictions:", len(results_df))
print("Results saved to:", OUTPUT_FILE)
