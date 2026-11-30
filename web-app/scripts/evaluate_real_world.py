import os
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BASE_DIR = os.path.join(
    PROJECT_DIR, "advisory", "real_world_test"
)

PREDICTIONS_FILE = os.path.join(BASE_DIR, "predictions.csv")

OUTPUT_FILE = os.path.join(
    BASE_DIR, "evaluation_report.csv"
)

df = pd.read_csv(PREDICTIONS_FILE)

# Convert 38-class predictions into broad healthy/diseased categories.
def get_predicted_condition(class_name):
    if "healthy" in class_name.lower():
        return "healthy"
    return "diseased"

df["predicted_condition"] = df["predicted_class"].apply(
    get_predicted_condition
)

# Only evaluate images with known healthy/diseased ground truth.
df["actual_binary"] = df["actual_condition"].map({
    "healthy": "healthy",
    "symptomatic_unknown": "diseased"
})

df["correct"] = (
    df["actual_binary"] == df["predicted_condition"]
)

# Save detailed results.
df.to_csv(OUTPUT_FILE, index=False)

total = len(df)
correct = int(df["correct"].sum())
accuracy = (correct / total) * 100 if total else 0

print("\nREAL-WORLD EVALUATION REPORT")
print("=" * 45)

print("Total photographs:", total)
print("Correct healthy/diseased predictions:", correct)
print("Incorrect predictions:", total - correct)
print("Binary classification accuracy:", round(accuracy, 2), "%")

print("\nActual vs predicted:")
print(pd.crosstab(
    df["actual_binary"],
    df["predicted_condition"],
    rownames=["Actual"],
    colnames=["Predicted"]
))

print("\nIndividual results:")
print(df[[
    "filename",
    "actual_binary",
    "predicted_condition",
    "predicted_class",
    "confidence",
    "correct"
]].to_string(index=False))

print("\nReport saved to:", OUTPUT_FILE)
