import pandas as pd
from pathlib import Path

PROJECT = Path.home() / "agrisaarthi"

INPUT = PROJECT / "advisory" / "dataset_inventory.csv"
OUTPUT = PROJECT / "advisory" / "clean_dataset.csv"

# Load inventory
df = pd.read_csv(INPUT)

print("Original records:", len(df))

# Keep valid images
df = df[df["valid"] == True].copy()

# Remove duplicate image paths
df = df.drop_duplicates(subset=["image_path"], keep="first")

# Extract crop and disease names
def split_label(label):
    if "___" in label:
        crop, disease = label.split("___", 1)
        return crop, disease

    return "Unknown", label

df[["crop", "disease"]] = df["label"].apply(
    lambda x: pd.Series(split_label(x))
)

# Save clean dataset
df.to_csv(OUTPUT, index=False)

print("\nCLEAN DATASET RESULTS")
print("--------------------")
print("Unique images:", len(df))
print("Crop categories:", df["crop"].nunique())
print("Disease categories:", df["disease"].nunique())

print("\nImages by source:")
print(df.groupby("source").size())

print("\nSaved to:", OUTPUT)

