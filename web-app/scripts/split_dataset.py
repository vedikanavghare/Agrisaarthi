import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

PROJECT = Path.home() / "agrisaarthi"

INPUT = PROJECT / "advisory" / "clean_dataset.csv"
OUTPUT = PROJECT / "advisory"

# Load clean inventory
df = pd.read_csv(INPUT)

# Select PlantVillage color images only
df = df[df["source"] == "plantvillage_color"].copy()

# Remove invalid or missing files
df = df[df["valid"] == True]
df = df[df["image_path"].apply(lambda x: Path(x).is_file())]

print("Total usable images:", len(df))
print("Total classes:", df["label"].nunique())

# Stratified training split: 70%
train, temp = train_test_split(
    df,
    test_size=0.30,
    stratify=df["label"],
    random_state=42
)

# Split remaining 30% equally: 15% validation, 15% test
val, test = train_test_split(
    temp,
    test_size=0.50,
    stratify=temp["label"],
    random_state=42
)

# Save CSV files
train.to_csv(OUTPUT / "train.csv", index=False)
val.to_csv(OUTPUT / "validation.csv", index=False)
test.to_csv(OUTPUT / "test.csv", index=False)

print("\nSPLIT COMPLETE")
print("Training images:", len(train))
print("Validation images:", len(val))
print("Testing images:", len(test))

print("\nClasses in each set:")
print("Train:", train["label"].nunique())
print("Validation:", val["label"].nunique())
print("Test:", test["label"].nunique())
