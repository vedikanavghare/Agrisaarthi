import os
import hashlib
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BASE_DIR = os.path.join(
    PROJECT_DIR, "advisory", "real_world_test"
)

INPUT_FILE = os.path.join(BASE_DIR, "clean_real_world.csv")

OUTPUT_FILE = os.path.join(BASE_DIR, "duplicate_report.csv")


def calculate_hash(path):
    sha256 = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


print("Checking duplicate photographs...")

df = pd.read_csv(INPUT_FILE)

df["image_hash"] = df["image_path"].apply(calculate_hash)

df["is_duplicate"] = df.duplicated(
    subset=["image_hash"], keep="first"
)

df.to_csv(OUTPUT_FILE, index=False)

duplicates = df[df["is_duplicate"]]

print("\nDUPLICATE CHECK COMPLETED!")
print("Total images:", len(df))
print("Unique images:", df["image_hash"].nunique())
print("Duplicate images:", len(duplicates))

print("\nDuplicate report saved:", OUTPUT_FILE)
