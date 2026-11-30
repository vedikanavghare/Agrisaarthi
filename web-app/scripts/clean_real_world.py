import os
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BASE_DIR = os.path.join(
    PROJECT_DIR, "advisory", "real_world_test"
)

IMAGE_DIR = os.path.join(BASE_DIR, "images")

INVENTORY_FILE = os.path.join(BASE_DIR, "image_inventory.csv")
GROUND_TRUTH_FILE = os.path.join(BASE_DIR, "ground_truth.csv")

OUTPUT_FILE = os.path.join(BASE_DIR, "clean_real_world.csv")

print("Loading image inventory and ground-truth labels...")

inventory = pd.read_csv(INVENTORY_FILE)
ground_truth = pd.read_csv(GROUND_TRUTH_FILE)

inventory = inventory[inventory["valid"] == True].copy()

# Check duplicate filenames
if ground_truth["filename"].duplicated().any():
    raise ValueError("Duplicate filenames found in ground_truth.csv")

# Check required columns
required = {"filename", "crop", "actual_condition"}

if not required.issubset(ground_truth.columns):
    raise ValueError("Ground-truth CSV is missing required columns")

# Check allowed labels
allowed_labels = {"healthy", "symptomatic_unknown"}

if not set(ground_truth["actual_condition"]).issubset(allowed_labels):
    raise ValueError("Unexpected actual_condition label found")

# Check that all image files exist
ground_truth["image_path"] = ground_truth["filename"].apply(
    lambda name: os.path.join(IMAGE_DIR, name)
)

ground_truth["file_exists"] = ground_truth["image_path"].apply(
    os.path.isfile
)

# Keep only valid, existing images
clean_df = ground_truth[ground_truth["file_exists"]].copy()

# Check inventory and ground-truth matching
inventory_names = set(inventory["filename"])

clean_df = clean_df[
    clean_df["filename"].isin(inventory_names)
].copy()

clean_df = clean_df.drop(columns=["file_exists"])

clean_df.to_csv(OUTPUT_FILE, index=False)

print("\nCLEANING COMPLETED!")
print("Inventory images:", len(inventory))
print("Ground-truth labels:", len(ground_truth))
print("Clean images:", len(clean_df))
print("Missing images:", len(ground_truth) - len(clean_df))

print("\nCondition distribution:")
print(clean_df["actual_condition"].value_counts())

print("\nSaved to:", OUTPUT_FILE)
