import os
import pandas as pd
from PIL import Image
from tqdm import tqdm

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

IMAGE_DIR = os.path.join(
    PROJECT_DIR, "advisory", "real_world_test", "images"
)

OUTPUT_FILE = os.path.join(
    PROJECT_DIR, "advisory", "real_world_test",
    "image_inventory.csv"
)

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")

records = []

print("Scanning real-world test images...")

for root, dirs, files in os.walk(IMAGE_DIR):
    for filename in tqdm(files):
        if filename.lower().endswith(VALID_EXTENSIONS):
            image_path = os.path.join(root, filename)

            try:
                with Image.open(image_path) as img:
                    width, height = img.size
                    img.verify()

                records.append({
                    "image_path": image_path,
                    "filename": filename,
                    "width": width,
                    "height": height,
                    "valid": True
                })

            except Exception as error:
                records.append({
                    "image_path": image_path,
                    "filename": filename,
                    "width": None,
                    "height": None,
                    "valid": False
                })

df = pd.DataFrame(records)

df.to_csv(OUTPUT_FILE, index=False)

print("\nInventory completed!")
print("Total images:", len(df))

if len(df):
    print("Valid images:", df["valid"].sum())
    print("Invalid images:", (~df["valid"]).sum())

print("Saved to:", OUTPUT_FILE)
