import os
import csv
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

# Project paths
PROJECT = Path.home() / "agrisaarthi"
DATASETS = PROJECT / "datasets"
OUTPUT = PROJECT / "advisory" / "dataset_inventory.csv"

# Image extensions
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Dataset locations
SOURCES = {
    "plantvillage_color": DATASETS / "plantvillage" / "raw" / "color",
    "mendeley_45": (
        DATASETS / "windows_datasets" /
        "15 Crop and 45 Disease and Healthy dataset" /
        "15 Crop 45 Disease and Healthy Leaf dataset"
    ),
    "windows_datasets": DATASETS / "windows_datasets",
}

def get_label(image_path, source):
    """Extract class label from the parent folder."""
    if source == "windows_datasets":
        return image_path.parent.name

    return image_path.parent.name


def is_valid_image(image_path):
    """Check whether an image can be opened."""
    try:
        with Image.open(image_path) as image:
            image.verify()
        return True
    except (OSError, UnidentifiedImageError, ValueError):
        return False


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    total_images = 0
    valid_images = 0
    invalid_images = 0

    with OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "image_path",
            "source",
            "label",
            "valid"
        ])

        for source, root in SOURCES.items():

            if not root.exists():
                print(f"\nSkipping missing source: {root}")
                continue

            print(f"\nScanning: {source}")

            for image_path in tqdm(root.rglob("*")):

                if not image_path.is_file():
                    continue

                if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue

                # Avoid scanning ZIP files or other unrelated content
                if "windows_datasets" in str(image_path):
                    if source == "windows_datasets":
                        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                            continue

                total_images += 1

                valid = is_valid_image(image_path)

                if valid:
                    valid_images += 1
                else:
                    invalid_images += 1

                writer.writerow([
                    str(image_path),
                    source,
                    get_label(image_path, source),
                    valid
                ])

    print("\n========== DATASET SCAN COMPLETE ==========")
    print(f"Total images scanned: {total_images}")
    print(f"Valid images: {valid_images}")
    print(f"Invalid images: {invalid_images}")
    print(f"Inventory saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
