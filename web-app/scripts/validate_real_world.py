import os
import cv2
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_FILE = os.path.join(
    PROJECT_DIR, "advisory", "real_world_test", "image_inventory.csv"
)

OUTPUT_FILE = os.path.join(
    PROJECT_DIR, "advisory", "real_world_test", "image_quality_report.csv"
)

df = pd.read_csv(INPUT_FILE)
results = []

print("Checking image quality...")

for _, row in df.iterrows():
    path = row["image_path"]

    image = cv2.imread(path)

    if image is None:
        results.append({
            "filename": row["filename"],
            "width": 0,
            "height": 0,
            "blur_score": 0,
            "quality_status": "Unreadable"
        })
        continue

    height, width = image.shape[:2]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur_score = cv2.Laplacian(
        gray, cv2.CV_64F
    ).var()

    if width < 224 or height < 224:
        status = "Low Resolution"
    elif blur_score < 50:
        status = "Possibly Blurry"
    else:
        status = "Readable - Review Needed"

    results.append({
        "filename": row["filename"],
        "width": width,
        "height": height,
        "blur_score": round(blur_score, 2),
        "quality_status": status
    })

report = pd.DataFrame(results)
report.to_csv(OUTPUT_FILE, index=False)

print("\nIMAGE QUALITY REPORT")
print(report.to_string(index=False))

print("\nQuality report saved:", OUTPUT_FILE)
