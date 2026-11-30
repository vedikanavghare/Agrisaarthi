import json
from pathlib import Path

records = [
    ("Apple", "apple_healthy"),
    ("Blueberry", "blueberry_healthy"),
    ("Cherry (including sour)", "cherry_healthy"),
    ("Corn (maize)", "maize_healthy"),
    ("Grape", "grape_healthy"),
    ("Peach", "peach_healthy"),
    ("Pepper, bell", "pepper_healthy"),
    ("Potato", "potato_healthy"),
    ("Raspberry", "raspberry_healthy"),
    ("Soybean", "soybean_healthy"),
    ("Strawberry", "strawberry_healthy"),
    ("Tomato", "tomato_healthy")
]

directory = Path("advisory/knowledge_base")
directory.mkdir(parents=True, exist_ok=True)

for crop, filename in records:
    data = {
        "crop": crop,
        "disease": "healthy",
        "status": "No disease detected by the image model",
        "message": (
            "The model classified this image as healthy. "
            "This does not guarantee that the entire plant is disease-free. "
            "Continue regular crop monitoring and good agricultural practices."
        ),
        "precautions": [
            "Inspect plants regularly for unusual symptoms.",
            "Use healthy seeds or planting material.",
            "Maintain suitable irrigation and balanced crop nutrition.",
            "Follow recommended field sanitation practices."
        ],
        "diagnostic_warning": (
            "A healthy prediction is not a guarantee of plant health. "
            "Seek expert advice if visible symptoms are present."
        )
    }

    path = directory / f"{filename}.json"
    if path.exists():
        print(f"Already exists, skipping: {path}")
        continue

    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )
    print(f"Created: {path}")

print("\nHealthy knowledge records processed:", len(records))
