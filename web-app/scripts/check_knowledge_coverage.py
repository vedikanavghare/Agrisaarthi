import json
from pathlib import Path

CLASS_FILE = Path("models/class_names.txt")
KB_DIR = Path("advisory/knowledge_base")

def normalize(value):
    return "".join(c.lower() for c in value if c.isalnum())

records = {}

for file in KB_DIR.glob("*.json"):
    data = json.loads(file.read_text(encoding="utf-8"))
    key = (
        normalize(data.get("crop", "")),
        normalize(data.get("disease", ""))
    )
    records[key] = file.name

classes = [
    line.strip()
    for line in CLASS_FILE.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

matched = []
missing = []

for class_name in classes:
    if "___" not in class_name:
        missing.append(class_name)
        continue

    crop, disease = class_name.split("___", 1)

    key = (normalize(crop), normalize(disease))

    if key in records:
        matched.append((class_name, records[key]))
    else:
        missing.append(class_name)

print("\n========== KNOWLEDGE BASE COVERAGE ==========")
print("Total model classes:", len(classes))
print("Matched classes:", len(matched))
print("Missing classes:", len(missing))

for class_name, filename in matched:
    print("MATCH:", class_name, "->", filename)

for class_name in missing:
    print("MISSING:", class_name)

print("=============================================")
