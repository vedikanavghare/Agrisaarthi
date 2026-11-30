import json
from pathlib import Path

KNOWLEDGE_DIR = Path("advisory/knowledge_base")


def load_knowledge():
    knowledge = {}

    for file in KNOWLEDGE_DIR.glob("*.json"):
        with open(file, "r", encoding="utf-8") as f:
            record = json.load(f)

        key = (
            record["crop"].lower(),
            record["disease"].lower()
        )

        knowledge[key] = record

    return knowledge


def get_disease_info(crop, disease):
    knowledge = load_knowledge()

    key = (crop.lower(), disease.lower())

    return knowledge.get(key)


if __name__ == "__main__":
    records = load_knowledge()

    print(f"Knowledge records loaded: {len(records)}")

    for (crop, disease), record in records.items():
        print(f"{crop.title()} - {disease.title()}")
