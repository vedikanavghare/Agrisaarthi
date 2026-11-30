import requests
def normalize_language(language):
    language_map = {
        "मराठी": "Marathi",
        "हिंदी": "Hindi",
        "English": "English",
        "Marathi": "Marathi",
        "Hindi": "Hindi"
    }
    return language_map.get(language, language)

from scripts.load_knowledge import get_disease_info
OLLAMA_URL = "http://localhost:11434/api/chat"
TRANSLATION_URL = "http://127.0.0.1:5001/translate"

MODEL = "llama3.2:3b"


def translate_advice(text, language):
    """Translate English advisory using local IndicTrans2."""

    if language.strip().lower() == "english":
        return text

    if language.strip().lower() not in ("marathi", "hindi"):
        raise ValueError("Language must be English, Marathi or Hindi.")

    response = requests.post(
        TRANSLATION_URL,
        json={
            "text": text,
            "language": language
        },
        timeout=300
    )

    response.raise_for_status()

    result = response.json()

    if not result.get("success"):
        raise RuntimeError("IndicTrans2 translation was unsuccessful.")

    translated_text = result["translated_text"]

    import re

    # Remove unwanted repeated vertical separators
    translated_text = re.sub(r"\|+", "\n\n", translated_text)
    # Remove unwanted dashes immediately after headings
    translated_text = re.sub(
        r"([ः:])\s*[-–—]+\s*",
        r"\1 ",
        translated_text
    )

    return translated_text
    response.raise_for_status()

    result = response.json()

    if not result.get("success"):
        raise RuntimeError("IndicTrans2 translation was unsuccessful.")

    return result["translated_text"]




def generate_advice(crop, disease, language="English"):

    language = normalize_language(language)
    info = get_disease_info(crop, disease)

    if not info:
        message = (
            f"No verified knowledge-base record found for "
            f"{crop} - {disease}. Please consult an agricultural expert."
        )
        return translate_advice(message, language)

    is_healthy = disease.strip().lower() == "healthy"
    sections = []

    sections.append(f"Crop: {info.get('crop', crop)}")

    if is_healthy:
        sections.append("Healthy Crop Status")
        sections.append(info.get("message", "No additional message available."))

        sections.append("Recommended Crop Care:")
        sections.extend(
            f"- {item}" for item in info.get("precautions", [])
        )

        warning = info.get("diagnostic_warning", "")
        if warning:
            sections.append(f"Important Note: {warning}")

    else:
        sections.append(f"Possible disease: {info.get('disease', disease)}")
        sections.append(
            f"Scientific name: {info.get('scientific_name', 'Not specified')}"
        )

        for heading, key in [
            ("Symptoms", "symptoms"),
            ("Conditions favouring the disease", "favourable_conditions"),
            ("Prevention", "prevention"),
            ("Management", "management")
        ]:
            sections.append(heading + ":")
            sections.extend(f"- {item}" for item in info.get(key, []))

        chemical = info.get("chemical_control", {})
        sections.append("Chemical control and safety:")
        if isinstance(chemical, dict):
            sections.append(chemical.get("instruction", "Not specified"))
        else:
            sections.append(str(chemical))

        warning = info.get("diagnostic_warning", "")
        if warning:
            sections.append(f"Important warning: {warning}")

        sections.append(
            "Image-based identification is not a confirmed field diagnosis. "
            "Consult an agricultural expert if you are unsure."
        )

    english_advice = "\n\n".join(sections)
    return translate_advice(english_advice, language)


if __name__ == "__main__":

    print("\nWelcome to Agrisaarthi AI Advisory\n")

    crop = input("Enter crop name: ").strip()
    disease = input("Enter disease name (or healthy): ").strip()
    language = input("Language (English/Marathi/Hindi): ").strip()

    if not language:
        language = "English"

    print("\nGenerating agricultural advisory...\n")

    try:
        advice = generate_advice(crop, disease, language)
        print(advice)

    except requests.RequestException as error:
        print("Connection error:", error)

    except Exception as error:
        print("Advisory error:", error)
