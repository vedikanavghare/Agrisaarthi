from flask import Flask, request, jsonify
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from IndicTransToolkit import IndicProcessor
import torch
from pathlib import Path
import re

app = Flask(__name__)

# Local IndicTrans2 model directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "indictrans2_en_indic"
print("Loading IndicTrans2 model...")

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_PATH),
    trust_remote_code=True,
    local_files_only=True
)

model = AutoModelForSeq2SeqLM.from_pretrained(
    str(MODEL_PATH),
    trust_remote_code=True,
    local_files_only=True
)

model.eval()
ip = IndicProcessor(inference=True)

print("IndicTrans2 model loaded successfully!")


LANGUAGE_CODES = {
    "marathi": "mar_Deva",
    "hindi": "hin_Deva"
}


def translate_text(text, target_language):
    target_code = LANGUAGE_CODES.get(target_language.lower())

    if not target_code:
        raise ValueError("Supported languages: Marathi and Hindi")

    lines = text.split("\n")
    lines_to_translate = []
    line_map = []

    for index, line in enumerate(lines):
        stripped = line.strip()

        if not stripped:
            continue

        indent = line[:len(line) - len(line.lstrip())]
        content = line.lstrip()

        # Preserve bullet points
        bullet = ""
        if content.startswith("- "):
            bullet = "- "
            content = content[2:]

        # Preserve scientific names
        if content.lower().startswith("scientific name:"):
            label, value = content.split(":", 1)
            lines_to_translate.append(label + ":")
            line_map.append((index, indent, bullet, value, True))
        else:
            lines_to_translate.append(content)
            line_map.append((index, indent, bullet, "", False))

    if not lines_to_translate:
        return text

    batch = ip.preprocess_batch(
        lines_to_translate,
        src_lang="eng_Latn",
        tgt_lang=target_code
    )

    inputs = tokenizer(
        batch,
        truncation=True,
        padding=True,
        return_tensors="pt",
        max_length=256
    )

    with torch.no_grad():
        generated_tokens = model.generate(
            **inputs,
            num_beams=2,
            max_length=256
        )

    decoded = tokenizer.batch_decode(
        generated_tokens,
        skip_special_tokens=True
    )

    translated_lines = ip.postprocess_batch(
        decoded,
        lang=target_code
    )
    # Remove unwanted repeated punctuation generated during translation
    cleaned_lines = []

    for line in translated_lines:
        line = re.sub(r"[.\-_|]{3,}", "", line)
        line = re.sub(r"\s{2,}", " ", line)
        cleaned_lines.append(line.strip())

    translated_lines = cleaned_lines

    for translated, mapping in zip(translated_lines, line_map):
        index, indent, bullet, value, is_scientific = mapping

        if is_scientific:
            lines[index] = indent + translated + value
        else:
            lines[index] = indent + bullet + translated

    return "\n".join(lines)

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "running",
        "model": "IndicTrans2"
    })


@app.route("/translate", methods=["POST"])
def translate():
    data = request.get_json(silent=True) or {}

    text = data.get("text", "").strip()
    language = data.get("language", "").strip()

    if not text:
        return jsonify({"error": "Text is required"}), 400

    try:
        result = translate_text(text, language)

        return jsonify({
            "success": True,
            "original_text": text,
            "translated_text": result,
            "language": language
        })

    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    except Exception as error:
        return jsonify({
            "error": "Translation failed",
            "details": str(error)
        }), 500


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5001,
        debug=False
    )



