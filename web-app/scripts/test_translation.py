import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from IndicTransToolkit import IndicProcessor

MODEL_PATH = "/home/sarthak/agrisaarthi/models/indictrans2_en_indic"

torch.set_num_threads(4)

print("Loading IndicTrans2...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH, trust_remote_code=True, local_files_only=True
)

model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_PATH, trust_remote_code=True, local_files_only=True
)

model.eval()
processor = IndicProcessor(inference=True)

print("Model loaded successfully!")

def translate(text, target_language):
    processed = processor.preprocess_batch(
        [text],
        src_lang="eng_Latn",
        tgt_lang=target_language
    )

    inputs = tokenizer(
        processed,
        truncation=True,
        padding="longest",
        return_tensors="pt"
    )

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_length=256,
            num_beams=5
        )

    decoded = tokenizer.batch_decode(
        output,
        skip_special_tokens=True
    )

    return processor.postprocess_batch(
        decoded, lang=target_language
    )[0]


advisory = {
    "Symptoms": (
        "Early blight causes dark brown spots with concentric rings "
        "on older tomato leaves."
    ),

    "Prevention": (
        "Use healthy seeds, remove infected plant debris, "
        "and avoid keeping tomato leaves wet for long periods."
    ),

    "Management": (
        "Remove severely infected leaves and maintain proper spacing "
        "between tomato plants."
    ),

    "Chemical safety": (
        "Use only locally registered agricultural products. "
        "Always follow the product label and consult an agricultural expert."
    )
}

languages = {
    "Marathi": "mar_Deva",
    "Hindi": "hin_Deva"
}

for language, code in languages.items():

    print("\n" + "=" * 60)
    print(language.upper())
    print("=" * 60)

    for heading, text in advisory.items():

        print(f"\n{heading}:")
        print(translate(text, code))

print("\nTRANSLATION TEST COMPLETED!")
