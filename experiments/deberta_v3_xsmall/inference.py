from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .train import MAX_LENGTH


def load_model(model_path):
    model_path = Path(model_path).expanduser()
    for name in ("config.json", "model.safetensors", "spm.model", "tokenizer_config.json"):
        if not (model_path / name).is_file():
            raise FileNotFoundError(f"File model belum tersedia: {model_path / name}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, use_fast=False, local_files_only=True
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, local_files_only=True
    ).to("cpu")
    if model.config.model_type != "deberta-v2" or model.config.id2label != {0: "ham", 1: "spam"}:
        raise ValueError("Gunakan DeBERTa SpamGuard dengan label 0=ham dan 1=spam.")
    model.eval()
    return model, tokenizer


def predict_spam(text, model, tokenizer):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Masukkan satu pesan SMS yang tidak kosong.")

    inputs = tokenizer(
        text, truncation=True, max_length=MAX_LENGTH, return_tensors="pt"
    ).to(model.device)
    with torch.inference_mode():
        probabilities = model(**inputs).logits.softmax(dim=-1)[0]
        ham_probability, spam_probability = probabilities.tolist()

    is_spam = spam_probability > ham_probability
    return {
        "label": "spam" if is_spam else "ham",
        "confidence": spam_probability if is_spam else ham_probability,
        "spam_probability": spam_probability,
        "ham_probability": ham_probability,
    }
