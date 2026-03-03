"""
Transformer-based text simplification using a fine-tuned seq2seq model.
Uses BART (or configurable T5) for sentence-level simplification.
"""

import re
from typing import Optional

import nltk
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Ensure NLTK sentence tokenizer is available
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")
    nltk.download("punkt_tab")

# Default: BART fine-tuned on WikiLarge (better quality). Alternative: "mrm8488/t5-small-finetuned-text-simplification"
DEFAULT_MODEL_ID = "eilamc14/bart-base-text-simplification"
PREFIX = "Simplify: "
MAX_INPUT_LENGTH = 512  # BART limit; long sentences are truncated
MAX_NEW_TOKENS = 128
NUM_BEAMS = 4

_tokenizer: Optional[AutoTokenizer] = None
_model: Optional[AutoModelForSeq2SeqLM] = None


def _get_model(model_id: str = DEFAULT_MODEL_ID):
    """Load tokenizer and model once and cache."""
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(model_id)
        _model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
    return _tokenizer, _model


def _simplify_sentence(sentence: str, tokenizer, model) -> str:
    """Simplify a single sentence."""
    sentence = sentence.strip()
    if not sentence:
        return sentence
    # Truncate if too long for model
    if len(sentence) > MAX_INPUT_LENGTH:
        sentence = sentence[: MAX_INPUT_LENGTH - 20] + "..."
    inputs = tokenizer(
        PREFIX + sentence,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_LENGTH,
    )
    # Move inputs to same device as model (required for GPU)
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    outputs = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        num_beams=NUM_BEAMS,
        length_penalty=1.0,
        no_repeat_ngram_size=3,
        early_stopping=True,
        do_sample=False,
    )
    out = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    return out if out else sentence


def _simplify_once(text: str, tokenizer, model) -> str:
    """One pass of sentence-level simplification."""
    paragraphs = re.split(r"\n\s*\n", text)
    simplified_paragraphs = []
    for para in paragraphs:
        sentences = nltk.sent_tokenize(para)
        simplified_sentences = []
        for sent in sentences:
            out = _simplify_sentence(sent, tokenizer, model)
            simplified_sentences.append(out if out else sent)
        simplified_paragraphs.append(" ".join(simplified_sentences))
    return "\n\n".join(simplified_paragraphs)


def simplify_text(
    text: str,
    model_id: str = DEFAULT_MODEL_ID,
    device: Optional[str] = None,
    passes: int = 2,
) -> str:
    """
    Simplify the given text using a transformer model (sentence-level).

    - Splits into sentences, simplifies each, then rejoins.
    - Preserves paragraph breaks (double newlines).
    - passes=2 runs simplification twice for stronger simplification (recommended).
    """
    if not text or not text.strip():
        return text

    tokenizer, model = _get_model(model_id)
    if device is not None:
        model = model.to(device)
    else:
        try:
            import torch
            if torch.cuda.is_available():
                model = model.to("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                model = model.to("mps")
        except Exception:
            pass

    result = text
    for _ in range(max(1, passes)):
        result = _simplify_once(result, tokenizer, model)
    return result
