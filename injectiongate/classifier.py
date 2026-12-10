"""Layer 2 - DeBERTa classifier.

Loads the ProtectAI prompt-injection model once and returns, for each text,
the probability (0.0 - 1.0) that it is an injection.
"""

from . import config

_tokenizer = None
_model = None
_inj_idx = 1


def load():
    """Load the model once (later calls reuse it)."""
    global _tokenizer, _model, _inj_idx
    if _model is not None:
        return
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(config.CPU_THREADS)
    _tokenizer = AutoTokenizer.from_pretrained(config.MODEL_ID)
    _model = AutoModelForSequenceClassification.from_pretrained(config.MODEL_ID)
    _model.eval()
    for idx, name in _model.config.id2label.items():
        if "INJ" in str(name).upper():
            _inj_idx = int(idx)


def score(texts, batch_size=8, max_length=256, show_progress=False):
    """Return the injection probability for each text."""
    import torch

    load()
    scores = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        enc = _tokenizer(batch, padding=True, truncation=True,
                         max_length=max_length, return_tensors="pt")
        with torch.no_grad():
            probs = torch.softmax(_model(**enc).logits, dim=-1)
        scores.extend(probs[:, _inj_idx].tolist())
        if show_progress:
            print(f"  scored {min(start + batch_size, len(texts))}/{len(texts)}", end="\r")
    if show_progress:
        print()
    return scores
