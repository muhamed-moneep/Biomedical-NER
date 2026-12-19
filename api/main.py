"""
Biomedical NER API (BC5CDR: Chemical / Disease)
FastAPI + Uvicorn. Models are loaded once when the server starts.

Run:   uvicorn main:app --reload
Docs:  http://127.0.0.1:8000/docs
"""
import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForTokenClassification, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

# Every folder inside models/ that has a config.json (full model)
# or an adapter_config.json (LoRA adapter) is loaded automatically.
# The API name comes from the folder name, for example:
#   01_roberta_ner_model        -> "roberta"
#   07_roberta_lora_ner_adapter -> "roberta_lora"
DEFAULT_MODEL = "roberta"     # the best model of the team (if it is missing, the first loaded one is used)
MAX_CHARS = 20000             # reject very long texts

LABELS = ["O", "B-Chemical", "I-Chemical", "B-Disease", "I-Disease"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# same word splitting rule as the common notebook
TOKEN_RE = re.compile(r"[^\W\d_]+|\d+|[^\w\s]|_")

loaded = {}   # name -> {"tokenizer", "model", "id2label"}


# ---------------------------------------------------------------- loading
def api_name(folder_name):
    """01_roberta_ner_model -> roberta, 07_roberta_lora_ner_adapter -> roberta_lora"""
    name = folder_name.lower()
    name = re.sub(r"^\d+[_\-\s]*", "", name)                              # number at the start
    name = re.sub(r"[_\-\s]*(ner[_\-\s]*)?(model|adapter)$", "", name)   # _ner_model / _ner_adapter at the end
    name = re.sub(r"[_\-\s]*ner$", "", name)                              # _ner at the end
    return name or folder_name.lower()


def find_model_folders():
    found = {}
    if not MODELS_DIR.exists():
        print(f"[error] models folder not found: {MODELS_DIR}")
        return found
    for folder in sorted(MODELS_DIR.iterdir()):
        if not folder.is_dir():
            continue
        if not ((folder / "config.json").exists() or (folder / "adapter_config.json").exists()):
            print(f"[skip] '{folder.name}': no config.json or adapter_config.json inside")
            continue
        name = api_name(folder.name)
        if name in found:                       # two folders with the same name
            name = folder.name.lower()
        found[name] = folder
    return found


def load_one(name, path):
    try:
        # RoBERTa needs add_prefix_space=True (same as in training)
        if "roberta" in name.lower():
            tokenizer = AutoTokenizer.from_pretrained(str(path), add_prefix_space=True)
        else:
            tokenizer = AutoTokenizer.from_pretrained(str(path))

        if (path / "adapter_config.json").exists():
            # LoRA: load the base model, add the adapter, then merge them
            from peft import PeftModel
            base_name = json.loads((path / "adapter_config.json").read_text())["base_model_name_or_path"]
            id2label = dict(enumerate(LABELS))
            base = AutoModelForTokenClassification.from_pretrained(
                base_name, num_labels=len(LABELS), id2label=id2label,
                label2id={l: i for i, l in id2label.items()})
            model = PeftModel.from_pretrained(base, str(path)).merge_and_unload()
        else:
            model = AutoModelForTokenClassification.from_pretrained(str(path))
        model = model.to(DEVICE).eval()
    except Exception as e:                      # one bad model must not stop the API
        print(f"[error] could not load '{name}' from {path.name}: {e}")
        return

    id2label = {int(i): l for i, l in model.config.id2label.items()}
    if set(id2label.values()) != set(LABELS):   # e.g. LABEL_0, LABEL_1...
        id2label = {i: l for i, l in enumerate(LABELS)}

    loaded[name] = {"tokenizer": tokenizer, "model": model, "id2label": id2label}
    print(f"[ok] loaded '{name}' from '{path.name}' on {DEVICE}")


def default_model():
    if DEFAULT_MODEL in loaded:
        return DEFAULT_MODEL
    return next(iter(loaded), DEFAULT_MODEL)


@asynccontextmanager
async def lifespan(app):
    for name, path in find_model_folders().items():     # runs once at startup
        load_one(name, path)
    print(f"[done] models loaded: {list(loaded)} | default: {default_model()}")
    yield


app = FastAPI(title="Biomedical NER API",
              description="Finds Chemical and Disease mentions in biomedical text (BC5CDR).",
              lifespan=lifespan)


# ---------------------------------------------------------------- helpers
def split_words(text):
    """Split the text into words, keep the character positions."""
    matches = list(TOKEN_RE.finditer(text))
    words = [m.group() for m in matches]
    spans = [(m.start(), m.end()) for m in matches]
    return words, spans


def predict_tags(name, words):
    """One tag and one confidence per word (sliding window 512 / stride 128, like training)."""
    tokenizer = loaded[name]["tokenizer"]
    model = loaded[name]["model"]
    id2label = loaded[name]["id2label"]

    enc = tokenizer([words], is_split_into_words=True, truncation=True,
                    max_length=512, stride=128, return_overflowing_tokens=True)

    tags = ["O"] * len(words)
    scores = [0.0] * len(words)
    done = set()                                   # every word is labelled once

    for w in range(len(enc["input_ids"])):
        inputs = {k: torch.tensor([enc[k][w]]).to(DEVICE)
                  for k in tokenizer.model_input_names if k in enc}
        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits[0], dim=-1)
        pred = probs.argmax(dim=-1).tolist()
        conf = probs.max(dim=-1).values.tolist()

        previous = None
        for pos, word in enumerate(enc.word_ids(w)):
            if word is not None and word != previous and word not in done:
                tags[word] = id2label[pred[pos]]
                scores[word] = conf[pos]
                done.add(word)
            previous = word
    return tags, scores


def tags_to_entities(text, spans, tags, scores):
    """Turn BIO tags into a list of entities with type, position and confidence."""
    found, current = [], None
    for i, tag in enumerate(tags):
        if tag == "O":
            if current:
                found.append(current)
                current = None
            continue
        prefix, etype = tag.split("-", 1)
        if prefix == "B" or current is None or current["type"] != etype:
            if current:
                found.append(current)
            current = {"type": etype, "first": i, "last": i, "scores": [scores[i]]}
        else:
            current["last"] = i
            current["scores"].append(scores[i])
    if current:
        found.append(current)

    entities = []
    for e in found:
        start, end = spans[e["first"]][0], spans[e["last"]][1]
        entities.append({
            "text": text[start:end],
            "type": e["type"],
            "start": start,
            "end": end,
            "confidence": round(sum(e["scores"]) / len(e["scores"]), 4),
        })
    return entities


# ---------------------------------------------------------------- API
class PredictRequest(BaseModel):
    text: str = Field(..., examples=["Cocaine-associated chest pain and acute renal failure."])
    model: Optional[str] = Field(None, description="Which model to use. Empty = the default (best) model.",
                                 examples=["roberta"])


@app.get("/")
def home():
    return {"message": "Biomedical NER API is running. Open /docs to test it."}


@app.get("/health")
def health():
    return {"status": "ok", "default_model": default_model(), "models_loaded": list(loaded)}


@app.get("/models")
def list_models():
    return {"default": default_model(), "available": list(loaded)}


@app.post("/predict")
def predict(req: PredictRequest):
    name = (req.model or default_model()).strip().lower()
    if name not in loaded:
        raise HTTPException(status_code=400,
                            detail=f"Unknown model '{name}'. Available models: {list(loaded)}")

    text = req.text
    if not text.strip():
        raise HTTPException(status_code=400, detail="The text is empty.")
    if len(text) > MAX_CHARS:
        raise HTTPException(status_code=400,
                            detail=f"The text is too long ({len(text)} characters). Maximum is {MAX_CHARS}.")

    words, spans = split_words(text)
    if not words:
        raise HTTPException(status_code=400, detail="The text has no words.")

    tags, scores = predict_tags(name, words)
    entities = tags_to_entities(text, spans, tags, scores)
    return {"model": name, "num_words": len(words), "entities": entities}