# Biomedical NER API (BC5CDR: Chemical / Disease)

A local FastAPI service that finds **Chemical** and **Disease** mentions in biomedical text.
It serves the models we compared in the project (DSC 311, project idea #17). The best model
(RoBERTa) is the default one, and the user can choose any other model with the `model` field.

## Available models

| API name | Model | Folder inside `models/` |
|---|---|---|
| `roberta` (default, best) | RoBERTa-base, full fine-tuning | `01_roberta_ner_model` |
| `deberta` | DeBERTa-v3-small | `02_deberta_ner_model` |
| `albert` | ALBERT-base-v2 | `03_albert_ner_model` |
| `electra` | ELECTRA-small | `04_electra_ner_model` |
| `bert` | BERT-base-cased | `05_bert_ner_model` |
| `distilbert` | DistilBERT | `06_distilbert_ner_model` |
| `roberta_lora` | RoBERTa-base + LoRA adapter | `07_roberta_lora_ner_adapter` |

Every folder inside `models/` that has a `config.json` (full model) or an `adapter_config.json`
(LoRA) is loaded automatically at startup. The API name comes from the folder name.
The full results of the comparison are in the main README of the project.

## Setup

1. Install Python 3.12 (we tested with 3.12).
2. Download the model folders (about 2 GB in total) from: **<PUT THE DOWNLOAD LINK HERE>**
   and put them inside `api/models/`, like this:
   ```
   api/
   ├── main.py
   ├── requirements.txt
   └── models/
       ├── 01_roberta_ner_model/
       ├── 02_deberta_ner_model/
       └── ...
   ```
   The API also works with only some of the folders. Missing models are skipped.
3. Install the libraries (from the `api` folder):
   ```
   python -m pip install -r requirements.txt
   ```
   Note: `torch` is pinned to 2.8.0, because newer versions break the DeBERTa code in
   `transformers` 4.x. The first start of `roberta_lora` downloads `roberta-base`
   from Hugging Face, so it needs an internet connection once.

## Run

From the `api` folder:
```
python -m uvicorn main:app
```
Wait for `Application startup complete` (loading the models takes a few minutes on CPU),
then open **http://127.0.0.1:8000/docs** (Swagger UI).
Press `Ctrl + C` to stop the server.

## Endpoints

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Server status, default model and loaded models |
| GET | `/models` | List of the models you can choose |
| POST | `/predict` | Find the entities in a text |

### Example

Request body:
```json
{
  "text": "The patient developed severe hypotension after taking lisinopril.",
  "model": "roberta"
}
```
`model` is optional. If it is empty, the default model is used.

Response:
```json
{
  "model": "roberta",
  "num_words": 9,
  "entities": [
    {"text": "hypotension", "type": "Disease", "start": 29, "end": 40, "confidence": 0.988},
    {"text": "lisinopril", "type": "Chemical", "start": 54, "end": 64, "confidence": 0.987}
  ]
}
```
`start` and `end` are character positions in the text you sent.

### Errors

Invalid input returns a clear message with status code `400`: empty text, text longer than
20,000 characters, or an unknown model name (the message lists the available models).

## How it works

- The models are loaded once when the server starts, not on every request.
- The text is split into words with the same rule as the common notebook, then tokenized with
  a sliding window (max length 512, stride 128), like in training.
- Each word gets the tag of its first sub-token, and the BIO tags are turned into entities.
