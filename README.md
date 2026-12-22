# Biomedical NER on BC5CDR: Chemicals and Diseases

**DSC 311 - Basic of AI Skills | NLP track | Idea 17: Biomedical NER**

We build and compare deep learning models that find **chemicals** and **diseases** in PubMed abstracts. The team fine-tunes six pretrained Hugging Face models and compares them with a CRF baseline, using the same data split, the same seed and entity-level scores. We also built a FastAPI backend, a small front end, a real-time client and a LoRA experiment (bonus).

## Dataset

**BC5CDR** (BioCreative V Chemical-Disease Relation corpus), taken from the public repository `JHnlp/BioCreative-V-CDR-Corpus` on GitHub. The data notebook downloads it by itself if it is missing.

| Split | Abstracts | Chemical entities | Disease entities |
|---|---|---|---|
| Train | 500 | 5,203 | 4,182 |
| Validation | 500 | 5,347 | 4,244 |
| Test | 500 | 5,385 | 4,424 |

Each word gets one of 5 BIO tags: `O`, `B-Chemical`, `I-Chemical`, `B-Disease`, `I-Disease`. Words are split with one fixed rule (the same in the data notebook and in the API), and long abstracts use a sliding window (max length 512, stride 128). Validation and test words are scored once.

## Repository structure

```
notebooks/    the shared data + baseline notebook, one notebook per model, results_comparison.ipynb
api/          main.py (FastAPI) and requirements.txt
frontend/     app.py (Streamlit) and frontend_requirements.txt
docs/         results table (csv) and charts (png)
models/       trained models (NOT in the repo, download link below)
README.md
```

## Models and baseline

| Model | Checkpoint |
|---|---|
| CRF (baseline) | `sklearn-crfsuite` |
| RoBERTa-base | `roberta-base` |
| ELECTRA-small | `google/electra-small-discriminator` |
| DeBERTa-v3-small | `microsoft/deberta-v3-small` |
| ALBERT-base | `albert-base-v2` |
| BERT-base-cased | `bert-base-cased` |
| DistilBERT-base-cased | `distilbert-base-cased` |
| RoBERTa + LoRA (bonus) | `roberta-base` with LoRA adapters |

**Fair comparison:** same train / validation / test split, test set used only once at the end, seed 42, batch size 8, weight decay 0.01. Team settings: learning rate 3e-5, 3 epochs. Exceptions:

- **ELECTRA-small** was tuned on the validation set (4 settings tried). The best was learning rate 3e-4 with 10 epochs; with the team setting its validation F1 was only 0.500. The test set was not used to choose it, but its training budget is larger than the others.
- **LoRA** uses learning rate 1e-3, because 3e-5 gave F1 = 0.000 with LoRA (the model predicted only `O`).

## Results (test set, entity level)

| Model | Val F1 | Precision | Recall | F1 | Chemical F1 | Disease F1 | Params (M) | Size (MB) | Train (min) | Inference (s) |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| RoBERTa-base | 0.862 | 0.828 | 0.875 | **0.851** | 0.899 | 0.795 | 124.06 | 473.3 | 1.13 | 3.95 |
| ELECTRA-small | 0.844 | 0.816 | 0.849 | 0.832 | 0.873 | 0.784 | 13.5 | 51.4 | 1.6 | 3.1 |
| DeBERTa-v3-small | - | 0.784 | 0.884 | 0.831 | 0.867 | 0.789 | 141.31 | 539.1 | 2.5 | 12.5 |
| ALBERT-base | 0.848 | 0.803 | 0.856 | 0.829 | 0.877 | 0.772 | 11.1 | 42.3 | 1.9 | 9.54 |
| RoBERTa + LoRA (bonus) | 0.822 | 0.796 | 0.837 | 0.816 | 0.868 | 0.755 | 0.30 (trainable) | 1.15 (adapter) | 1.38 | 7.19 |
| BERT-base-cased | 0.813 | 0.750 | 0.836 | 0.791 | 0.851 | 0.721 | 107.72 | 410.9 | 1.8 | 5.0 |
| CRF (baseline) | 0.793 | 0.855 | 0.711 | 0.776 | 0.803 | 0.745 | - | - | - | - |
| DistilBERT-base-cased | 0.782 | 0.738 | 0.809 | 0.772 | 0.831 | 0.701 | 65.19 | 248.7 | 0.75 | 2.46 |

## f1 score
<img width="1200" height="600" alt="image" src="https://github.com/user-attachments/assets/3d9ba4a7-506c-4d1d-9ee2-fc0854b3c592" />

## precision and recall
<img width="1350" height="600" alt="image" src="https://github.com/user-attachments/assets/ecb8da76-c7d8-4ee3-9da4-b7170540ef68" />

## comparisons between accuracy, size and speed
<img width="1800" height="675" alt="image" src="https://github.com/user-attachments/assets/f305e88e-ce37-4d69-a14e-a97506e64aa2" />

Notes: size is the float32 weights in MB (for LoRA, the saved adapter, and `Params` counts only the trainable parameters). Inference time is for the whole test set (500 abstracts). Each model was timed once in its own notebook (Tesla T4, fp16, batch size 8), with two differences: DistilBERT used batch size 32 and a warm-up run, and in the ELECTRA, ALBERT and BERT notebooks the metric computation was still running during the timed prediction. So **only big gaps are reliable** (for example DeBERTa is about 3 times slower than RoBERTa), not small ones.

![F1 of every model](docs/f1_comparison.png)
![Precision, recall and F1](docs/precision_recall_f1.png)
![F1 for each entity type](docs/f1_by_entity_type.png)
![Accuracy vs size vs speed](docs/f1_vs_size_and_speed.png)

## lora vs full tuning
,Full fine-tuning,LoRA,Change
Test F1,0.851,0.816,-0.035
Val F1,0.862,0.822,-0.040
Chemical F1,0.899,0.868,-0.031
Disease F1,0.795,0.755,-0.040
Trainable params,"124,058,885","298,757",0.24% of the full model
Saved size (MB),473.3,1.15,412x smaller
Training (min),1.13,1.38,1.22x the time
Inference (s),3.95,7.19,1.82x the time

### What the results show

- **RoBERTa-base is the best model** (F1 0.851), 0.075 above the CRF baseline (0.776).
- **Five of the six pretrained models beat the CRF.** The exception is **DistilBERT-base-cased** (F1 0.772), which is 0.004 below the CRF, so on F1 it is about equal to the baseline.
- All six pretrained models find more entities than the CRF (higher recall, from 0.809 to 0.884 against 0.711) but make more wrong ones (lower precision, from 0.738 to 0.828 against 0.855).
- Behind RoBERTa, **ELECTRA-small, DeBERTa-v3-small and ALBERT-base are practically tied** (0.832, 0.831 and 0.829, within 0.003 F1). We do not claim an order between them.
- **Chemicals are easier than diseases** for every model.
- **Trade-off:**
  - ALBERT-base is the smallest (42 MB), 11x smaller than RoBERTa-base (473 MB), and loses 0.022 F1.
  - ELECTRA-small is 9x smaller (51 MB), measured at 3.1 s on the test set (about the same as RoBERTa-base, within the measurement error) and loses 0.019 F1.
  - DistilBERT has the lowest measured time (2.46 s, with batch size 32, so not exactly comparable) and is the quickest to train (45 s), but it is the least accurate of the six (0.079 F1 below RoBERTa).
  - DeBERTa-v3-small is the largest (539 MB) and the slowest (12.5 s, about 3x RoBERTa), with no clear accuracy advantage over the much smaller ELECTRA-small and ALBERT-base (within 0.003 F1).
- ALBERT-base is small because it shares weights between layers, but it still runs 12 layers like BERT-base, so it is not faster (9.54 s vs 5.0 s for BERT, a gap larger than expected that should be re-measured).
- For the API we use RoBERTa-base as the default model, and the user can choose any other.

## Error analysis (explainability for NER)

Entity-level error analysis of the best model (RoBERTa-base, test set, 9,809 gold entities). An entity is correct only if the words and the type are both right.

| Group | Count |
|---|---|
| Gold entities found correctly | 8,587 |
| Gold found, but wrong boundary or type | 716 |
| Gold missed | 506 |
| Predicted: extra entity (not in the gold) | 995 |
| Predicted: wrong boundary | 772 |
| Predicted: wrong type | 13 |

![RoBERTa error types](docs/roberta_error_types.png)

Examples (the entity is marked `<<...>>[Type]`):

- **Correct:** "...anxiety and `<<depression>>[Disease]` than nonusers", "...during phenylephrine ( `<<Phe>>[Chemical]` ) - induced hypertension".
- **Extra entity:** "...We supposed that `<<intravascular>>[Disease]` hypovolemia...", "...retarded fetal `<<growth>>[Disease]` was not observed...". General medical words are marked as diseases.
- **Wrong boundary:** the model predicted `<<bilirubin 4>>[Chemical]` but the gold is `bilirubin`; it predicted `<<seizures>>[Disease]` but the gold is `Generalised and focal seizures`.
- **Missed:** "...15 / `<<HTN>>[Disease]` group", "...non ionic `<<PRC>>[Chemical]`", "...Re , Rg 1 , or `<<Rb 1>>[Chemical]`". Abbreviations and short names are often missed.

What we see: the model almost never confuses the type (13 cases). Its difficulty is **where the entity starts and ends**, plus extra detections of general words and missed abbreviations. The full error analysis of each model is in its own notebook, and the details above are in `notebooks/results_comparison.ipynb`. For comparison, DistilBERT found 7,932 of the 9,809 gold entities exactly (925 with a wrong boundary, 112 with a wrong type, 840 missed) and made 1,591 false alarms; BERT missed 819, found 868 with a wrong boundary or type and invented 1,304.

## Setup and how to run

**Notebooks (Google Colab with GPU):** open a notebook in Colab, choose `Runtime > Change runtime type > GPU`, and run the cells from top to bottom. Main libraries: `transformers>=4.46,<5`, `datasets`, `seqeval`, `accelerate`, `sentencepiece`. `notebooks/results_comparison.ipynb` only needs `pandas` and `matplotlib`.

**API (FastAPI):**

1. Download the models (https://drive.google.com/drive/folders/1WvjKU0FWI33k0RwDe2Iqe5O1ghdMZqci?usp=drive_link) and put each one in its own folder inside `api/models/`, named like `05_roberta_ner_model`, `02_deberta_ner_model`, `07_albert_ner_model`. The API loads every folder that has a `config.json`, once, when it starts. The name in the API comes from the folder name (`05_roberta_ner_model` becomes `roberta`).
2. Install and run:
   ```
   cd api
   pip install -r requirements.txt
   uvicorn main:app
   ```
3. Open http://127.0.0.1:8000/docs (Swagger UI).

| Endpoint | What it does |
|---|---|
| `GET /health` | status, default model and loaded models |
| `GET /models` | the available models and the default (`roberta`) |
| `POST /predict` | body `{"text": "...", "model": "roberta"}` (`model` is optional); returns the entities with type, position and confidence |

Empty text, text longer than 20,000 characters, or an unknown model name return a clear `400` error.

**Front end (Streamlit):** start the API first, then
```
cd frontend
pip install -r frontend_requirements.txt
streamlit run app.py
```
It opens at http://localhost:8501. Choose a model, paste a text and the entities are shown in colour (chemicals yellow, diseases red).

## Bonus features

- **FastAPI backend:** see above (model chosen by the user, input validation, Swagger UI).
- **Small front end:** Streamlit app in `frontend/`.
- **Real-time client:**
- **LoRA (RoBERTa-base):** adapters with r = 8, alpha = 16, dropout 0.1, lr= 1e^-3 on the `query` and `value` layers, compared with full fine-tuning:

| | Full fine-tuning | LoRA | Change |
|---|---|---|---|
| Test F1 | 0.851 | 0.816 | -0.035 |
| Chemical / Disease F1 | 0.899 / 0.795 | 0.868 / 0.755 | -0.031 / -0.040 |
| Trainable parameters | 124,058,885 | 298,757 | 0.24% |
| Saved size | 473.3 MB | 1.15 MB | 412x smaller |
| Training time | 1.13 min | 1.38 min | 1.22x |
| Inference time (test set) | 3.95 s | 7.19 s | 1.82x |

  LoRA gives a much smaller file but loses 3.5 points of F1, and in our runs it was not faster to train or to run.

## Trained models

**https://drive.google.com/drive/folders/1WvjKU0FWI33k0RwDe2Iqe5O1ghdMZqci?usp=drive_link**
