# NER Pipeline & Live Web Demo (GMB Corpus)

This project implements a Named Entity Recognition (NER) pipeline on the Annotated Corpus for NER (built from the Groningen Meaning Bank / GMB corpus), along with a **React + Vite + Tailwind CSS** web application and a **Python serverless API** (`api/predict.py`) ready for deployment on Vercel.

## Dataset

- **Source**: `ner_dataset.csv` (GMB / Entity Annotated Corpus)
- **Size**: 47,959 sentences, 1,048,575 tokens (80/20 sentence-level split: 38,367 train / 9,592 test, `random_state=42`)
- **Columns**: `Sentence #`, `Word`, `POS`, `Tag`
- **Entity Types**: `geo`, `gpe`, `per`, `org`, `tim`, `art`, `eve`, `nat` (8 types with `B-`/`I-` BIO prefixes + `O`)
- **Encoding**: `latin1`
- **Padding**: 99th percentile sentence length (`MAXLEN=43`) for BiLSTM

## Live Web App (React + Vite + Tailwind + Vercel Python API)

The web app lets users try NER live during project discussions using the trained **CRF (`sklearn-crfsuite`)** model:

- **Frontend (`src/`)**: React + Vite + Tailwind CSS (`.jsx` components under `src/components/`)
  - Interactive text box with clickable example sentences, loading/empty/error states
  - Color-coded inline entity highlights (`PER`, `ORG`, `GEO`, `GPE`, `TIM`, `ART`, `EVE`, `NAT`) and extracted entities table + raw BIO tags toggle
  - Model comparison (CRF vs BiLSTM vs DistilBERT), explicitly noting that **only CRF runs live** and **DistilBERT used a smaller subset**
  - Per-entity CRF metrics, `ner_visualizations.png`, and explanation of why token accuracy (`84.66%` all-`O` baseline) is misleading
- **Backend (`api/predict.py`)**: Standalone Vercel Python serverless function loading `models/crf.crfsuite`. It uses NLTK sentence tokenization (`sent_tokenize`), word tokenization (`word_tokenize`), and Penn Treebank POS tagging (`pos_tag`), then applies the CRF separately to each sentence with the existing context and word-shape features (no `ner_pipeline.py` import, no `torch` or `transformers`).

### Prediction API Input and Output

- The API accepts English text only. It returns HTTP 400 with an error message when ASCII letters make up less than 70% of the letters in the input.
- Every token and entity includes zero-based `start_char` and end-exclusive `end_char` offsets into the original input string. Token rows also include `token`, `pos`, and `tag`; entity rows include `text`, `type`, `start_token`, and `end_token`.
- Entity text is sliced from the original input, preserving punctuation and spacing. Attached possessive `"'s"` clitics stay with the preceding entity, and leading prepositions are removed from multi-token `TIM` spans.

### Running the Web App Locally

Terminal 1 (Python CRF API on port `8000`):

```bash
pip install -r requirements.txt
python api/predict.py
```

Terminal 2 (Vite React dev server on port `5173`, proxying `/api` to `http://127.0.0.1:8000`):

```bash
npm install
npm run dev
```

Production frontend build:

```bash
npm run build
```

### Dependencies

- `requirements.txt`: Lightweight inference dependencies used by Vercel (`nltk==3.9.1`, `python-crfsuite==0.9.12`, and `regex`).
- `requirements-train.txt`: Full training and Streamlit dependencies (`torch`, `transformers`, `accelerate`, `seqeval`, `pandas`, `matplotlib`, `seaborn`, `streamlit`, etc.).

## Training Pipeline (`ner_pipeline.py`)

At the top of `ner_pipeline.py`:

```python
USE_FULL_DATA_FOR_NN = True
```

Install training dependencies and run:

```bash
pip install -r requirements-train.txt
python -m spacy download en_core_web_sm
python ner_pipeline.py
```

## Results

### Model Comparison (`model_comparison.csv`)

| Model                                  | Token Accuracy | Entity-level Micro F1 | Baseline Token Acc (all O) | Note                                |
| -------------------------------------- | -------------: | --------------------: | -------------------------: | ----------------------------------- |
| **CRF (`sklearn-crfsuite`)**           |     **0.9725** |            **0.8493** |                     0.8466 | Full dataset                        |
| **BiLSTM (`PyTorch`)**                 |         0.9629 |                0.7842 |                     0.8466 | Full dataset (38,367 train)         |
| **DistilBERT-base-cased (fine-tuned)** |         0.9592 |                0.7757 |                     0.8466 | Subset (5K train, 1K test, 1 epoch) |

> **Note**: `bilstm_results.json` (`0.9156` token accuracy, `0.5418` F1) is a legacy artifact from an earlier subset experiment. `model_comparison.csv` and `ner_visualizations.png` contain the full-run results.

### CRF Entity-level Performance (9,592 Test Sentences, 22,386 Gold Entities)

| Entity        |  Precision |     Recall |         F1 |    Support |
| ------------- | ---------: | ---------: | ---------: | ---------: |
| `gpe`         |     0.9599 |     0.9414 |     0.9505 |      3,175 |
| `tim`         |     0.9044 |     0.8649 |     0.8842 |      4,049 |
| `geo`         |     0.8653 |     0.9010 |     0.8828 |      7,664 |
| `per`         |     0.7836 |     0.7660 |     0.7747 |      3,389 |
| `org`         |     0.7690 |     0.7230 |     0.7453 |      3,913 |
| `nat`         |     0.6538 |     0.3400 |     0.4474 |         50 |
| `eve`         |     0.5000 |     0.2833 |     0.3617 |         60 |
| `art`         |     0.4545 |     0.1744 |     0.2521 |         86 |
| **Micro Avg** | **0.8557** | **0.8429** | **0.8493** | **22,386** |
| **Macro Avg** |     0.7363 |     0.6243 |     0.6623 |     22,386 |

### Key Insight: Why Token Accuracy Is Misleading

- **Baseline (predict `O` for everything)**: `84.66%` token accuracy, `0.00%` entity F1
- **CRF Model**: `97.25%` token accuracy, `84.93%` entity-level micro F1
- **BiLSTM Model**: `96.29%` token accuracy, `78.42%` entity-level micro F1
- **DistilBERT (5K/1K subset)**: `95.92%` token accuracy, `77.57%` entity-level micro F1

Because ~84.66% of tokens in the corpus are `O` (non-entity), a naive classifier predicting `O` everywhere achieves 84.66% token accuracy without identifying a single entity. `seqeval` entity-level F1 evaluates whether full entity spans (e.g., `United Nations` as `B-org` + `I-org`) are matched exactly.

## CRF Tokenization and POS Tags

The CRF was trained on `ner_dataset.csv` Penn Treebank POS tags (`NNP`, `NN`, `IN`). The live API uses NLTK's `word_tokenize` and `pos_tag` to produce those token and POS inputs, and predicts each sentence independently so CRF context does not cross sentence boundaries.

Example predictions from the live API:

- `"Barack Obama visited Cairo in May and met officials from the United Nations."` -> `Barack Obama` (`PER`), `Cairo` (`GEO`), `May` (`TIM`), `United Nations` (`ORG`)
- `"Mona works at Microsoft in London since January."` -> `Mona` (`GEO`), `Microsoft` (`ORG`), `London` (`GEO`), `January` (`TIM`; leading `since` excluded from the span)
- `"The European Union summit in Brussels discussed climate change policies."` -> `European Union` (`ORG`), `Brussels` (`GEO`)

## Streamlit App (`app.py`)

The original Streamlit demo is still available for local multi-model testing:

```bash
streamlit run app.py
```
