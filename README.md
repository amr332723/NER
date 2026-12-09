# NER Pipeline & Live Web Demo (GMB Corpus)

This project implements a Named Entity Recognition (NER) pipeline on the Annotated Corpus for NER (built from the Groningen Meaning Bank / GMB corpus), along with a **React + Vite + Tailwind CSS** web application and a **Python serverless API** (`api/predict.py`) ready for deployment on Vercel.

**Live site:** [NER Explorer](https://ner-explorer.vercel.app)

## Dataset

- **Source**: `ner_dataset.csv` (GMB / Entity Annotated Corpus)
- **Size**: 47,959 sentences, 1,048,575 tokens (80/20 sentence-level split: 38,367 train / 9,592 test, `random_state=42`)
- **Columns**: `Sentence #`, `Word`, `POS`, `Tag`
- **Entity Types**: `geo`, `gpe`, `per`, `org`, `tim`, `art`, `eve`, `nat` (8 types with `B-`/`I-` BIO prefixes + `O`)
- **Encoding**: `latin1`
- **Padding**: 99th percentile sentence length (`MAXLEN=43`) for BiLSTM

## Live Web App (React + Vite + Tailwind + Vercel Python API)

The web app lets users try NER live during project discussions. Training uses **sklearn-crfsuite**; the API loads the saved CRF model with **python-crfsuite (`pycrfsuite`)**:

- **Frontend (`src/`)**: React + Vite + Tailwind CSS (`.jsx` components under `src/components/`)
  - Interactive text box with clickable example sentences, loading/empty/error states
  - Color-coded inline entity highlights (`PER`, `ORG`, `GEO`, `GPE`, `TIM`, `ART`, `EVE`, `NAT`) and extracted entities table + raw BIO tags toggle
  - Model comparison (CRF vs BiLSTM vs DistilBERT), explicitly noting that **only CRF runs live** and **DistilBERT used a smaller subset**
  - Per-entity CRF metrics, `ner_visualizations.png`, and an explanation of why token accuracy can be misleading
- **Backend (`api/predict.py`)**: Standalone Vercel Python serverless function loading `models/crf.crfsuite` with `pycrfsuite`. It uses NLTK sentence tokenization (`sent_tokenize`), word tokenization (`word_tokenize`), and Penn Treebank POS tagging (`pos_tag`), then applies the CRF separately to each sentence with the shared features from `features.py` (no `ner_pipeline.py` import, no `torch` or `transformers`).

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

## Reproduce the numbers

Place `ner_dataset.csv` in the repository root before running these commands. The file is gitignored; it is the Kaggle **"Annotated Corpus for Named Entity Recognition"** (GMB) dataset.

```bash
pip install sklearn-crfsuite seqeval pandas scikit-learn nltk python-crfsuite
python train_crf.py --baseline
python eval_crf.py --model models/crf_baseline.crfsuite --baseline
python train_crf.py
python eval_crf.py --model models/crf.crfsuite
```

`train_crf.py` scores on the dataset's own tokens and POS tags. `eval_crf.py` scores the real serving path using the NLTK tokenizer and POS tagger; its second number is the one that reflects the live demo.

## Results

The serving-path results below use the same test split. The training-path row is from the saved `metrics/crf.json` produced by `python train_crf.py`.

| Run | Command | Token accuracy | Entity micro F1 | PER F1 | Shipped? |
| --- | --- | ---: | ---: | ---: | :---: |
| Serving-path baseline | `python eval_crf.py --model models/crf.crfsuite --baseline` | 0.9665 | 0.8111 | 0.7493 | yes |
| Serving-path + name gazetteer | `python eval_crf.py --model models/crf.crfsuite --baseline --name-gazetteer` | 0.9654 | 0.8005 | 0.7200 | no |
| Training-path evaluation (extended features) | historical run, model no longer in repo | 0.9717 | 0.8463 | 0.7771 | n/a |

Run date: 2026-12-09. The chart is generated from the two serving-path metric files by `scripts/plot_f1.py`.

![Entity F1 by type](figures/f1_by_type.png)

The optional gazetteer is an untrained post-processing layer in `gazetteer.py`: it upgrades eligible single-token GEO/GPE/ORG/ART spans to PER using the NLTK names corpus plus Latin-spelled Arabic names in `data/arabic_first_names.txt`, excluding names in `data/name_stoplist.txt`; `scripts/build_first_names.py` builds `data/first_names.txt`. It upgraded 318 gold-aligned tokens, only 23 correctly, and both entity micro F1 and PER F1 fell, so it is rejected and stays off.

The shipped system is the baseline CRF with `USE_EXTENDED_FEATURES = False` and `USE_NAME_GAZETTEER = False`. A first name the model never saw in training is often labelled as a place or organization; this remains a known limitation. Arabic-script input is rejected by the English-only API, so the Arabic name list covers Latin spellings. The extended-feature serving-path row is omitted because its trained model is no longer available to reproduce; the remaining extended metrics are for the training path only.

## Error analysis

`scripts/error_analysis.py` reuses the test split, NLTK tokenization, and alignment from `eval_crf.py`. These examples are copied from its `--limit 20 --confusions` output.

- **Sentence:** Rice spoke to reporters aboard Air Force One Sunday as she accompanied President Bush home from a trip to the Middle East .  
  **Gold span:** TIM "Sunday"  
  **Predicted span:** TIM "One Sunday"  
  **Likely cause:** The model may have included the aircraft name's final word in the time span.

- **Sentence:** Pakistani President Pervez Musharraf has dismissed opposition protests over the suspension of the country 's top judge , saying his critics are trying to politicize a constitutional and judicial issue .  
  **Gold span:** GPE "Pakistani"  
  **Predicted span:** ORG "Pakistani"  
  **Likely cause:** The capitalized demonym may have been read as the start of an organization name.

- **Sentence:** Mr. Medvedev and U.S. President Barack Obama signed the treaty last month in the Czech capital , Prague .  
  **Gold span:** ORG "U.S."  
  **Predicted span:** GEO "U.S."  
  **Likely cause:** The abbreviation may have been confused with a geographic name.

- **Sentence:** When the Peasant rose in pursuit , the Eagle let the bundle fall again .  
  **Gold span:** none  
  **Predicted span:** ORG "Eagle"  
  **Likely cause:** Capitalization after an article may have led the model to treat a common noun as an organization.

- **Sentence:** Xinhua said a tip to police prompted an investigation of Mr. Li that began shortly after the successful launch of the Shenzhou Five rocket in October of 2003 .  
  **Gold span:** ORG "Shenzhou"  
  **Predicted span:** ORG "Shenzhou Five"  
  **Likely cause:** The model may have absorbed the following title-case token into the organization span.

Top span-level confusion pairs from the same run:

| Gold type | Predicted type | Count |
| --- | --- | ---: |
| ORG | GEO | 475 |
| PER | PER | 370 |
| GPE | ORG | 312 |
| O | ORG | 304 |
| GPE | GEO | 302 |

PER → PER entries are span-boundary errors, not type errors.

## CRF Tokenization and POS Tags

The CRF was trained on `ner_dataset.csv` Penn Treebank POS tags (`NNP`, `NN`, `IN`). The live API uses NLTK's `word_tokenize` and `pos_tag` to produce those token and POS inputs, and predicts each sentence independently so CRF context does not cross sentence boundaries.

Example predictions from the live API:

- `"Barack Obama visited Cairo in May and met officials from the United Nations."` -> `Barack Obama` (`PER`), `Cairo` (`GEO`), `May` (`TIM`), `United Nations` (`ORG`)
- `"Mona works at Microsoft in London since January."` -> Local API result verified with the existing model: `Mona` (`GEO`), `Microsoft` (`ORG`), `London` (`GEO`), `January` (`TIM`; leading `since` excluded from the entity span)
- `"The European Union summit in Brussels discussed climate change policies."` -> `European Union` (`ORG`), `Brussels` (`GEO`)

## Streamlit App (`app.py`)

The original Streamlit demo is still available for local multi-model testing:

```bash
streamlit run app.py
```
