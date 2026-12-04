# NER Pipeline for GMB Corpus

This project implements a complete Named Entity Recognition pipeline on the Annotated Corpus for NER (built from the GMB corpus).

## Dataset

- **Source**: `ner_dataset.csv` (GMB corpus)
- **Size**: 47,959 sentences, ~1M tokens
- **Columns**: Sentence #, Word, POS, Tag
- **Entity Types**: geo, gpe, per, org, tim, art, eve, nat (8 types with B-/I- prefixes)
- **Encoding**: latin1

## Pipeline Steps

1. **Load & Group**: Forward-fill empty "Sentence #" values, group into (word, pos, tag) tuples
2. **Vocabularies**: Build word2idx (with <PAD>, <UNK>) and tag2idx
3. **Padding**: Pad to 99th percentile sentence length (MAXLEN=43)
4. **Models**:
   - CRF (sklearn-crfsuite) with context features
   - BiLSTM (PyTorch) - training data size controlled by `USE_FULL_DATA_FOR_NN` flag
   - DistilBERT-base-cased - runs only if `USE_FULL_DATA_FOR_NN=True` and GPU available
5. **Evaluation**: Entity-level precision/recall/F1 using seqeval + token accuracy
6. **Visualizations**: 6 plots saved as PNG
7. **Inference**: `tag_sentence(text)` function using spaCy for tokenization

## Configuration

At the top of `ner_pipeline.py`:

```python
USE_FULL_DATA_FOR_NN = False  # Set True to:
                              # - Train BiLSTM on all 38K training sentences
                              # - Run DistilBERT fine-tuning (requires GPU)
```

## Requirements

```
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
sklearn-crfsuite>=0.3.6
torch>=2.0.0
torchvision>=0.15.0
transformers>=4.30.0
accelerate>=0.20.0
seqeval>=1.2.2
nltk>=3.8.0
spacy>=3.6.0
matplotlib>=3.7.0
seaborn>=0.13.0
tqdm>=4.65.0
```

Install with:
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger')"
```

## Running the Pipeline

```bash
python ner_pipeline.py
```

The script will:
1. Train and evaluate all models
2. Generate visualizations in `ner_visualizations.png`
3. Save model comparison in `model_comparison.csv`
4. Run inference on test sentences

## Results (Default: USE_FULL_DATA_FOR_NN=False)

### Model Comparison

| Model | Token Accuracy | Entity-level Micro F1 | Baseline Token Acc | Note |
|-------|---------------|----------------------|-------------------|------|
| CRF (sklearn-crfsuite) | 0.9725 | 0.8493 | 0.8466 | Full dataset |
| BiLSTM (PyTorch) | 0.9165 | 0.5517 | 0.8466 | Subset (5000 train) |
| DistilBERT-base-cased | N/A (USE_FULL_DATA_FOR_NN=False) | N/A (USE_FULL_DATA_FOR_NN=False) | 0.8466 | USE_FULL_DATA_FOR_NN=False |

> **NOTE**: BiLSTM was trained on a 5000-sentence subset. Results are not directly comparable to CRF which used the full training set. Set `USE_FULL_DATA_FOR_NN=True` to train BiLSTM on all data and enable DistilBERT (requires GPU).

### CRF Entity-level Performance (Full Dataset)

| Entity | Precision | Recall | F1 | Support |
|--------|-----------|--------|-----|---------|
| geo | 0.87 | 0.90 | 0.88 | 7,664 |
| gpe | 0.96 | 0.94 | 0.95 | 3,175 |
| org | 0.77 | 0.72 | 0.75 | 3,913 |
| per | 0.78 | 0.77 | 0.77 | 3,389 |
| tim | 0.90 | 0.86 | 0.88 | 4,049 |
| art | 0.45 | 0.17 | 0.25 | 86 |
| eve | 0.50 | 0.28 | 0.36 | 60 |
| nat | 0.65 | 0.34 | 0.45 | 50 |
| **Micro Avg** | **0.86** | **0.84** | **0.85** | **22,386** |

### Key Insight: Why Accuracy is Misleading

- **Baseline (predict "O" for everything)**: 84.66% token accuracy
- **CRF Model**: 97.25% token accuracy, 84.93% entity F1
- **BiLSTM Model**: 91.65% token accuracy, 55.17% entity F1

The baseline achieves 84.66% accuracy by simply predicting "O" for every token (since ~85% of tokens are "O"). This demonstrates why token-level accuracy is misleading for NER - entity-level F1 is the proper metric.

## Visualizations

The following plots are saved in `ner_visualizations.png`:

1. **Distribution of Entity Types** - Count of each entity type in the dataset
2. **Sentence Length Distribution** - Histogram with MAXLEN=43 marked
3. **Token Accuracy vs Entity-level F1** - Comparison showing why accuracy is misleading (DistilBERT shows N/A)
4. **F1 per Entity Type** - CRF F1 scores for each entity type
5. **Confusion Matrix** - CRF tag predictions vs ground truth
6. **Entity Support** - Number of entities per type

## Inference Examples

### CRF Model
```
Input: Barack Obama visited Cairo in May and met officials from the United Nations.
Predictions:
  Barack
  Obama -> B-per
  visited
  Cairo
  in
  May -> B-tim
  and
  met
  officials
  from
  the
  United -> B-org
  Nations -> I-org
  .

Input: Mona works at Microsoft in London since January.
Predictions:
  Mona
  works
  at
  Microsoft
  in
  London -> B-geo
  since -> B-tim
  January -> I-tim
  .
```

### BiLSTM Model (trained on subset)
```
Input: Barack Obama visited Cairo in May.
Predictions:
  Barack
  Obama
  visited
  Cairo
  in
  May -> B-tim
  .
```

## Files Generated

### Training Pipeline (`ner_pipeline.py`)
- `ner_visualizations.png` - 6 visualization plots
- `model_comparison.csv` - Model comparison table
- `requirements.txt` - Dependencies
- `models/crf.joblib` - Trained CRF model
- `models/bilstm.pt` - Trained BiLSTM model weights
- `models/vocab.json` - Vocabulary and hyperparameters for BiLSTM
- `models/distilbert_ner/` - Fine-tuned DistilBERT model + tokenizer

## Streamlit Web App (`app.py`)

Run the interactive NER demo:

```bash
streamlit run app.py
```

### Features:
1. **Text Analysis**: Enter any English text and analyze with selected model
2. **Model Selection**: Sidebar to choose CRF, BiLSTM, or DistilBERT (only shows available models)
3. **Entity Highlighting**: Color-coded entities (PER, ORG, GEO, GPE, TIM, ART, EVE, NAT)
4. **Entity Table**: Extracted entities with text, type, and position
5. **Example Sentences**: One-click fill with test sentences
6. **Model Results Tab**: View comparison table and visualizations with explanation

### Requirements for Web App:
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Notes

- CRF uses hand-crafted features: word, prefix/suffix, shape, POS, and context words
- BiLSTM uses word embeddings + bidirectional LSTM (trained on 5K subset by default)
- DistilBERT fine-tuning requires `USE_FULL_DATA_FOR_NN=True` and a GPU
- DistilBERT now uses proper subword alignment: `is_split_into_words=True` with `word_ids()` to map labels to first subword only, -100 for special tokens and subsequent subwords
- All random splits use `random_state=42` for reproducibility
- Train/test split is at sentence level (80/20), not token level