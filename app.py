"""
Streamlit web app for NER (Named Entity Recognition) using trained models.
Supports CRF, BiLSTM, and DistilBERT models.
"""

import os
import json
import re
import warnings

warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import torch
import torch.nn as nn
import joblib
import spacy
import numpy as np

# Check for optional dependencies
try:
    import sklearn_crfsuite

    HAS_CRF = True
except ImportError:
    HAS_CRF = False

try:
    from transformers import AutoTokenizer, AutoModelForTokenClassification

    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

# =====================================================================
# Configuration & Constants
# =====================================================================
MODELS_DIR = "models"
ENTITY_COLORS = {
    "PER": "#e45756",  # red
    "ORG": "#4c78a8",  # blue
    "GEO": "#54a24b",  # green
    "GPE": "#f58518",  # orange
    "TIM": "#72b7b2",  # teal
    "ART": "#eeca3b",  # yellow
    "EVE": "#b279a2",  # purple
    "NAT": "#9d755d",  # brown
}
ENTITY_TYPES = list(ENTITY_COLORS.keys())

# Map GMB tag prefixes to display names
TAG_TO_ENTITY = {
    "B-per": "PER",
    "I-per": "PER",
    "B-org": "ORG",
    "I-org": "ORG",
    "B-geo": "GEO",
    "I-geo": "GEO",
    "B-gpe": "GPE",
    "I-gpe": "GPE",
    "B-tim": "TIM",
    "I-tim": "TIM",
    "B-art": "ART",
    "I-art": "ART",
    "B-eve": "EVE",
    "I-eve": "EVE",
    "B-nat": "NAT",
    "I-nat": "NAT",
}

# Example sentences
EXAMPLE_SENTENCES = [
    "Barack Obama visited Cairo in May and met officials from the United Nations.",
    "Mona works at Microsoft in London since January.",
    "The European Union summit in Brussels discussed climate change policies.",
    "Google is based in Mountain View, California.",
    "Shakespeare wrote Hamlet in the early 1600s.",
]


# =====================================================================
# CRF Feature Functions (copied from ner_pipeline.py)
# =====================================================================
def word_shape(w):
    s = re.sub("[A-Z]", "X", w)
    s = re.sub("[a-z]", "x", s)
    s = re.sub("[0-9]", "d", s)
    return re.sub(r"(.)\1+", r"\1\1", s)


def token_features(sent, i):
    """Extract features for a single token."""
    word, pos, _ = sent[i]
    features = {
        "bias": 1.0,
        "word": word.lower(),
        "word[-3:]": word[-3:].lower(),
        "word[-2:]": word[-2:].lower(),
        "word[:3]": word[:3].lower(),
        "word.istitle": word.istitle(),
        "word.isupper": word.isupper(),
        "word.isdigit": word.isdigit(),
        "shape": word_shape(word),
        "pos": pos,
    }
    # Context features
    for offset, name in [(-1, "prev"), (1, "next"), (-2, "prev2"), (2, "next2")]:
        j = i + offset
        if 0 <= j < len(sent):
            w, p, _ = sent[j]
            features[f"{name}_word"] = w.lower()
            features[f"{name}_pos"] = p
            features[f"{name}_istitle"] = w.istitle()
        else:
            features[f"{name}_word"] = "<EDGE>"
    return features


def sent_to_features(sent):
    return [token_features(sent, i) for i in range(len(sent))]


# =====================================================================
# BiLSTM Model Architecture (copied from ner_pipeline.py)
# =====================================================================
class BiLSTM(nn.Module):
    def __init__(self, vocab_size, tagset_size, embedding_dim, hidden_dim):
        super(BiLSTM, self).__init__()
        self.word_embeds = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim // 2,
            num_layers=1,
            bidirectional=True,
            batch_first=True,
        )
        self.hidden2tag = nn.Linear(hidden_dim, tagset_size)
        self.dropout = nn.Dropout(0.3)

    def forward(self, sentence):
        embeds = self.word_embeds(sentence)
        lstm_out, _ = self.lstm(embeds)
        lstm_out = self.dropout(lstm_out)
        tag_space = self.hidden2tag(lstm_out)
        return tag_space


def pad_sequence(seq, maxlen, value=0):
    return (seq + [value] * maxlen)[:maxlen]


# =====================================================================
# Model Loading Functions (cached)
# =====================================================================
@st.cache_resource
def load_spacy():
    """Load spaCy model for tokenization and POS tagging."""
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        st.error(
            "spaCy model 'en_core_web_sm' not found. Run: python -m spacy download en_core_web_sm"
        )
        return None


@st.cache_resource
def load_crf_model():
    """Load CRF model."""
    path = os.path.join(MODELS_DIR, "crf.joblib")
    if not os.path.exists(path):
        return None, f"CRF model not found at {path}"
    try:
        crf = joblib.load(path)
        return crf, None
    except Exception as e:
        return None, f"Failed to load CRF model: {e}"


@st.cache_resource
def load_bilstm_model():
    """Load BiLSTM model and vocabulary."""
    model_path = os.path.join(MODELS_DIR, "bilstm.pt")
    vocab_path = os.path.join(MODELS_DIR, "vocab.json")

    if not os.path.exists(model_path) or not os.path.exists(vocab_path):
        return None, None, f"BiLSTM model or vocab not found"

    try:
        with open(vocab_path, "r") as f:
            vocab_data = json.load(f)

        word2idx = vocab_data["word2idx"]
        tag2idx = vocab_data["tag2idx"]
        idx2tag = {int(k): v for k, v in vocab_data["idx2tag"].items()}
        MAXLEN = vocab_data["MAXLEN"]
        VOCAB_SIZE = vocab_data["VOCAB_SIZE"]
        TAGSET_SIZE = vocab_data["TAGSET_SIZE"]
        EMBEDDING_DIM = vocab_data["EMBEDDING_DIM"]
        HIDDEN_DIM = vocab_data["HIDDEN_DIM"]

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model = BiLSTM(VOCAB_SIZE, TAGSET_SIZE, EMBEDDING_DIM, HIDDEN_DIM).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()

        return {
            "model": model,
            "word2idx": word2idx,
            "tag2idx": tag2idx,
            "idx2tag": idx2tag,
            "MAXLEN": MAXLEN,
            "device": device,
        }, None
    except Exception as e:
        return None, f"Failed to load BiLSTM model: {e}"


@st.cache_resource
def load_distilbert_model():
    """Load DistilBERT model and tokenizer."""
    path = os.path.join(MODELS_DIR, "distilbert_ner")
    if not os.path.exists(path):
        return None, None, f"DistilBERT model not found at {path}"
    if not HAS_TRANSFORMERS:
        return None, None, "transformers library not installed"

    try:
        tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModelForTokenClassification.from_pretrained(path)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()

        # Get id2label from model config
        id2label = model.config.id2label

        return {
            "model": model,
            "tokenizer": tokenizer,
            "id2label": id2label,
            "device": device,
        }, None
    except Exception as e:
        return None, None, f"Failed to load DistilBERT model: {e}"


# =====================================================================
# Entity Extraction & Merging Functions
# =====================================================================
def merge_bio_tags(tokens, tags):
    """Merge B-/I- tags into complete entities."""
    entities = []
    current_entity = None

    for i, (token, tag) in enumerate(zip(tokens, tags)):
        if tag == "O":
            if current_entity:
                entities.append(current_entity)
                current_entity = None
        elif tag.startswith("B-"):
            if current_entity:
                entities.append(current_entity)
            entity_type = TAG_TO_ENTITY.get(tag, tag[2:].upper())
            current_entity = {
                "text": token,
                "type": entity_type,
                "start_token": i,
                "end_token": i,
            }
        elif tag.startswith("I-") and current_entity:
            entity_type = TAG_TO_ENTITY.get(tag, tag[2:].upper())
            if entity_type == current_entity["type"]:
                current_entity["text"] += " " + token
                current_entity["end_token"] = i
            else:
                # Type mismatch, start new entity
                entities.append(current_entity)
                current_entity = {
                    "text": token,
                    "type": entity_type,
                    "start_token": i,
                    "end_token": i,
                }
        else:
            if current_entity:
                entities.append(current_entity)
                current_entity = None

    if current_entity:
        entities.append(current_entity)

    return entities


def highlight_entities(tokens, entities):
    """Create HTML with highlighted entities."""
    if not entities:
        return " ".join(tokens)

    # Build entity spans by token index
    entity_by_start = {e["start_token"]: e for e in entities}
    entity_by_end = {e["end_token"]: e for e in entities}

    html_parts = []
    i = 0
    while i < len(tokens):
        if i in entity_by_start:
            ent = entity_by_start[i]
            color = ENTITY_COLORS.get(ent["type"], "#999999")
            html_parts.append(
                f'<span style="background-color: {color}; color: white; padding: 2px 4px; border-radius: 3px; margin: 1px;">{ent["text"]}<span style="font-size: 0.7em; margin-left: 4px; opacity: 0.9;">{ent["type"]}</span></span>'
            )
            i = ent["end_token"] + 1
        else:
            html_parts.append(tokens[i])
            i += 1

    return " ".join(html_parts)


# =====================================================================
# Prediction Functions for Each Model
# =====================================================================
def predict_crf(text, crf_model, nlp):
    """Predict entities using CRF model."""
    doc = nlp(text)
    tokens = [token.text for token in doc]
    pos_tags = [token.tag_ for token in doc]
    sent = [(w, p, "O") for w, p in zip(tokens, pos_tags)]

    features = sent_to_features(sent)
    pred_tags = crf_model.predict_single(features)

    return tokens, pred_tags


def predict_bilstm(text, bilstm_data, nlp):
    """Predict entities using BiLSTM model."""
    model = bilstm_data["model"]
    word2idx = bilstm_data["word2idx"]
    idx2tag = bilstm_data["idx2tag"]
    MAXLEN = bilstm_data["MAXLEN"]
    device = bilstm_data["device"]
    tag2idx = bilstm_data["tag2idx"]

    doc = nlp(text)
    tokens = [token.text for token in doc]
    pos_tags = [token.pos_ for token in doc]

    # Convert to word IDs
    word_ids = [word2idx.get(w, 1) for w in tokens]
    padded = pad_sequence(word_ids, MAXLEN)
    tensor = torch.tensor([padded], dtype=torch.long).to(device)

    with torch.no_grad():
        logits = model(tensor)
        pred_ids = torch.argmax(logits, dim=2)[0].cpu().numpy()

    pred_tags = [idx2tag[i] for i in pred_ids[: len(tokens)]]

    return tokens, pred_tags


def predict_distilbert(text, bert_data):
    """Predict entities using DistilBERT model."""
    model = bert_data["model"]
    tokenizer = bert_data["tokenizer"]
    id2label = bert_data["id2label"]
    device = bert_data["device"]

    # Tokenize with word alignment
    encoding = tokenizer(
        text,
        truncation=True,
        max_length=128,
        return_tensors="pt",
        return_offsets_mapping=True,
    )

    # Get word_ids for alignment
    word_ids = encoding.word_ids()
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        preds = torch.argmax(outputs.logits, dim=2)[0].cpu().numpy()

    # Map subword predictions back to words
    word_preds = {}
    for idx, word_id in enumerate(word_ids):
        if word_id is not None:
            if word_id not in word_preds:
                word_preds[word_id] = preds[idx]

    # Get words from tokenizer
    words = []
    for word_id in sorted(word_preds.keys()):
        # Reconstruct word from subwords
        word_tokens = []
        for idx, w_id in enumerate(word_ids):
            if w_id == word_id:
                word_tokens.append(tokenizer.decode(input_ids[0][idx]).strip())
        words.append("".join(word_tokens))

    # Fallback: use spaCy tokens
    nlp = load_spacy()
    if nlp:
        doc = nlp(text)
        tokens = [token.text for token in doc]
        # Align predictions to spaCy tokens
        pred_tags = []
        for i in range(len(tokens)):
            if i in word_preds:
                pred_tags.append(id2label.get(int(word_preds[i]), "O"))
            else:
                pred_tags.append("O")
        return tokens, pred_tags

    # Ultimate fallback
    tokens = text.split()
    pred_tags = ["O"] * len(tokens)
    return tokens, pred_tags


# =====================================================================
# Streamlit App
# =====================================================================
def main():
    st.set_page_config(
        page_title="NER Demo",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("🔍 Named Entity Recognition Demo")
    st.markdown("Extract entities from text using trained NER models.")

    # Load spaCy
    nlp = load_spacy()
    if nlp is None:
        st.stop()

    # Check available models
    models_info = {}

    # CRF
    crf_model, crf_error = load_crf_model()
    if crf_model and HAS_CRF:
        models_info["CRF"] = {"load_func": lambda: crf_model, "error": None}
    else:
        models_info["CRF"] = {
            "load_func": None,
            "error": crf_error or "sklearn-crfsuite not installed",
        }

    # BiLSTM
    bilstm_data, bilstm_error = load_bilstm_model()
    if bilstm_data:
        models_info["BiLSTM"] = {"load_func": lambda: bilstm_data, "error": None}
    else:
        models_info["BiLSTM"] = {"load_func": None, "error": bilstm_error}

    # DistilBERT
    bert_data, bert_error = load_distilbert_model()
    if bert_data and HAS_TRANSFORMERS:
        models_info["DistilBERT"] = {"load_func": lambda: bert_data, "error": None}
    else:
        models_info["DistilBERT"] = {
            "load_func": None,
            "error": bert_error or "transformers not installed",
        }

    # Sidebar - Model Selection
    st.sidebar.header("Model Selection")

    available_models = [name for name, info in models_info.items() if info["load_func"]]
    unavailable_models = [
        name for name, info in models_info.items() if not info["load_func"]
    ]

    if not available_models:
        st.error(
            "❌ No trained models found! Please run `python ner_pipeline.py` first to train models."
        )
        st.info(
            "Expected model files in `models/`:\n- `crf.joblib`\n- `bilstm.pt` + `vocab.json`\n- `distilbert_ner/` (folder)"
        )
        st.stop()

    # Default to BiLSTM if available, else first available
    default_model = "BiLSTM" if "BiLSTM" in available_models else available_models[0]

    selected_model = st.sidebar.selectbox(
        "Choose model:",
        available_models,
        index=available_models.index(default_model),
        help="Select which NER model to use for prediction",
    )

    # Show unavailable models with reasons
    if unavailable_models:
        st.sidebar.markdown("---")
        st.sidebar.markdown("**Unavailable models:**")
        for name in unavailable_models:
            st.sidebar.caption(f"❌ {name}: {models_info[name]['error']}")

    # Model info
    model_descriptions = {
        "CRF": "Conditional Random Field with hand-crafted features (word, POS, shape, context). Fast, runs on CPU.",
        "BiLSTM": "Bidirectional LSTM with word embeddings. Trained on full dataset. Runs on CPU/GPU.",
        "DistilBERT": "Fine-tuned DistilBERT-base-cased. Best accuracy but slowest. Requires GPU for training.",
    }
    st.sidebar.info(model_descriptions.get(selected_model, ""))

    # Tabs
    tab1, tab2 = st.tabs(["🔍 Analyze Text", "📊 Model Results"])

    # =====================================================================
    # Tab 1: Analyze Text
    # =====================================================================
    with tab1:
        col1, col2 = st.columns([3, 1])

        with col1:
            # Example sentences button
            if st.button("📝 Fill Example", use_container_width=True):
                st.session_state["input_text"] = EXAMPLE_SENTENCES[0]
                st.rerun()

            # Text input
            input_text = st.text_area(
                "Enter English text:",
                value=st.session_state.get("input_text", ""),
                height=150,
                placeholder="Type or paste text here...",
                key="input_text",
            )

            analyze_button = st.button(
                "🔍 Analyze", type="primary", use_container_width=True
            )

        with col2:
            # Color legend
            st.markdown("### Entity Colors")
            legend_html = ""
            for ent_type, color in ENTITY_COLORS.items():
                legend_html += f'<div style="margin: 4px 0;"><span style="background-color: {color}; color: white; padding: 2px 8px; border-radius: 3px; font-size: 0.85em;">{ent_type}</span></div>'
            st.markdown(legend_html, unsafe_allow_html=True)

        # Run analysis
        if analyze_button and input_text.strip():
            with st.spinner(f"Running {selected_model}..."):
                try:
                    if selected_model == "CRF":
                        tokens, pred_tags = predict_crf(input_text, crf_model, nlp)
                    elif selected_model == "BiLSTM":
                        tokens, pred_tags = predict_bilstm(input_text, bilstm_data, nlp)
                    elif selected_model == "DistilBERT":
                        tokens, pred_tags = predict_distilbert(input_text, bert_data)

                    # Merge B-/I- tags into entities
                    entities = merge_bio_tags(tokens, pred_tags)

                    # Display highlighted text
                    st.markdown("### Highlighted Text")
                    highlighted = highlight_entities(tokens, entities)
                    st.markdown(
                        f'<div style="line-height: 2.5; font-size: 1.1em;">{highlighted}</div>',
                        unsafe_allow_html=True,
                    )

                    # Display entities table
                    st.markdown("### Entities Found")
                    if entities:
                        df_entities = pd.DataFrame(entities)
                        df_entities.columns = [
                            "Text",
                            "Type",
                            "Start Token",
                            "End Token",
                        ]
                        st.dataframe(
                            df_entities[["Text", "Type", "Start Token"]],
                            use_container_width=True,
                            hide_index=True,
                        )
                    else:
                        st.info("No entities found.")

                    # Show raw tags for debugging
                    with st.expander("Show raw token tags"):
                        tag_df = pd.DataFrame({"Token": tokens, "Tag": pred_tags})
                        st.dataframe(tag_df, use_container_width=True, hide_index=True)

                except Exception as e:
                    st.error(f"Error during prediction: {e}")
                    st.exception(e)

        elif analyze_button:
            st.warning("Please enter some text to analyze.")

    # =====================================================================
    # Tab 2: Model Results
    # =====================================================================
    with tab2:
        st.header("Model Comparison & Visualizations")

        # Load comparison table
        comparison_path = "model_comparison.csv"
        if os.path.exists(comparison_path):
            try:
                comparison_df = pd.read_csv(comparison_path)
                st.subheader("Model Comparison")
                st.dataframe(comparison_df, use_container_width=True, hide_index=True)
            except Exception as e:
                st.error(f"Failed to load comparison table: {e}")
        else:
            st.info(
                "Comparison table not found. Run `python ner_pipeline.py` to generate it."
            )

        # Load visualizations
        viz_path = "ner_visualizations.png"
        if os.path.exists(viz_path):
            st.subheader("Visualizations")
            st.image(viz_path, use_container_width=True)
        else:
            st.info(
                "Visualizations not found. Run `python ner_pipeline.py` to generate them."
            )

        # Explanation
        st.markdown("---")
        st.subheader("Why Entity-Level F1 Matters More Than Accuracy")
        st.markdown("""
        In Named Entity Recognition, **token-level accuracy is misleading** because the vast majority of tokens
        are "O" (non-entity). In the GMB corpus, ~85% of tokens are "O".

        - **Baseline (predict "O" for everything)**: Achieves ~84-85% token accuracy by doing nothing useful
        - **CRF Model**: ~97% token accuracy, but the real measure is **84.9% entity-level F1**
        - **BiLSTM Model**: ~91% token accuracy, but **55-78% entity-level F1** depending on training data

        **Entity-level F1** (from `seqeval`) evaluates whether entire entity spans are correctly identified:
        - **Precision**: Of predicted entities, how many are correct?
        - **Recall**: Of true entities, how many were found?
        - **F1**: Harmonic mean of precision and recall

        This is the proper metric for NER because it measures the model's ability to find
        *complete entities* (e.g., "United Nations" as one ORG, not two separate tokens).
        """)


if __name__ == "__main__":
    main()
