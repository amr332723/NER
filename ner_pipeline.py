"""
NER pipeline on ner_dataset.csv (GMB corpus)
1 Load & group -> 2 Vocabularies -> 3 Padding -> 4 Model -> 5 Entity-level eval
+ visualizations + tagging a new sentence.

Models compared:
- Baseline CRF (sklearn-crfsuite) with context features
- BiLSTM in PyTorch (GPU if available)
- Fine-tuned DistilBERT-base-cased for token classification (on subset)
"""

# Configuration flags
USE_FULL_DATA_FOR_NN = (
    True  # Set True to train BiLSTM on full data and run DistilBERT if GPU available
)

import re
import collections
import warnings
import json
import os

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# ML libraries
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import sklearn_crfsuite
import joblib

# Create models directory
os.makedirs("models", exist_ok=True)

# Deep learning
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Transformers for DistilBERT
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
)

# Evaluation
from seqeval.metrics import (
    precision_score,
    recall_score,
    f1_score,
    classification_report as seqeval_report,
)

# NLP utilities
import nltk
import spacy

# ------------------------------------------------------ 1) Load and group
print("=" * 60)
print("STEP 1: Load and group data")
print("=" * 60)

df = pd.read_csv("ner_dataset.csv", encoding="latin1")
df["Sentence #"] = df["Sentence #"].ffill()
df["Word"] = df["Word"].fillna("<NA>").astype(str)

sentences = (
    df.groupby("Sentence #", sort=False)
    .apply(lambda g: list(zip(g["Word"], g["POS"], g["Tag"])))
    .tolist()
)

print(f"Sentences: {len(sentences)} | Tokens: {len(df)}")
print(f"Example: {sentences[0][:8]}")

# ------------------------------------------------------ 2) Build vocabularies
print("\n" + "=" * 60)
print("STEP 2: Build vocabularies")
print("=" * 60)

word2idx = {"<PAD>": 0, "<UNK>": 1}
for w in df["Word"].unique():
    word2idx[w] = len(word2idx)

tags = sorted(df["Tag"].unique())
# Add PAD tag for padding
tags = ["<PAD>"] + tags
tag2idx = {t: i for i, t in enumerate(tags)}
idx2tag = {i: t for t, i in tag2idx.items()}

print(f"Vocab size: {len(word2idx)} | Tags: {len(tags)}")
print(f"Tags: {tags}")

# ------------------------------------------------------ 3) Pad the sentences
print("\n" + "=" * 60)
print("STEP 3: Pad sequences")
print("=" * 60)

lengths = [len(s) for s in sentences]
MAXLEN = int(np.percentile(lengths, 99))


def pad(seq, value=0):
    return (seq + [value] * MAXLEN)[:MAXLEN]


X_ids = np.array([pad([word2idx.get(w, 1) for w, _, _ in s]) for s in sentences])
y_ids = np.array(
    [pad([tag2idx[t] for _, _, t in s], tag2idx["<PAD>"]) for s in sentences]
)

print(f"Max length (99th percentile): {MAXLEN} | Padded matrix: {X_ids.shape}")

# ------------------------------------------------------ Split data at sentence level
print("\n" + "=" * 60)
print("STEP 4: Train/test split (80/20 at sentence level)")
print("=" * 60)

tr_idx, te_idx = train_test_split(
    np.arange(len(sentences)), test_size=0.2, random_state=42
)

X_train, X_test = X_ids[tr_idx], X_ids[te_idx]
y_train, y_test = y_ids[tr_idx], y_ids[te_idx]

train_sentences = [sentences[i] for i in tr_idx]
test_sentences = [sentences[i] for i in te_idx]

print(
    f"Train sentences: {len(train_sentences)} | Test sentences: {len(test_sentences)}"
)

# =====================================================================
# MODEL 1: CRF with sklearn-crfsuite
# =====================================================================
print("\n" + "=" * 60)
print("MODEL 1: CRF (sklearn-crfsuite)")
print("=" * 60)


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


def sent_to_labels(sent):
    return [label for _, _, label in sent]


X_train_crf = [sent_to_features(s) for s in train_sentences]
y_train_crf = [sent_to_labels(s) for s in train_sentences]
X_test_crf = [sent_to_features(s) for s in test_sentences]
y_test_crf = [sent_to_labels(s) for s in test_sentences]

crf = sklearn_crfsuite.CRF(
    algorithm="lbfgs",
    c1=0.1,
    c2=0.1,
    max_iterations=100,
    all_possible_transitions=True,
    verbose=False,
)

print("Training CRF...")
crf.fit(X_train_crf, y_train_crf)
y_pred_crf = crf.predict(X_test_crf)

# CRF entity-level evaluation
print("\nCRF Entity-level evaluation:")
print(seqeval_report(y_test_crf, y_pred_crf))

# CRF token accuracy
flat_y_test = [tag for sent in y_test_crf for tag in sent]
flat_y_pred = [tag for sent in y_pred_crf for tag in sent]
crf_token_acc = sum(p == g for p, g in zip(flat_y_pred, flat_y_test)) / len(flat_y_test)
baseline_acc = sum(1 for t in flat_y_test if t == "O") / len(flat_y_test)
print(
    f"CRF Token accuracy: {crf_token_acc:.4f} | Baseline (predict O): {baseline_acc:.4f}"
)

crf_f1 = f1_score(y_test_crf, y_pred_crf)

# Save CRF model
joblib.dump(crf, "models/crf.joblib")
print("CRF model saved to models/crf.joblib")

# =====================================================================
# MODEL 2: BiLSTM (PyTorch) - simplified for speed
# =====================================================================
print("\n" + "=" * 60)
print("MODEL 2: BiLSTM (PyTorch)")
print("=" * 60)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Training BiLSTM on full dataset
SUBSET_SIZE = len(train_sentences)
print(f"Training BiLSTM on all {SUBSET_SIZE} sentences")

X_train_subset = X_train[:SUBSET_SIZE]
y_train_subset = y_train[:SUBSET_SIZE]

X_train_tensor = torch.tensor(X_train_subset, dtype=torch.long)
y_train_tensor = torch.tensor(y_train_subset, dtype=torch.long)
X_test_tensor = torch.tensor(X_test, dtype=torch.long)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

VOCAB_SIZE = len(word2idx)
TAGSET_SIZE = len(tag2idx)
EMBEDDING_DIM = 100
HIDDEN_DIM = 128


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


model = BiLSTM(VOCAB_SIZE, TAGSET_SIZE, EMBEDDING_DIM, HIDDEN_DIM).to(device)
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss(ignore_index=tag2idx["<PAD>"])

# Training loop
print("Training BiLSTM...")
model.train()
for epoch in range(5):
    total_loss = 0
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        optimizer.zero_grad()
        tag_scores = model(batch_x)
        loss = criterion(tag_scores.view(-1, TAGSET_SIZE), batch_y.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch + 1}/5, Loss: {total_loss / len(train_loader):.4f}")

# Evaluation
model.eval()
all_preds = []
all_labels = []

test_sentence_lengths = [len(s) for s in test_sentences]

with torch.no_grad():
    for batch_x, batch_y in test_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        tag_scores = model(batch_x)
        preds = torch.argmax(tag_scores, dim=2)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch_y.cpu().numpy())


# Convert to tag sequences for seqeval - use actual sentence lengths
def idx_to_tags(seq, idx2tag, length):
    return [idx2tag[i] for i in seq[:length] if i != tag2idx["<PAD>"]]


y_pred_bilstm = [
    idx_to_tags(p, idx2tag, test_sentence_lengths[i]) for i, p in enumerate(all_preds)
]
y_test_bilstm = [
    idx_to_tags(l, idx2tag, test_sentence_lengths[i]) for i, l in enumerate(all_labels)
]

print("\nBiLSTM Entity-level evaluation:")
print(seqeval_report(y_test_bilstm, y_pred_bilstm))

# Token accuracy
flat_test = [t for sent in y_test_bilstm for t in sent]
flat_pred = [t for sent in y_pred_bilstm for t in sent]
bilstm_token_acc = sum(p == g for p, g in zip(flat_pred, flat_test)) / len(flat_test)
print(f"BiLSTM Token accuracy: {bilstm_token_acc:.4f} | Baseline: {baseline_acc:.4f}")

bilstm_f1 = f1_score(y_test_bilstm, y_pred_bilstm)

# Save BiLSTM model
torch.save(model.state_dict(), "models/bilstm.pt")
# Save vocab and hyperparameters
vocab_data = {
    "word2idx": word2idx,
    "tag2idx": tag2idx,
    "idx2tag": idx2tag,
    "MAXLEN": MAXLEN,
    "VOCAB_SIZE": VOCAB_SIZE,
    "TAGSET_SIZE": TAGSET_SIZE,
    "EMBEDDING_DIM": EMBEDDING_DIM,
    "HIDDEN_DIM": HIDDEN_DIM,
}
with open("models/vocab.json", "w") as f:
    json.dump(vocab_data, f)
print("BiLSTM model saved to models/bilstm.pt")
print("Vocab and hyperparameters saved to models/vocab.json")

# =====================================================================
# MODEL 3: DistilBERT fine-tuning (on subset, only if GPU available)
# =====================================================================
print("\n" + "=" * 60)
print("MODEL 3: DistilBERT-base-cased (fine-tuning)")
print("=" * 60)

bert_skipped = False
bert_skip_reason = ""

if USE_FULL_DATA_FOR_NN and torch.cuda.is_available():
    try:
        # Use small subset for DistilBERT (still too slow on full data)
        BERT_TRAIN_SIZE = 5000
        BERT_TEST_SIZE = 1000

        bert_train_sents = train_sentences[:BERT_TRAIN_SIZE]
        bert_test_sents = test_sentences[:BERT_TEST_SIZE]

        print(
            f"Training DistilBERT on {BERT_TRAIN_SIZE} sentences, testing on {BERT_TEST_SIZE}"
        )

        # Prepare data for DistilBERT
        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-cased")

        # Label list (without <PAD>)
        label_list = [t for t in tags if t != "<PAD>"]
        label2id = {l: i for i, l in enumerate(label_list)}
        id2label = {i: l for i, l in enumerate(label_list)}

        def tokenize_and_align(sentences_list):
            """Tokenize sentences and align labels with subwords using is_split_into_words=True."""
            # Extract words and labels for each sentence
            words_list = [[w for w, _, _ in s] for s in sentences_list]
            labels_list = [[l for _, _, l in s] for s in sentences_list]

            # Tokenize with pre-split words
            tokenized = tokenizer(
                words_list,
                is_split_into_words=True,
                truncation=True,
                max_length=64,
                padding="max_length",
                return_tensors="pt",
            )

            # Align labels with tokens using word_ids
            aligned_labels = []
            for i, sent_labels in enumerate(labels_list):
                word_ids = tokenized.word_ids(batch_index=i)
                prev_word = None
                label_ids = []
                for word_id in word_ids:
                    if word_id is None:
                        # Special tokens (CLS, SEP, PAD)
                        label_ids.append(-100)
                    elif word_id != prev_word:
                        # First subword of a word
                        label_ids.append(
                            label2id.get(sent_labels[word_id], label2id["O"])
                        )
                    else:
                        # Subsequent subwords of the same word
                        label_ids.append(-100)
                    prev_word = word_id
                aligned_labels.append(label_ids)

            tokenized["labels"] = torch.tensor(aligned_labels)
            return tokenized

        print("Tokenizing training data...")
        train_encodings = tokenize_and_align(bert_train_sents)
        print("Tokenizing test data...")
        test_encodings = tokenize_and_align(bert_test_sents)

        class NERDataset(torch.utils.data.Dataset):
            def __init__(self, encodings):
                self.encodings = encodings

            def __getitem__(self, idx):
                return {key: val[idx] for key, val in self.encodings.items()}

            def __len__(self):
                return len(self.encodings["input_ids"])

        train_dataset_bert = NERDataset(train_encodings)
        test_dataset_bert = NERDataset(test_encodings)

        model_bert = AutoModelForTokenClassification.from_pretrained(
            "distilbert-base-cased",
            num_labels=len(label_list),
            id2label=id2label,
            label2id=label2id,
        ).to(device)

        # Data collator for token classification (handles padding)
        from transformers import DataCollatorForTokenClassification

        data_collator = DataCollatorForTokenClassification(
            tokenizer, pad_to_multiple_of=8
        )

        # TrainingArguments compatible with both old and new transformers versions
        training_args = TrainingArguments(
            output_dir="./bert_results",
            num_train_epochs=1,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=16,
            warmup_steps=100,
            weight_decay=0.01,
            logging_steps=50,
            eval_strategy="no",  # newer transformers uses eval_strategy
            save_strategy="no",
            remove_unused_columns=False,
            report_to="none",
            # logging_dir removed - deprecated in newer versions
        )

        # Compute metrics for seqeval
        def compute_metrics(p):
            preds, labels = p
            preds = np.argmax(preds, axis=2)

            true_predictions = []
            true_labels = []
            for pred, label in zip(preds, labels):
                pred_seq = []
                label_seq = []
                for p, l in zip(pred, label):
                    if l != -100:
                        pred_seq.append(id2label[int(p)])
                        label_seq.append(id2label[int(l)])
                true_predictions.append(pred_seq)
                true_labels.append(label_seq)

            results = {
                "precision": precision_score(true_labels, true_predictions),
                "recall": recall_score(true_labels, true_predictions),
                "f1": f1_score(true_labels, true_predictions),
            }
            return results

        # Version-robust Trainer initialization (processing_class vs tokenizer)
        try:
            trainer = Trainer(
                model=model_bert,
                args=training_args,
                train_dataset=train_dataset_bert,
                eval_dataset=test_dataset_bert,
                processing_class=tokenizer,  # New API (transformers >= 4.38)
                data_collator=data_collator,
                compute_metrics=compute_metrics,
            )
        except TypeError:
            # Fallback for older transformers versions
            trainer = Trainer(
                model=model_bert,
                args=training_args,
                train_dataset=train_dataset_bert,
                eval_dataset=test_dataset_bert,
                tokenizer=tokenizer,  # Old API
                data_collator=data_collator,
                compute_metrics=compute_metrics,
            )

        print("Training DistilBERT...")
        trainer.train()

        print("Evaluating DistilBERT...")
        predictions = trainer.predict(test_dataset_bert)
        preds = np.argmax(predictions.predictions, axis=2)

        # Convert predictions to tags (only for non -100 labels)
        y_pred_bert = []
        y_test_bert = []

        for i in range(len(preds)):
            pred_seq = []
            true_seq = []
            for j, (p, l) in enumerate(zip(preds[i], test_encodings["labels"][i])):
                if l != -100:
                    pred_seq.append(id2label[int(p)])
                    true_seq.append(id2label[int(l)])
            y_pred_bert.append(pred_seq)
            y_test_bert.append(true_seq)

        print("\nDistilBERT Entity-level evaluation:")
        print(seqeval_report(y_test_bert, y_pred_bert))

        flat_test_bert = [t for sent in y_test_bert for t in sent]
        flat_pred_bert = [t for sent in y_pred_bert for t in sent]
        bert_token_acc = sum(
            p == g for p, g in zip(flat_pred_bert, flat_test_bert)
        ) / len(flat_test_bert)
        bert_f1 = f1_score(y_test_bert, y_pred_bert)
        print(
            f"DistilBERT Token accuracy: {bert_token_acc:.4f} | Baseline: {baseline_acc:.4f}"
        )
        print(f"DistilBERT Entity F1: {bert_f1:.4f}")

        # Save DistilBERT model and tokenizer
        model_bert.save_pretrained("models/distilbert_ner")
        tokenizer.save_pretrained("models/distilbert_ner")
        print("DistilBERT model saved to models/distilbert_ner")
        print("DistilBERT tokenizer saved to models/distilbert_ner")

    except Exception as e:
        import traceback

        print(f"DistilBERT fine-tuning failed: {e}")
        traceback.print_exc()
        bert_skipped = True
        bert_skip_reason = f"Error: {e}"
        bert_token_acc = None
        bert_f1 = None
        y_pred_bert = []
        y_test_bert = []
else:
    if not torch.cuda.is_available():
        print("GPU not available, skipping DistilBERT fine-tuning.")
        bert_skip_reason = "No GPU available"
    else:
        print("USE_FULL_DATA_FOR_NN=False, skipping DistilBERT fine-tuning.")
        bert_skip_reason = "USE_FULL_DATA_FOR_NN=False"
    bert_skipped = True
    bert_token_acc = None
    bert_f1 = None
    y_pred_bert = []
    y_test_bert = []

# =====================================================================
# COMPARISON TABLE
# =====================================================================
print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

# Dynamic notes based on actual settings
bilstm_note = f"Full dataset ({len(train_sentences)} train)"

# Prepare comparison data with N/A handling
if bert_skipped:
    bert_token_str = f"N/A ({bert_skip_reason})"
    bert_f1_str = f"N/A ({bert_skip_reason})"
    bert_note = bert_skip_reason
else:
    bert_token_str = f"{bert_token_acc:.4f}"
    bert_f1_str = f"{bert_f1:.4f}"
    bert_note = "Subset (5K train, 1K test, 1 epoch)"

comparison = pd.DataFrame(
    {
        "Model": [
            "CRF (sklearn-crfsuite)",
            "BiLSTM (PyTorch)",
            "DistilBERT-base-cased (fine-tuned)",
        ],
        "Token Accuracy": [
            f"{crf_token_acc:.4f}",
            f"{bilstm_token_acc:.4f}",
            bert_token_str,
        ],
        "Entity-level Micro F1": [f"{crf_f1:.4f}", f"{bilstm_f1:.4f}", bert_f1_str],
        "Baseline Token Acc (all O)": [
            f"{baseline_acc:.4f}",
            f"{baseline_acc:.4f}",
            f"{baseline_acc:.4f}",
        ],
        "Note": ["Full dataset", bilstm_note, bert_note],
    }
)

print(comparison.to_string(index=False))
print(f"\nNOTE: BiLSTM was trained on {bilstm_note.lower()}.")

# Save comparison (with numeric values for CSV, N/A as strings)
comparison.to_csv("model_comparison.csv", index=False)

# =====================================================================
# VISUALIZATIONS
# =====================================================================
print("\n" + "=" * 60)
print("STEP 6: Visualizations")
print("=" * 60)

sns.set_style("whitegrid")
fig, axes = plt.subplots(3, 2, figsize=(16, 18))

# 1. Distribution of entity types
ax = axes[0, 0]
ent_counts = df[df["Tag"] != "O"]["Tag"].str[2:].value_counts()
ax.bar(ent_counts.index, ent_counts.values, color="#4c78a8")
ax.set_title("Distribution of Entity Types", fontsize=14)
ax.set_xlabel("Entity Type")
ax.set_ylabel("Count")
for i, v in enumerate(ent_counts.values):
    ax.text(i, v + 50, str(v), ha="center")

# 2. Sentence length distribution with MAXLEN line
ax = axes[0, 1]
ax.hist(lengths, bins=50, color="#72b7b2", edgecolor="white", alpha=0.8)
ax.axvline(
    MAXLEN,
    color="red",
    ls="--",
    linewidth=2,
    label=f"MAXLEN = {MAXLEN} (99th percentile)",
)
ax.set_title("Sentence Length Distribution", fontsize=14)
ax.set_xlabel("Sentence Length (tokens)")
ax.set_ylabel("Frequency")
ax.legend()

# 3. Token accuracy vs Entity-level F1
ax = axes[1, 0]
models = ["CRF", "BiLSTM", "DistilBERT"]
# Handle N/A for DistilBERT
if bert_skipped:
    token_accs = [crf_token_acc, bilstm_token_acc, None]
    entity_f1s = [crf_f1, bilstm_f1, None]
else:
    token_accs = [crf_token_acc, bilstm_token_acc, bert_token_acc]
    entity_f1s = [crf_f1, bilstm_f1, bert_f1]
baseline_arr = [baseline_acc] * 3

x = np.arange(len(models))
width = 0.25
ax.bar(x - width, baseline_arr, width, label="Baseline (all O)", color="#bab0ac")
ax.bar(
    x,
    [t if t is not None else 0 for t in token_accs],
    width,
    label="Token Accuracy",
    color="#4c78a8",
)
ax.bar(
    x + width,
    [e if e is not None else 0 for e in entity_f1s],
    width,
    label="Entity-level F1",
    color="#e45756",
)
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylim(0, 1.05)
ax.set_title("Token Accuracy vs Entity-level F1", fontsize=14)
ax.set_ylabel("Score")
ax.legend()
for i, (t, e) in enumerate(zip(token_accs, entity_f1s)):
    if t is not None:
        ax.text(i, t + 0.02, f"{t:.3f}", ha="center", fontsize=10)
        ax.text(i + width, e + 0.02, f"{e:.3f}", ha="center", fontsize=10)
    else:
        # DistilBERT skipped
        ax.text(i, 0.02, "N/A", ha="center", fontsize=10, color="gray")
        ax.text(i + width, 0.02, "N/A", ha="center", fontsize=10, color="gray")

# 4. F1 per entity type (for best model - CRF)
ax = axes[1, 1]
report_dict = seqeval_report(y_test_crf, y_pred_crf, output_dict=True)
entity_types = [
    k
    for k in report_dict.keys()
    if k not in ["micro avg", "macro avg", "weighted avg", "accuracy"]
]
f1_per_type = [report_dict[e]["f1-score"] for e in entity_types]

colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(entity_types)))
bars = ax.barh(entity_types, f1_per_type, color=colors)
ax.set_title("F1 per Entity Type (CRF)", fontsize=14)
ax.set_xlabel("F1 Score")
ax.set_xlim(0, 1.05)
for bar, v in zip(bars, f1_per_type):
    ax.text(v + 0.01, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center")

# 5. Confusion matrix of tags (CRF)
ax = axes[2, 0]
all_tags = sorted(set(flat_y_test + flat_y_pred))
cm = confusion_matrix(flat_y_test, flat_y_pred, labels=all_tags)
im = ax.imshow(cm, cmap="Blues", aspect="auto")
ax.set_xticks(range(len(all_tags)))
ax.set_yticks(range(len(all_tags)))
ax.set_xticklabels(all_tags, rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(all_tags, fontsize=8)
ax.set_title("Confusion Matrix (CRF)", fontsize=14)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
plt.colorbar(im, ax=ax)

# 6. Entity support
ax = axes[2, 1]
support = [report_dict[e]["support"] for e in entity_types]
ax.barh(entity_types, support, color="#f58518")
ax.set_title("Support (Number of Entities) per Type", fontsize=14)
ax.set_xlabel("Count")
for i, v in enumerate(support):
    ax.text(v + 10, i, str(v), va="center")

plt.tight_layout()
plt.savefig("ner_visualizations.png", dpi=150, bbox_inches="tight")
print("Visualizations saved to ner_visualizations.png")

# =====================================================================
# STEP 7: Inference function
# =====================================================================
print("\n" + "=" * 60)
print("STEP 7: Inference - tag_sentence function")
print("=" * 60)

nlp = spacy.load("en_core_web_sm")


def tag_sentence(text, model_type="crf"):
    """
    Tag a new sentence with NER labels.
    Uses spaCy for tokenization and POS tagging.
    """
    doc = nlp(text)
    tokens = [token.text for token in doc]
    pos_tags = [token.tag_ for token in doc]

    # Create sentence in our format
    sent = [(w, p, "O") for w, p in zip(tokens, pos_tags)]

    if model_type == "crf":
        # Use CRF
        features = sent_to_features(sent)
        pred = crf.predict_single(features)
    elif model_type == "bilstm":
        # Use BiLSTM (argmax on logits)
        word_ids = [word2idx.get(w, 1) for w, _, _ in sent]
        padded = pad(word_ids)
        tensor = torch.tensor([padded], dtype=torch.long).to(device)
        model.eval()
        with torch.no_grad():
            logits = model(tensor)
            pred_ids = torch.argmax(logits, dim=2)[0].cpu().numpy()
        pred = [idx2tag[i] for i in pred_ids[: len(sent)]]
    else:
        pred = ["O"] * len(sent)

    print(f"\nInput: {text}")
    print("Predictions:")
    for w, p in zip(tokens, pred):
        if p != "O":
            print(f"  {w} -> {p}")
        else:
            print(f"  {w}")

    return list(zip(tokens, pred))


# Test on 3 sentences
print("\n--- Testing tag_sentence (CRF) ---")
tag_sentence(
    "Barack Obama visited Cairo in May and met officials from the United Nations.",
    "crf",
)
tag_sentence("Mona works at Microsoft in London since January.", "crf")
tag_sentence(
    "The European Union summit in Brussels discussed climate change policies.", "crf"
)

# Also test with BiLSTM
print("\n--- Testing with BiLSTM ---")
tag_sentence("Barack Obama visited Cairo in May.", "bilstm")
tag_sentence("Google is based in Mountain View, California.", "bilstm")
tag_sentence("Shakespeare wrote Hamlet in the early 1600s.", "bilstm")

print("\n" + "=" * 60)
print("PIPELINE COMPLETE")
print("=" * 60)
print("Files generated:")
print("  - model_comparison.csv")
print("  - ner_visualizations.png")
print("  - requirements.txt")
print("  - models/crf.joblib")
print("  - models/bilstm.pt")
print("  - models/vocab.json")
if not bert_skipped:
    print("  - models/distilbert_ner/ (model + tokenizer)")
