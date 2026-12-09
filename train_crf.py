"""
train_crf.py - retrain the CRF and save the model plus metrics.

Uses the SAME data handling as ner_pipeline.py so results are comparable:
  * ner_dataset.csv read with latin1, sentences grouped in file order
  * 80/20 split at sentence level, random_state=42
  * same CRF settings (lbfgs, c1=0.1, c2=0.1, 100 iterations,
    all_possible_transitions=True)
  * same entity-level metric (seqeval, default mode)

Usage:
    python train_crf.py                  # new features -> models/crf.crfsuite
    python train_crf.py --baseline       # OLD features, for a fair comparison
    python train_crf.py --out models/x.crfsuite --metrics metrics/x.json

IMPORTANT: this metric uses the dataset's own tokens and POS tags. The API
uses NLTK tokens and POS tags. For the number that matches the live demo,
also run eval_crf.py.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import sklearn_crfsuite
from seqeval.metrics import classification_report, f1_score
from sklearn.model_selection import KFold, train_test_split

import features as F

DATASET = "ner_dataset.csv"
DATASET_HELP = (
    f"{DATASET} not found in the current folder.\n"
    "It is gitignored, so it is not in the repo. It is the Kaggle dataset\n"
    "'Annotated Corpus for Named Entity Recognition' (GMB corpus), the file\n"
    "with columns Sentence #, Word, POS, Tag. Download it, put it in the\n"
    "repo root, and run this script from there."
)


def load_sentences(path=DATASET):
    """Read the CSV into a list of sentences: [(word, pos, tag), ...]."""
    if not os.path.exists(path):
        sys.exit(DATASET_HELP)
    df = pd.read_csv(path, encoding="latin1")
    df["Sentence #"] = df["Sentence #"].ffill()
    df["Word"] = df["Word"].fillna("<NA>").astype(str)
    return (
        df.groupby("Sentence #", sort=False)
        .apply(lambda g: list(zip(g["Word"], g["POS"], g["Tag"])))
        .tolist()
    )


def split_sentences(sentences):
    """The project's split: 80/20 over sentence indices, random_state=42."""
    tr_idx, te_idx = train_test_split(
        np.arange(len(sentences)), test_size=0.2, random_state=42
    )
    train = [sentences[i] for i in tr_idx]
    test = [sentences[i] for i in te_idx]
    return train, test


def labels_of(sent):
    return [t[2] for t in sent]


def featurize_train(train, extended, n_folds=5):
    """Feature dicts for the training sentences.

    Subtle point: the gazetteer and vocabulary come from the training data.
    If a sentence's own words were in its own gazetteer, the feature would
    be right 100% of the time in training and the CRF would over-trust it.
    So each training sentence is featurized with lists built from the OTHER
    folds only. That matches what happens at test time, where the lists
    never contain the test sentence.
    """
    if not extended:
        return [F.to_crfsuite_items(F.sent_to_features(s, None, False))
                for s in train]

    X = [None] * len(train)
    folds = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    for fit_idx, held_idx in folds.split(np.arange(len(train))):
        res = F.build_resources([train[i] for i in fit_idx])
        for i in held_idx:
            X[i] = F.to_crfsuite_items(F.sent_to_features(train[i], res, True))
    return X


def featurize_eval(sentences, resources, extended):
    return [F.to_crfsuite_items(F.sent_to_features(s, resources, extended))
            for s in sentences]


def token_accuracy(y_true, y_pred):
    flat_true = [t for seq in y_true for t in seq]
    flat_pred = [t for seq in y_pred for t in seq]
    correct = sum(p == g for p, g in zip(flat_pred, flat_true))
    return correct / len(flat_true)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true",
                        help="use the old feature set only")
    parser.add_argument("--out", default=None, help="model path")
    parser.add_argument("--metrics", default=None, help="metrics json path")
    parser.add_argument("--data", default=DATASET)
    args = parser.parse_args()

    extended = not args.baseline
    out = args.out or ("models/crf_baseline.crfsuite" if args.baseline
                       else "models/crf.crfsuite")
    metrics_path = args.metrics or ("metrics/crf_baseline.json" if args.baseline
                                    else "metrics/crf.json")
    resources_path = out.replace(".crfsuite", "_resources.json")

    print("Loading data...")
    sentences = load_sentences(args.data)
    train, test = split_sentences(sentences)
    print(f"Sentences: {len(sentences)} | train {len(train)} | test {len(test)}")
    print(f"Feature set: {'EXTENDED' if extended else 'BASELINE (old)'}")

    print("Building features...")
    X_train = featurize_train(train, extended)
    y_train = [labels_of(s) for s in train]

    # Final lists for the test set and for serving: built from ALL train data.
    resources = F.build_resources(train) if extended else F.Resources()
    X_test = featurize_eval(test, resources, extended)
    y_test = [labels_of(s) for s in test]

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(metrics_path) or ".", exist_ok=True)

    crf = sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=0.1,
        c2=0.1,
        max_iterations=100,
        all_possible_transitions=True,
        model_filename=out,  # sklearn-crfsuite writes the file pycrfsuite reads
        verbose=False,
    )

    print("Training CRF (this is the slow part)...")
    start = time.time()
    crf.fit(X_train, y_train)
    minutes = (time.time() - start) / 60
    print(f"Training took {minutes:.1f} min. Model saved to {out}")

    if extended:
        resources.save(resources_path)
        print(f"Gazetteer/vocab saved to {resources_path}")

    # Newer sklearn-crfsuite versions may return arrays; seqeval needs lists of str.
    y_pred = [[str(t) for t in seq] for seq in crf.predict(X_test)]
    report = classification_report(y_test, y_pred, output_dict=True, digits=4)
    metrics = {
        "setting": "gold GMB tokens and POS tags (training path)",
        "feature_set": "extended" if extended else "baseline",
        "split": "80/20 sentence level, random_state=42",
        "train_sentences": len(train),
        "test_sentences": len(test),
        "token_accuracy": token_accuracy(y_test, y_pred),
        "entity_micro_f1": f1_score(y_test, y_pred),
        "per_type": {
            k: {m: float(v) for m, v in vals.items()}
            for k, vals in report.items()
        },
        "train_minutes": round(minutes, 1),
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n" + classification_report(y_test, y_pred, digits=4))
    print(f"Token accuracy : {metrics['token_accuracy']:.4f}")
    print(f"Entity micro F1: {metrics['entity_micro_f1']:.4f}")
    print(f"Metrics saved to {metrics_path}")
    print("Now run eval_crf.py: that number matches what the live API does.")


if __name__ == "__main__":
    main()
