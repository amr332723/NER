"""
eval_crf.py - evaluate a saved CRF through the SERVING path.

train_crf.py scores the model on the dataset's own tokens and POS tags.
The live API does not have those: it receives raw text, splits it with
nltk.sent_tokenize / nltk.word_tokenize and tags it with nltk.pos_tag.
This script does the same on the test sentences, so the score is what the
demo would actually achieve.

Steps per test sentence:
  1. join the gold words with single spaces -> raw text
  2. nltk.sent_tokenize, nltk.word_tokenize, nltk.pos_tag (as predict.py)
  3. features -> pycrfsuite tagger -> predicted tag per NLTK token
  4. map each GOLD token to the NLTK token that overlaps it most (by
     character position) and take that token's predicted tag
  5. score with seqeval against the gold tags

Usage:
    python eval_crf.py --model models/crf.crfsuite
    python eval_crf.py --model models/crf_old.crfsuite --baseline
    python eval_crf.py --model models/crf.crfsuite --baseline --name-gazetteer

Use --baseline for a model trained with the OLD features (no gazetteer
file is needed then). For a new model the gazetteer file
<model>_resources.json must sit next to it.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import nltk
import pycrfsuite
from seqeval.metrics import classification_report, f1_score

import gazetteer
import features as F
from train_crf import load_sentences, split_sentences, token_accuracy

# Use the nltk_data folder shipped with the repo, like api/predict.py does.
NLTK_DIR = Path(__file__).resolve().parent / "nltk_data"
if NLTK_DIR.exists() and str(NLTK_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(NLTK_DIR))

# NLTK rewrites double quotes, so they cannot be found in the raw text as is.
QUOTE_VARIANTS = {"``": '"', "''": '"'}


def build_text_and_spans(words):
    """Join words with spaces and remember each word's character span."""
    spans = []
    pos = 0
    for w in words:
        spans.append((pos, pos + len(w)))
        pos += len(w) + 1  # +1 for the space
    return " ".join(words), spans


def locate_tokens(text, tokens, cursor):
    """Find each NLTK token's (start, end) in text, scanning left to right.

    Returns (spans, new_cursor). A token that cannot be found gets None.
    """
    spans = []
    for tok in tokens:
        needle = QUOTE_VARIANTS.get(tok, tok)
        start = text.find(needle, cursor)
        if start == -1:
            spans.append(None)
            continue
        spans.append((start, start + len(needle)))
        cursor = start + len(needle)
    return spans, cursor


def overlap(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def predict_sentence(words, tagger, resources, extended, names=None):
    """Run the serving pipeline on one gold sentence.

    Returns (token_spans, predicted_tags) for the NLTK tokens.
    """
    text, _ = build_text_and_spans(words)
    all_spans = []
    all_tags = []
    cursor = 0
    for piece in nltk.sent_tokenize(text):
        tokens = nltk.word_tokenize(piece)
        if not tokens:
            continue
        pos_tags = [p for _, p in nltk.pos_tag(tokens)]
        sent = list(zip(tokens, pos_tags))
        feats = F.sent_to_features(sent, resources, extended)
        tags = list(tagger.tag(F.to_crfsuite_items(feats)))
        if names is not None:
            tags = gazetteer.apply_name_gazetteer(tokens, tags, names)
        spans, cursor = locate_tokens(text, tokens, cursor)
        all_spans.extend(spans)
        all_tags.extend(tags)
    return all_spans, all_tags


def align_to_gold(words, nltk_spans, nltk_tags):
    """Give every gold word the tag of the NLTK token that overlaps it most.

    If no NLTK token overlaps a gold word, it gets "O".
    """
    _, gold_spans = build_text_and_spans(words)
    aligned = []
    for g_span in gold_spans:
        best_tag, best_overlap = "O", 0
        for n_span, tag in zip(nltk_spans, nltk_tags):
            if n_span is None:
                continue
            o = overlap(g_span, n_span)
            if o > best_overlap:
                best_tag, best_overlap = tag, o
        aligned.append(best_tag)
    return aligned


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/crf.crfsuite")
    parser.add_argument("--baseline", action="store_true",
                        help="model was trained with the OLD features")
    parser.add_argument("--data", default="ner_dataset.csv")
    parser.add_argument("--limit", type=int, default=None,
                        help="only the first N test sentences (quick check)")
    parser.add_argument("--out", default=None, help="metrics json path")
    parser.add_argument("--name-gazetteer", action="store_true",
                        help="apply the first-name post-processing rules")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        sys.exit(f"Model not found: {args.model}")
    extended = not args.baseline

    resources = None
    if extended:
        res_path = args.model.replace(".crfsuite", "_resources.json")
        if not os.path.exists(res_path):
            sys.exit(f"Missing {res_path}. Use --baseline for an old-feature "
                     "model, or retrain with train_crf.py.")
        resources = F.Resources.load(res_path)

    names = gazetteer.load_name_lists() if args.name_gazetteer else None

    tagger = pycrfsuite.Tagger()
    tagger.open(args.model)

    _, test = split_sentences(load_sentences(args.data))
    if args.limit:
        test = test[:args.limit]

    y_true, y_pred = [], []
    upgrade_count = correct_upgrade_count = 0
    wrong_upgrades = []
    for n, sent in enumerate(test, start=1):
        words = [t[0] for t in sent]
        spans, tags = predict_sentence(words, tagger, resources, extended, names)
        aligned = align_to_gold(words, spans, tags)
        gold = [t[2] for t in sent]
        if names is not None:
            base_spans, base_tags = predict_sentence(words, tagger, resources, extended)
            base_aligned = align_to_gold(words, base_spans, base_tags)
            # Compare after alignment so upgrade counts use the scored gold-token sequence.
            for word, label, before, after in zip(words, gold, base_aligned, aligned):
                if before != after and after == "B-per":
                    upgrade_count += 1
                    if label in {"B-per", "I-per"}:
                        correct_upgrade_count += 1
                    elif len(wrong_upgrades) < 15:
                        wrong_upgrades.append((word, label))
        y_pred.append(aligned)
        y_true.append(gold)
        if n % 2000 == 0:
            print(f"  {n}/{len(test)} sentences")

    report = classification_report(y_true, y_pred, output_dict=True, digits=4)
    metrics = {
        "setting": "raw text -> NLTK tokens + NLTK POS (serving path)",
        "model": args.model,
        "feature_set": "extended" if extended else "baseline",
        "name_gazetteer": args.name_gazetteer,
        "test_sentences": len(test),
        "token_accuracy": token_accuracy(y_true, y_pred),
        "entity_micro_f1": f1_score(y_true, y_pred),
        "per_type": {
            k: {m: float(v) for m, v in vals.items()}
            for k, vals in report.items()
        },
    }
    suffix = "_gazetteer" if args.name_gazetteer else ""
    out = args.out or "metrics/serving_" + Path(args.model).stem + suffix + ".json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n" + classification_report(y_true, y_pred, digits=4))
    print(f"Token accuracy : {metrics['token_accuracy']:.4f}")
    print(f"Entity micro F1: {metrics['entity_micro_f1']:.4f}")
    if args.name_gazetteer:
        print(f"Tokens upgraded to B-per: {upgrade_count}")
        print(f"Correct upgrades (gold B-per/I-per): {correct_upgrade_count}")
        print("Wrong upgrades (word, gold label):")
        for word, label in wrong_upgrades:
            print(f"  {word}: {label}")
        if not wrong_upgrades:
            print("  none")
    print(f"Metrics saved to {out}")


if __name__ == "__main__":
    main()
