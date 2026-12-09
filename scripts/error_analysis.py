"""Inspect token and span errors on the serving-path test split."""

import argparse
from collections import Counter
from pathlib import Path
import sys

import pycrfsuite

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_crf import align_to_gold, build_text_and_spans, predict_sentence
from train_crf import load_sentences, split_sentences


def extract_spans(tags):
    spans = []
    start = None
    entity_type = None

    def close(end):
        if start is not None:
            spans.append((entity_type, start, end))

    for index, tag in enumerate(list(tags) + ["O"]):
        if tag.startswith("B-"):
            close(index)
            start, entity_type = index, tag[2:]
        elif tag.startswith("I-"):
            next_type = tag[2:]
            if entity_type != next_type:
                close(index)
                start, entity_type = index, next_type
        else:
            close(index)
            start, entity_type = None, None
    return spans


def overlap(gold, predicted):
    return max(0, min(gold[2], predicted[2]) - max(gold[1], predicted[1]))


def span_mistakes(gold_spans, predicted_spans):
    """Pair spans by greatest token overlap and return non-exact matches."""
    used_predicted = set()
    mistakes = []
    for gold in gold_spans:
        choices = [
            (overlap(gold, predicted), index, predicted)
            for index, predicted in enumerate(predicted_spans)
            if index not in used_predicted and overlap(gold, predicted) > 0
        ]
        if not choices:
            mistakes.append((gold, None))
            continue
        _, index, predicted = min(
            choices, key=lambda item: (-item[0], item[2][1], item[2][2], item[2][0])
        )
        used_predicted.add(index)
        if gold != predicted:
            mistakes.append((gold, predicted))
    for index, predicted in enumerate(predicted_spans):
        if index not in used_predicted:
            mistakes.append((None, predicted))
    return mistakes


def span_text(words, span):
    if span is None:
        return "NONE"
    entity_type, start, end = span
    return f'{entity_type.upper()} "{" ".join(words[start:end])}"'


def confusion_pairs(gold_spans, predicted_spans):
    pairs = Counter()
    used_predicted = set()
    for gold in gold_spans:
        choices = [
            (overlap(gold, predicted), index, predicted)
            for index, predicted in enumerate(predicted_spans)
            if index not in used_predicted and overlap(gold, predicted) > 0
        ]
        if not choices:
            pairs[(gold[0].upper(), "O")] += 1
            continue
        _, index, predicted = min(
            choices, key=lambda item: (-item[0], item[2][1], item[2][2], item[2][0])
        )
        used_predicted.add(index)
        if gold != predicted:
            pairs[(gold[0].upper(), predicted[0].upper())] += 1
    for index, predicted in enumerate(predicted_spans):
        if index not in used_predicted:
            pairs[("O", predicted[0].upper())] += 1
    return pairs


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/crf.crfsuite")
    parser.add_argument("--data", default="ner_dataset.csv")
    parser.add_argument("--limit", type=int, default=20,
                        help="maximum number of differing sentences to print")
    parser.add_argument("--confusions", action="store_true",
                        help="print the top 15 span-level confusion pairs")
    args = parser.parse_args()

    if not Path(args.model).exists():
        sys.exit(f"Model not found: {args.model}")
    tagger = pycrfsuite.Tagger()
    tagger.open(args.model)
    _, test = split_sentences(load_sentences(args.data))

    printed = 0
    confusions = Counter()
    for sentence_number, sentence in enumerate(test, start=1):
        words = [token[0] for token in sentence]
        gold = [token[2] for token in sentence]
        text, _ = build_text_and_spans(words)
        nltk_spans, nltk_tags = predict_sentence(words, tagger, None, False)
        predicted = align_to_gold(words, nltk_spans, nltk_tags)
        gold_spans = extract_spans(gold)
        predicted_spans = extract_spans(predicted)
        confusions.update(confusion_pairs(gold_spans, predicted_spans))

        if predicted == gold or printed >= args.limit:
            continue
        printed += 1
        print(f"Sentence {sentence_number}: {text}")
        print("  Token\tGold\tPredicted")
        for word, gold_tag, predicted_tag in zip(words, gold, predicted):
            print(f"  {word}\t{gold_tag}\t{predicted_tag}")
        mistakes = span_mistakes(gold_spans, predicted_spans)
        summary = "; ".join(
            f"gold {span_text(words, gold_span)} -> predicted {span_text(words, predicted_span)}"
            for gold_span, predicted_span in mistakes
        ) or "no span-level boundary or type change"
        print(f"  Span mistake: {summary}")

    print(f"Differing sentences printed: {printed} (limit {args.limit})")
    if args.confusions:
        print("Top 15 span-level confusion pairs (gold -> predicted):")
        for (gold_type, predicted_type), count in sorted(
            confusions.items(), key=lambda item: (-item[1], item[0])
        )[:15]:
            print(f"  {gold_type} -> {predicted_type}: {count}")


if __name__ == "__main__":
    main()
