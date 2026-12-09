"""
features.py - the single source of truth for CRF features.

Both train_crf.py, eval_crf.py and api/predict.py should import from here,
so training and serving can never drift apart (today the same feature code
is copied in four places).

A "sentence" here is a list of tuples whose first two items are
(word, pos_tag). Training sentences carry a third item (the gold label),
serving sentences do not. Only the first two items are used.

Two feature sets exist:
  * BASE features   - exactly the features in ner_pipeline.py / api/predict.py
  * EXTRA features  - the additions, each explained next to its code

Use extended=False to get the base set only (needed to evaluate the model
that is currently deployed).
"""

import json
import re
from collections import Counter

# --------------------------------------------------------------------------
# Constants for the extra features
# --------------------------------------------------------------------------

# Words that often end a company / organisation name. These are hard-coded
# seeds; build_resources() adds the ones it finds in the training data.
ORG_SUFFIX_SEEDS = {
    "inc", "inc.", "ltd", "ltd.", "corp", "corp.", "corporation",
    "company", "co.", "group", "llc", "plc", "bank", "university",
    "hospital", "institute", "association", "ministry", "agency",
    "council", "committee", "party", "army", "police", "airlines",
}

MONTHS = (
    r"(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|"
    r"Oct|Nov|Dec)"
)
DAYS = r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"

# Same idea as TIM_RE in NER_lec3_pipeline.ipynb: month, weekday or a year.
TIM_RE = re.compile(rf"\b(?:{MONTHS}|{DAYS}|(?:1[89]|20)\d{{2}})\b")

# A clock time such as 10:30 or 7.45
CLOCK_RE = re.compile(r"\d{1,2}[:.]\d{2}")

# Words that make a neighbouring number look like a date or time
# ("5 days", "10 am", "2 weeks"...).
TIME_WORDS = {
    "am", "pm", "a.m.", "p.m.", "o'clock", "day", "days", "week", "weeks",
    "month", "months", "year", "years", "hour", "hours", "minute",
    "minutes", "today", "yesterday", "tomorrow", "tonight", "morning",
    "evening", "afternoon", "night",
}

# Minimum number of times something must be seen in the training data
# before it goes in a gazetteer. Filters out annotation noise.
MIN_FIRST_NAME_COUNT = 2
MIN_ORG_SUFFIX_COUNT = 3


# --------------------------------------------------------------------------
# Training-data resources (gazetteer + vocabulary)
# --------------------------------------------------------------------------

class Resources:
    """Lists learned from the training data. Saved next to the model.

    first_names  - lower-cased first tokens of multi-word PER entities
    org_suffixes - lower-cased last tokens of multi-word ORG entities,
                   plus ORG_SUFFIX_SEEDS
    vocab        - every lower-cased word seen in training
    """

    def __init__(self, first_names=(), org_suffixes=(), vocab=()):
        self.first_names = set(first_names)
        self.org_suffixes = set(org_suffixes) | ORG_SUFFIX_SEEDS
        self.vocab = set(vocab)

    def save(self, path):
        data = {
            "first_names": sorted(self.first_names),
            "org_suffixes": sorted(self.org_suffixes),
            "vocab": sorted(self.vocab),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls(data["first_names"], data["org_suffixes"], data["vocab"])


def _entity_spans(labels, entity_type):
    """Return (start, end) token ranges of entities of one type.

    Labels look like B-per / I-per / O. end is exclusive.
    """
    spans = []
    start = None
    for i, label in enumerate(list(labels) + ["O"]):
        if start is not None and label != f"I-{entity_type}":
            spans.append((start, i))
            start = None
        if label == f"B-{entity_type}":
            start = i
    return spans


def build_resources(sentences):
    """Learn the gazetteer and vocabulary from labelled sentences.

    sentences: list of [(word, pos, label), ...]
    """
    first_name_counts = Counter()
    org_suffix_counts = Counter()
    vocab = set()

    for sent in sentences:
        words = [t[0] for t in sent]
        labels = [t[2] for t in sent]
        vocab.update(w.lower() for w in words)

        for start, end in _entity_spans(labels, "per"):
            if end - start >= 2:  # need at least first + last name
                first_name_counts[words[start].lower()] += 1

        for start, end in _entity_spans(labels, "org"):
            if end - start >= 2:  # need a name plus a suffix
                org_suffix_counts[words[end - 1].lower()] += 1

    first_names = [w for w, c in first_name_counts.items()
                   if c >= MIN_FIRST_NAME_COUNT]
    org_suffixes = [w for w, c in org_suffix_counts.items()
                    if c >= MIN_ORG_SUFFIX_COUNT]
    return Resources(first_names, org_suffixes, vocab)


# --------------------------------------------------------------------------
# BASE features (identical to ner_pipeline.py and api/predict.py)
# --------------------------------------------------------------------------

def word_shape(w):
    """'Cairo' -> 'Xxx', '2026' -> 'dd', 'NASA' -> 'XX'."""
    s = re.sub("[A-Z]", "X", w)
    s = re.sub("[a-z]", "x", s)
    s = re.sub("[0-9]", "d", s)
    return re.sub(r"(.)\1+", r"\1\1", s)


def base_features(sent, i):
    word, pos = sent[i][0], sent[i][1]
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
    for offset, name in [(-1, "prev"), (1, "next"), (-2, "prev2"), (2, "next2")]:
        j = i + offset
        if 0 <= j < len(sent):
            w, p = sent[j][0], sent[j][1]
            features[f"{name}_word"] = w.lower()
            features[f"{name}_pos"] = p
            features[f"{name}_istitle"] = w.istitle()
        else:
            features[f"{name}_word"] = "<EDGE>"
    return features


# --------------------------------------------------------------------------
# EXTRA features
# --------------------------------------------------------------------------

def char_ngrams(word, sizes=(3, 4)):
    """Character n-grams of a word, with < and > marking its edges.

    Why: a name the model has never seen ("Mona", "Toyota") still shares
    pieces with names it has seen ("Mon-", "-ota"). Word identity alone
    cannot do that.
    """
    padded = "<" + word.lower() + ">"
    grams = []
    for n in sizes:
        for k in range(len(padded) - n + 1):
            grams.append(padded[k:k + n])
    return grams


def date_time_cues(sent, i):
    """Regex cues for dates and times on the current word.

    Why: dates and times (TIM) follow patterns, not vocabulary. The notebook
    has this regex but ner_pipeline.py never used it.
    """
    word = sent[i][0]
    cues = {
        "is_tim_regex": bool(TIM_RE.fullmatch(word)),
        "is_clock": bool(CLOCK_RE.fullmatch(word)),
    }
    # A number followed by a time word: "10 am", "3 weeks"
    next_is_time_word = False
    if i + 1 < len(sent):
        next_is_time_word = sent[i + 1][0].lower() in TIME_WORDS
    cues["digit_before_time_word"] = word.isdigit() and next_is_time_word
    return cues


def extra_features(sent, i, resources):
    word = sent[i][0]
    features = {}

    # 1. Character n-grams for the current word (see char_ngrams).
    for gram in char_ngrams(word):
        features[f"c[{gram}]"] = True

    # 2. Same n-grams for the previous and next word, so the model can use
    #    "the word before me ends in -son" style hints.
    for offset, name in [(-1, "prev"), (1, "next")]:
        j = i + offset
        if 0 <= j < len(sent):
            for gram in char_ngrams(sent[j][0]):
                features[f"{name}_c[{gram}]"] = True

    # 3. Word shape of the neighbours, not only the current word.
    #    Why: "Xxx Xxx" around a word is a strong name signal.
    for offset, name in [(-1, "prev"), (1, "next")]:
        j = i + offset
        if 0 <= j < len(sent):
            features[f"{name}_shape"] = word_shape(sent[j][0])

    # 4. Dates and times.
    features.update(date_time_cues(sent, i))

    # 5. Gazetteer: is this word a known first name / company suffix?
    #    Also checked for the neighbours: a first name right before the
    #    current word, or a company suffix right after it.
    lower = word.lower()
    features["gaz_first_name"] = lower in resources.first_names
    features["gaz_org_suffix"] = lower in resources.org_suffixes
    if i > 0:
        prev_lower = sent[i - 1][0].lower()
        features["prev_gaz_first_name"] = prev_lower in resources.first_names
    if i + 1 < len(sent):
        next_lower = sent[i + 1][0].lower()
        features["next_gaz_org_suffix"] = next_lower in resources.org_suffixes

    # 6. Seen-in-training flag. Tells the model "I know this word" versus
    #    "this word is new to me", so it can lean on shape and n-grams for
    #    unknown words instead of guessing from frequency.
    features["in_vocab"] = lower in resources.vocab

    return features


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------

def token_features(sent, i, resources=None, extended=True):
    """All features for token i of sent.

    extended=False returns exactly the old feature set.
    """
    features = base_features(sent, i)
    if extended:
        if resources is None:
            resources = Resources()
        features.update(extra_features(sent, i, resources))
    return features


def sent_to_features(sent, resources=None, extended=True):
    return [token_features(sent, i, resources, extended)
            for i in range(len(sent))]


def to_crfsuite_items(features):
    """Convert feature dicts to the item format pycrfsuite expects.

    Moved here unchanged from api/predict.py. Training also uses it, so the
    model sees the same encoding in training and in serving:
      * True booleans become a feature with weight 1, False are dropped
      * numbers keep their value
      * strings become "name:value" features
    """
    items = []
    for token_feats in features:
        item = {}
        for key, value in token_feats.items():
            if isinstance(value, bool):
                if value:
                    item[key] = 1.0
            elif isinstance(value, (int, float)):
                item[key] = float(value)
            else:
                item[f"{key}:{value}"] = 1.0
        items.append(item)
    return items
