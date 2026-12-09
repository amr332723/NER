"""
gazetteer.py - first-name post-processing applied AFTER the CRF.

This is not part of the model and it is not trained. It is a small, explicit
rule layer on top of the model's predicted BIO tags, for one specific weakness:
a first name the model never saw in training (for example "Mona") is often
labelled as a place or organisation.

The rule, in full:
  A token is relabelled PER only if ALL of these hold.
  1. The model labelled it as a single-token entity of type geo, gpe, org
     or art. (Multi-word entities are never touched, and tokens the model
     labelled O or tim or anything else are never touched.)
  2. It is written in Title case, for example "Mona". "MONA" and "mona" are
     not upgraded.
  3. It has at least 3 letters.
  4. Its lower-case form is in data/first_names.txt.
  5. Its lower-case form is NOT in data/name_stoplist.txt, the list of names
     that are also well-known places (Jordan, Georgia, Austin, ...).

The names list comes from outside this project's test data, so using it does
not leak the test set. Whether the rule helps is measured with
`python eval_crf.py --model ... --name-gazetteer`; it is off by default.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAMES_PATH = ROOT / "data" / "first_names.txt"
STOPLIST_PATH = ROOT / "data" / "name_stoplist.txt"

# Entity types the model may have used for a name it did not know.
UPGRADABLE_TYPES = {"geo", "gpe", "org", "art"}
MIN_LENGTH = 3


def _read_word_list(path):
    """One word per line, '#' starts a comment, everything lower-cased."""
    words = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip().lower()
            if line:
                words.add(line)
    return frozenset(words)


def load_name_lists(names_path=NAMES_PATH, stoplist_path=STOPLIST_PATH):
    """Return the set of usable names: names minus the stoplist."""
    names = _read_word_list(names_path)
    stoplist = _read_word_list(stoplist_path)
    return names - stoplist


def is_single_token_entity(tags, i):
    """True if tags[i] is a B- tag that is not followed by an I- of its type."""
    tag = tags[i]
    if not tag.startswith("B-"):
        return False
    entity_type = tag[2:]
    has_continuation = i + 1 < len(tags) and tags[i + 1] == f"I-{entity_type}"
    return not has_continuation


def can_upgrade(token, tags, i, names):
    """Apply rules 1-5 to token i. See the module docstring."""
    if not is_single_token_entity(tags, i):
        return False
    if tags[i][2:] not in UPGRADABLE_TYPES:
        return False
    if len(token) < MIN_LENGTH or not token.istitle():
        return False
    return token.lower() in names


def apply_name_gazetteer(tokens, tags, names):
    """Return a new tag list with eligible tokens relabelled B-per.

    tokens and tags must have the same length. The input list is not changed.
    """
    new_tags = list(tags)
    for i, token in enumerate(tokens):
        if can_upgrade(token, tags, i, names):
            new_tags[i] = "B-per"
    return new_tags
