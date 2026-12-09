"""
Build data/first_names.txt (run once, offline; the app never runs this).

Sources:
  * NLTK "names" corpus (Mark Kantrowitz's names lists, public domain):
    about 7,900 English first names.
  * data/arabic_first_names.txt: common Arabic first names in Latin
    spelling, written by hand and kept in the repo.

The output is committed, so deployment needs no download.
Usage:  python scripts/build_first_names.py
"""

from pathlib import Path

import nltk

DATA = Path(__file__).resolve().parent.parent / "data"


def main():
    nltk.download("names", quiet=True)
    from nltk.corpus import names

    english = {n.lower() for n in names.words("male.txt") + names.words("female.txt")}
    arabic = set()
    with open(DATA / "arabic_first_names.txt", encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip().lower()
            if line:
                arabic.add(line)

    all_names = sorted(n for n in english | arabic if len(n) >= 3 and n.isalpha())
    with open(DATA / "first_names.txt", "w", encoding="utf-8") as f:
        f.write("# First names, lower case, one per line.\n")
        f.write("# Built by scripts/build_first_names.py from the NLTK names corpus\n")
        f.write("# plus data/arabic_first_names.txt. Do not edit by hand.\n")
        for name in all_names:
            f.write(name + "\n")
    print(f"{len(all_names)} names written ({len(english)} English, {len(arabic)} Arabic)")


if __name__ == "__main__":
    main()
