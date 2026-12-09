from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sys
from pathlib import Path

import nltk
import pycrfsuite

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from features import Resources, token_features, to_crfsuite_items
import gazetteer

NLTK_DIR = ROOT / "nltk_data"
if str(NLTK_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(NLTK_DIR))

USE_EXTENDED_FEATURES = False  # set False only if serving the old model models/crf.crfsuite trained before features.py
USE_NAME_GAZETTEER = False  # post-processing on top of the model, see gazetteer.py; enable only if eval_crf.py --name-gazetteer shows an improvement
MAX_CHARS = 4000
ENGLISH_ONLY_ERROR = (
    "This model was trained on English text only and cannot analyze this input."
)
TIM_LEADING_PREPOSITIONS = {
    "since",
    "from",
    "until",
    "till",
    "between",
    "after",
    "before",
    "during",
}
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

_tagger = None
_resources = None
_name_lists = None


def get_model_path():
    candidates = [
        ROOT / "models" / "crf.crfsuite",
        Path.cwd() / "models" / "crf.crfsuite",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("Trained CRF model not found at models/crf.crfsuite")


def get_resources_path():
    candidates = [
        ROOT / "models" / "crf_resources.json",
        Path.cwd() / "models" / "crf_resources.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "models/crf_resources.json not found: retrain with train_crf.py"
    )


def load_resources():
    global _tagger, _resources
    if _tagger is None:
        tagger = pycrfsuite.Tagger()
        tagger.open(str(get_model_path()))
        resources = Resources.load(get_resources_path()) if USE_EXTENDED_FEATURES else None
        _tagger = tagger
        _resources = resources
    return _tagger


def tokenize_and_tag(text):
    tokens = nltk.word_tokenize(text)
    tagged = nltk.pos_tag(tokens)
    return [w for w, _ in tagged], [p for _, p in tagged]


def locate_token_offsets(text, tokens, cursor=0):
    offsets = []
    quote_variants = ['"', "“", "”", "„", "‟", "‘", "’", "`"]

    for token in tokens:
        start_char = text.find(token, cursor)
        source_token = token

        if start_char < 0 and token in {"``", "''"}:
            for quote in quote_variants:
                start_char = text.find(quote, cursor)
                if start_char >= 0:
                    source_token = quote
                    break

        if start_char < 0:
            raise ValueError(f"Could not locate token {token!r} in the input text.")

        end_char = start_char + len(source_token)
        offsets.append({"start_char": start_char, "end_char": end_char})
        cursor = end_char

    return offsets, cursor


def merge_bio_tags(tokens, tags, token_offsets, text, token_index_offset=0):
    entities = []
    current_entity = None
    attached_clitic_tokens = set()

    def finish_current_entity():
        nonlocal current_entity
        if not current_entity:
            return

        start_token = current_entity["start_token"]
        end_token = current_entity["end_token"]
        if current_entity["type"] == "TIM":
            while (
                start_token < end_token
                and tokens[start_token].casefold() in TIM_LEADING_PREPOSITIONS
            ):
                start_token += 1

        start_char = token_offsets[start_token]["start_char"]
        end_char = token_offsets[end_token]["end_char"]
        entity_text = text[start_char:end_char]
        entities.append(
            {
                "text": entity_text,
                "type": current_entity["type"],
                "start_token": token_index_offset + start_token,
                "end_token": token_index_offset + end_token,
                "start_char": start_char,
                "end_char": end_char,
            }
        )
        current_entity = None

    for i, (token, tag) in enumerate(zip(tokens, tags)):
        if i in attached_clitic_tokens:
            continue

        clitic_end_token = i
        is_clitic = token.casefold() in {"'s", "’s"}
        if (
            token in {"'", "’"}
            and i + 1 < len(tokens)
            and tokens[i + 1].casefold() == "s"
            and token_offsets[i + 1]["start_char"] == token_offsets[i]["end_char"]
        ):
            is_clitic = True
            clitic_end_token = i + 1
        if (
            is_clitic
            and current_entity
            and current_entity["end_token"] == i - 1
            and token_offsets[i]["start_char"]
            == token_offsets[i - 1]["end_char"]
        ):
            current_entity["end_token"] = clitic_end_token
            if clitic_end_token > i:
                attached_clitic_tokens.add(clitic_end_token)
            continue

        if tag == "O":
            finish_current_entity()
        elif tag.startswith("B-"):
            finish_current_entity()
            entity_type = TAG_TO_ENTITY.get(tag, tag[2:].upper())
            current_entity = {
                "type": entity_type,
                "start_token": i,
                "end_token": i,
            }
        elif tag.startswith("I-") and current_entity:
            entity_type = TAG_TO_ENTITY.get(tag, tag[2:].upper())
            if entity_type == current_entity["type"]:
                current_entity["end_token"] = i
            else:
                finish_current_entity()
                current_entity = {
                    "type": entity_type,
                    "start_token": i,
                    "end_token": i,
                }
        else:
            finish_current_entity()

    finish_current_entity()

    return entities


def predict_text(text):
    global _name_lists
    tagger = load_resources()
    resources = _resources
    sentences = nltk.sent_tokenize(text)
    if not sentences:
        return {"model": "CRF (sklearn-crfsuite)", "tokens": [], "entities": []}

    token_rows = []
    entities = []
    token_index_offset = 0
    search_cursor = 0

    for sentence in sentences:
        tokens, pos_tags = tokenize_and_tag(sentence)
        if not tokens:
            continue

        token_offsets, search_cursor = locate_token_offsets(text, tokens, search_cursor)
        sent = list(zip(tokens, pos_tags))
        features = [
            token_features(sent, i, resources, extended=USE_EXTENDED_FEATURES)
            for i in range(len(sent))
        ]
        pred_tags = list(tagger.tag(to_crfsuite_items(features)))
        if USE_NAME_GAZETTEER:
            if _name_lists is None:
                _name_lists = gazetteer.load_name_lists()
            pred_tags = gazetteer.apply_name_gazetteer(tokens, pred_tags, _name_lists)

        sentence_entities = merge_bio_tags(
            tokens,
            pred_tags,
            token_offsets,
            text,
            token_index_offset,
        )
        for entity in sentence_entities:
            local_start = entity["start_token"] - token_index_offset
            local_end = entity["end_token"] - token_index_offset
            for token_index in range(local_start, local_end + 1):
                prefix = "B" if token_index == local_start else "I"
                pred_tags[token_index] = f"{prefix}-{entity['type'].lower()}"

        token_rows.extend(
            {
                "token": word,
                "pos": pos,
                "tag": tag,
                "start_char": offsets["start_char"],
                "end_char": offsets["end_char"],
            }
            for word, pos, tag, offsets in zip(tokens, pos_tags, pred_tags, token_offsets)
        )
        entities.extend(sentence_entities)
        token_index_offset += len(tokens)

    return {
        "model": "CRF (sklearn-crfsuite)",
        "tokens": token_rows,
        "entities": entities,
    }


class handler(BaseHTTPRequestHandler):
    def _send_json(self, status_code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        try:
            load_resources()
            self._send_json(200, {"status": "ok", "model": "CRF (sklearn-crfsuite)"})
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})

    def do_POST(self):
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length) if content_length > 0 else b""
            data = json.loads(raw_body.decode("utf-8") or "{}")
        except Exception:
            self._send_json(400, {"error": "Invalid JSON payload."})
            return

        text = data.get("text")
        if not isinstance(text, str) or not text.strip():
            self._send_json(400, {"error": "Please enter non-empty text to analyze."})
            return

        if len(text) > MAX_CHARS:
            self._send_json(
                400, {"error": f"Input text exceeds the {MAX_CHARS:,}-character limit."}
            )
            return

        letter_count = sum(character.isalpha() for character in text)
        ascii_letter_count = sum(
            character in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
            for character in text
        )
        ascii_letter_ratio = ascii_letter_count / letter_count if letter_count else 0
        if ascii_letter_ratio < 0.7:
            self._send_json(400, {"error": ENGLISH_ONLY_ERROR})
            return

        try:
            result = predict_text(text)
            self._send_json(200, result)
        except Exception as exc:
            self._send_json(500, {"error": f"Prediction failed: {exc}"})


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8000), handler)
    print("NER API listening at http://127.0.0.1:8000")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
