from http.server import BaseHTTPRequestHandler
import json
import os
import re
from pathlib import Path

import nltk
import pycrfsuite

ROOT = Path(__file__).resolve().parent.parent
NLTK_DIR = ROOT / "nltk_data"
if str(NLTK_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(NLTK_DIR))

MAX_CHARS = 4000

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


def get_model_path():
    candidates = [
        ROOT / "models" / "crf.crfsuite",
        Path.cwd() / "models" / "crf.crfsuite",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("Trained CRF model not found at models/crf.crfsuite")


def load_resources():
    global _tagger
    if _tagger is None:
        tagger = pycrfsuite.Tagger()
        tagger.open(str(get_model_path()))
        _tagger = tagger
    return _tagger


def tokenize_and_tag(text):
    tokens = nltk.word_tokenize(text)
    tagged = nltk.pos_tag(tokens)
    return [w for w, _ in tagged], [p for _, p in tagged]


def word_shape(w):
    s = re.sub("[A-Z]", "X", w)
    s = re.sub("[a-z]", "x", s)
    s = re.sub("[0-9]", "d", s)
    return re.sub(r"(.)\1+", r"\1\1", s)


def token_features(sent, i):
    word, pos = sent[i]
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
            w, p = sent[j]
            features[f"{name}_word"] = w.lower()
            features[f"{name}_pos"] = p
            features[f"{name}_istitle"] = w.istitle()
        else:
            features[f"{name}_word"] = "<EDGE>"
    return features


def sent_to_features(sent):
    return [token_features(sent, i) for i in range(len(sent))]


def to_crfsuite_items(features):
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


def merge_bio_tags(tokens, tags):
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


def predict_text(text):
    tagger = load_resources()
    tokens, pos_tags = tokenize_and_tag(text)
    if not tokens:
        return {"model": "CRF (sklearn-crfsuite)", "tokens": [], "entities": []}
    sent = list(zip(tokens, pos_tags))
    features = sent_to_features(sent)
    pred_tags = list(tagger.tag(to_crfsuite_items(features)))
    entities = merge_bio_tags(tokens, pred_tags)
    token_rows = [
        {"token": w, "pos": p, "tag": t} for w, p, t in zip(tokens, pos_tags, pred_tags)
    ]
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

        try:
            result = predict_text(text)
            self._send_json(200, result)
        except Exception as exc:
            self._send_json(500, {"error": f"Prediction failed: {exc}"})