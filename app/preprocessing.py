"""Shared text preparation used by BOTH the training notebooks and the FastAPI backend.

Keeping one implementation guarantees that a prediction request is prepared
exactly the same way as the training records were.

Design choices (documented in documentation/data_preparation):
* URLs, punctuation, numbers and capitalisation are KEPT here; they can be
  phishing indicators. Lower-casing is done later by the TF-IDF vectoriser
  (classical models) or the uncased BERT tokenizer.
* Long base64 / encoded blobs are removed - they are MIME encoding residue,
  not language.
* HTML tags are stripped (text content kept) and HTML entities decoded.
* Corpus-identity artefacts are masked: the Nazario honeypot owner's address
  (jose@monkey.org) and the word "enron" occur only in one class and would let a
  model "detect the source" instead of detecting phishing.
"""
from __future__ import annotations

import html
import re
from email.header import decode_header, make_header

_BASE64_BLOB = re.compile(r"\b[A-Za-z0-9+/=]{60,}\b")
_HTML_TAG = re.compile(r"<[^>]{1,500}>")
_WS = re.compile(r"[ \t\r\f\v]+")
_MANY_NL = re.compile(r"\n{3,}")

# Masks applied identically to training data and to new requests.
_MASKS = [
    (re.compile(r"\bjose(?:@|\s*@\s*)(?:login\.|mnl\.airtiger\.)?monkey\s*\.\s*org\b", re.I), "user@example.com"),
    (re.compile(r"\b(?:login\.)?monkey\s*\.\s*org\b", re.I), "example.com"),
    (re.compile(r"\bjose\b", re.I), "user"),
    (re.compile(r"\benron\b", re.I), "company"),
]


def decode_mime_header(value: str) -> str:
    """Decode RFC 2047 encoded subjects such as '=?utf-8?Q?Dear=20Client?='."""
    if not value or "=?" not in value:
        return value
    try:
        return str(make_header(decode_header(value)))
    except Exception:
        return value


def clean_text(value) -> str:
    if value is None:
        return ""
    text = str(value)
    if text.lower() == "nan":
        return ""
    text = decode_mime_header(text)
    if "<" in text and ">" in text and re.search(r"</?(html|body|div|p|br|td|table|span|a|font)\b", text, re.I):
        text = _HTML_TAG.sub(" ", text)
    text = html.unescape(text)
    text = _BASE64_BLOB.sub(" ", text)
    for pattern, repl in _MASKS:
        text = pattern.sub(repl, text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WS.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _MANY_NL.sub("\n\n", text)
    return text.strip()


def combine_subject_body(subject, body) -> str:
    """Single model input built from subject and body (same format everywhere)."""
    return f"Subject: {clean_text(subject)}\nBody: {clean_text(body)}"
