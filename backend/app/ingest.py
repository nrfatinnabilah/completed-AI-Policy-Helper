import os
import re
import time
import json
import uuid
import hashlib
import numpy as np

from typing import List, Dict, Tuple

from qdrant_client import QdrantClient, models as qm
from qdrant_client.models import Filter, FieldCondition, MatchValue
from .settings import settings

def _split_sentences(text: str) -> List[str]:
    """
    Lightweight sentence splitter to avoid relying on nltk.download("punkt").
    Splits on sentence-ending punctuation followed by whitespace.
    """
    text = text.strip()
    if not text:
        return []
    # keep punctuation as part of sentence
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return sentences

def _read_text_file(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def _md_sections(text: str) -> List[Tuple[str, str]]:
    parts = re.split(r"\n(?=#+\s)", text)
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        lines = p.splitlines()
        title = (
            lines[0].lstrip("# ").strip()
            if lines and lines[0].startswith("#")
            else "Body"
        )
        out.append((title, p))
    return out or [("Body", text)]

def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    sentences = _split_sentences(text)
    chunks = []
    curr = []
    curr_len = 0

    for s in sentences:
        words = s.split()
        s_len = len(words)

        if curr_len + s_len > chunk_size:
            if curr:
                chunks.append(" ".join(curr))

                if overlap > 0:
                    curr = curr[-overlap:]
                else:
                    curr = []

                curr_len = sum(len(x.split()) for x in curr)

        curr.append(s)
        curr_len += s_len

    if curr:
        chunks.append(" ".join(curr))

    return chunks



def load_documents(data_dir: str) -> List[Dict]:
    docs = []
    for fname in sorted(os.listdir(data_dir)):
        if not fname.lower().endswith((".md", ".txt")):
            continue
        path = os.path.join(data_dir, fname)
        text = _read_text_file(path)
        for section, body in _md_sections(text):
            docs.append({
                "title": fname,
                "section": section,
                "text": body
            })
    return docs


def doc_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
