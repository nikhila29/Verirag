"""Paragraph-aware text chunking with sliding-window overlap."""
import re

_PARA_SPLIT = re.compile(r"\n\s*\n")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def split_sentences(text: str) -> list[str]:
    """Lightweight sentence splitter (good enough for scoring, no model download)."""
    sentences = [s.strip() for s in _SENT_SPLIT.split(text.strip()) if s.strip()]
    return sentences


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    """Split text into ~chunk_size character chunks.

    Paragraph boundaries are preferred; oversized paragraphs fall back to
    sentence packing. Consecutive chunks share `overlap` characters of context
    so answers spanning a boundary stay retrievable.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    overlap = max(0, min(overlap, chunk_size // 2))

    paragraphs = [p.strip() for p in _PARA_SPLIT.split(text) if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        if len(para) <= chunk_size:
            units.append(para)
        else:
            units.extend(_pack(split_sentences(para) or [para], chunk_size))

    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}" if current else unit
        if len(candidate) <= chunk_size or not current:
            current = candidate
        else:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = f"{tail}\n\n{unit}".strip() if tail else unit
    if current:
        chunks.append(current)
    return chunks


def _pack(sentences: list[str], chunk_size: int) -> list[str]:
    """Pack sentences into chunks no larger than chunk_size (hard-split monsters)."""
    packed: list[str] = []
    current = ""
    for sent in sentences:
        while len(sent) > chunk_size:
            packed.append(sent[:chunk_size])
            sent = sent[chunk_size:]
        candidate = f"{current} {sent}".strip()
        if len(candidate) <= chunk_size or not current:
            current = candidate
        else:
            packed.append(current)
            current = sent
    if current:
        packed.append(current)
    return packed
