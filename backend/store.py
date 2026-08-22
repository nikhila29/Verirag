"""In-memory document store with hybrid (BM25 + TF-IDF) indexes.

The store persists raw documents/chunks to a JSON file and rebuilds both
indexes on any mutation. For portfolio scale (hundreds of chunks) a full
rebuild is milliseconds; swapping in a real vector DB (Qdrant/pgvector)
only requires reimplementing this class.
"""
import json
import re
import threading
import uuid
from pathlib import Path
from typing import Optional

from pydantic import BaseModel
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from backend.services.chunking import chunk_text

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class Chunk(BaseModel):
    id: str
    doc_id: str
    doc_name: str
    position: int
    text: str


class Document(BaseModel):
    id: str
    name: str
    num_chars: int
    num_chunks: int


class DocumentStore:
    def __init__(self, path: Optional[str] = None, chunk_size: int = 900, overlap: int = 150):
        self._path = Path(path) if path else None
        self._chunk_size = chunk_size
        self._overlap = overlap
        self._lock = threading.RLock()
        self.documents: dict[str, Document] = {}
        self.chunks: list[Chunk] = []
        self._bm25: Optional[BM25Okapi] = None
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._chunk_matrix = None
        if self._path and self._path.exists():
            self._load()

    # ------------------------------------------------------------- mutation
    def add_document(self, name: str, text: str) -> Document:
        with self._lock:
            doc_id = uuid.uuid4().hex[:12]
            pieces = chunk_text(text, self._chunk_size, self._overlap)
            if not pieces:
                raise ValueError("document produced no chunks")
            doc = Document(id=doc_id, name=name, num_chars=len(text), num_chunks=len(pieces))
            self.documents[doc_id] = doc
            for i, piece in enumerate(pieces):
                self.chunks.append(
                    Chunk(id=f"{doc_id}-{i}", doc_id=doc_id, doc_name=name, position=i, text=piece)
                )
            self._rebuild()
            self._save()
            return doc

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            if doc_id not in self.documents:
                return False
            del self.documents[doc_id]
            self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
            self._rebuild()
            self._save()
            return True

    def clear(self) -> None:
        with self._lock:
            self.documents.clear()
            self.chunks.clear()
            self._rebuild()
            self._save()

    # -------------------------------------------------------------- queries
    @property
    def bm25(self) -> Optional[BM25Okapi]:
        return self._bm25

    @property
    def vectorizer(self) -> Optional[TfidfVectorizer]:
        return self._vectorizer

    @property
    def chunk_matrix(self):
        return self._chunk_matrix

    # ------------------------------------------------------------ internals
    def _rebuild(self) -> None:
        if not self.chunks:
            self._bm25 = None
            self._vectorizer = None
            self._chunk_matrix = None
            return
        corpus_tokens = [tokenize(c.text) for c in self.chunks]
        # BM25Okapi rejects an all-empty corpus; guard pathological input.
        if any(corpus_tokens):
            self._bm25 = BM25Okapi(corpus_tokens)
        else:
            self._bm25 = None
        self._vectorizer = TfidfVectorizer(
            lowercase=True, stop_words="english", ngram_range=(1, 2), sublinear_tf=True
        )
        try:
            self._chunk_matrix = self._vectorizer.fit_transform([c.text for c in self.chunks])
        except ValueError:  # e.g. stop-words-only corpus
            self._vectorizer = None
            self._chunk_matrix = None

    def _save(self) -> None:
        if not self._path:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "documents": [d.model_dump() for d in self.documents.values()],
            "chunks": [c.model_dump() for c in self.chunks],
        }
        self._path.write_text(json.dumps(payload))

    def _load(self) -> None:
        payload = json.loads(self._path.read_text())
        self.documents = {d["id"]: Document(**d) for d in payload.get("documents", [])}
        self.chunks = [Chunk(**c) for c in payload.get("chunks", [])]
        self._rebuild()
