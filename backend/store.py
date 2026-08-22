"""In-memory document store with hybrid (BM25 + TF-IDF) indexes.

Search indexes always live in memory and are rebuilt on any mutation —
for portfolio scale (hundreds of chunks) a rebuild is milliseconds.
Raw documents/chunks are persisted through a pluggable backend:

- MongoBackend    : used when VERIRAG_MONGO_URI is set (e.g. MongoDB Atlas)
- JsonFileBackend : default — a single JSON file on disk

If Mongo is configured but unreachable at startup, the store falls back
to the JSON file so the app still boots.
"""
import json
import logging
import re
import threading
import uuid
from pathlib import Path
from typing import Optional, Protocol

from pydantic import BaseModel
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from backend.services.chunking import chunk_text

logger = logging.getLogger("verirag.store")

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


class PersistenceBackend(Protocol):
    name: str

    def load(self) -> Optional[dict]:
        """Return {"documents": [...], "chunks": [...]} or None if empty."""
        ...

    def save(self, payload: dict) -> None:
        ...


class JsonFileBackend:
    name = "json-file"

    def __init__(self, path: str):
        self._path = Path(path)

    def load(self) -> Optional[dict]:
        if not self._path.exists():
            return None
        return json.loads(self._path.read_text())

    def save(self, payload: dict) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(payload))


class MongoBackend:
    """Persists documents and chunks to MongoDB (local or Atlas).

    State is written as a full replace inside one transaction-free sweep —
    consistent with the store's rebuild-on-mutation design and trivially
    correct at portfolio scale.
    """

    name = "mongodb"

    def __init__(self, uri: str, db_name: str = "verirag"):
        from pymongo import MongoClient

        # Fail fast at startup instead of on the first query.
        self._client = MongoClient(uri, serverSelectionTimeoutMS=4000)
        self._client.admin.command("ping")
        db = self._client[db_name]
        self._documents = db["documents"]
        self._chunks = db["chunks"]

    def load(self) -> Optional[dict]:
        documents = list(self._documents.find({}, {"_id": 0}))
        chunks = list(self._chunks.find({}, {"_id": 0}).sort("seq", 1))
        for c in chunks:
            c.pop("seq", None)
        if not documents and not chunks:
            return None
        return {"documents": documents, "chunks": chunks}

    def save(self, payload: dict) -> None:
        self._documents.delete_many({})
        self._chunks.delete_many({})
        if payload["documents"]:
            self._documents.insert_many([dict(d) for d in payload["documents"]])
        if payload["chunks"]:
            # "seq" preserves the in-memory chunk order across restarts
            self._chunks.insert_many(
                [{**dict(c), "seq": i} for i, c in enumerate(payload["chunks"])]
            )


def build_backend(mongo_uri: str, mongo_db: str, json_path: str) -> PersistenceBackend:
    if mongo_uri:
        try:
            backend = MongoBackend(mongo_uri, mongo_db)
            logger.info("store persistence: MongoDB (db=%s)", mongo_db)
            return backend
        except Exception as exc:
            logger.warning("MongoDB unreachable (%s) — falling back to JSON file", exc)
    return JsonFileBackend(json_path)


class DocumentStore:
    def __init__(
        self,
        path: Optional[str] = None,
        chunk_size: int = 900,
        overlap: int = 150,
        backend: Optional[PersistenceBackend] = None,
    ):
        self._backend = backend or (JsonFileBackend(path) if path else None)
        self._chunk_size = chunk_size
        self._overlap = overlap
        self._lock = threading.RLock()
        self.documents: dict[str, Document] = {}
        self.chunks: list[Chunk] = []
        self._bm25: Optional[BM25Okapi] = None
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._chunk_matrix = None
        if self._backend:
            self._load()

    @property
    def storage(self) -> str:
        return self._backend.name if self._backend else "memory"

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
        if not self._backend:
            return
        payload = {
            "documents": [d.model_dump() for d in self.documents.values()],
            "chunks": [c.model_dump() for c in self.chunks],
        }
        self._backend.save(payload)

    def _load(self) -> None:
        payload = self._backend.load()
        if not payload:
            return
        self.documents = {d["id"]: Document(**d) for d in payload.get("documents", [])}
        self.chunks = [Chunk(**c) for c in payload.get("chunks", [])]
        self._rebuild()
