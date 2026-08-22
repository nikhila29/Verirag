import json

import pytest
from fastapi.testclient import TestClient

from backend.main import app

SAMPLE_TEXT = (
    "Reciprocal Rank Fusion merges ranked lists by scoring each document with "
    "the sum of 1/(k + rank) across retrievers. It is robust because it ignores "
    "incompatible score scales.\n\n"
    "Hybrid retrieval combines lexical BM25 search with dense vector search. "
    "BM25 excels at exact keyword matches; dense retrieval captures paraphrases."
)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIRAG_STORE_PATH", str(tmp_path / "store.json"))
    monkeypatch.setenv("VERIRAG_OLLAMA_ENABLED", "0")  # deterministic extractive mode
    monkeypatch.setenv("VERIRAG_MONGO_URI", "")  # tests never touch a real DB
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    from backend.config import get_settings

    get_settings.cache_clear()
    with TestClient(app) as c:
        yield c
    get_settings.cache_clear()


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["mode"] == "extractive"


def test_document_lifecycle(client):
    resp = client.post("/documents/text", json={"name": "rag.md", "text": SAMPLE_TEXT})
    assert resp.status_code == 201
    doc = resp.json()
    assert doc["num_chunks"] >= 1

    docs = client.get("/documents").json()
    assert any(d["id"] == doc["id"] for d in docs)

    assert client.delete(f"/documents/{doc['id']}").status_code == 204
    assert client.delete(f"/documents/{doc['id']}").status_code == 404


def test_query_returns_grounded_answer_with_citations(client):
    client.post("/documents/text", json={"name": "rag.md", "text": SAMPLE_TEXT})
    resp = client.post("/query", json={"question": "How does Reciprocal Rank Fusion score documents?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["gated"] is False
    assert body["mode"] == "extractive"
    assert "[1]" in body["answer"] or "[2]" in body["answer"]
    assert body["sources"]
    assert body["evaluation"]["verdict"] in ("grounded", "partially_grounded")
    assert body["timings"]["total_ms"] > 0


def test_off_topic_query_is_gated(client):
    client.post("/documents/text", json={"name": "rag.md", "text": SAMPLE_TEXT})
    resp = client.post("/query", json={"question": "zzqx flurbification of martian basalt"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["gated"] is True
    assert body["evaluation"]["verdict"] == "refused"


def test_query_on_empty_store_is_gated(client):
    resp = client.post("/query", json={"question": "anything at all?"})
    assert resp.status_code == 200
    assert resp.json()["gated"] is True


def test_streaming_query_emits_sse_events(client):
    client.post("/documents/text", json={"name": "rag.md", "text": SAMPLE_TEXT})
    events = []
    with client.stream(
        "POST", "/query/stream", json={"question": "What does BM25 excel at?"}
    ) as resp:
        assert resp.status_code == 200
        event = None
        for line in resp.iter_lines():
            line = line.strip()
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and event:
                events.append((event, json.loads(line.split(":", 1)[1].strip())))

    kinds = [e for e, _ in events]
    assert kinds[0] == "sources"
    assert "token" in kinds
    assert kinds[-1] == "done"
    done = events[-1][1]
    assert done["evaluation"]["verdict"] in ("grounded", "partially_grounded", "ungrounded")


def test_metrics_accumulate(client):
    client.post("/documents/text", json={"name": "rag.md", "text": SAMPLE_TEXT})
    client.post("/query", json={"question": "How does hybrid retrieval work?"})
    metrics = client.get("/metrics").json()
    assert metrics["total_queries"] >= 1
    assert metrics["recent"]
