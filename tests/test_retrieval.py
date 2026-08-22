import pytest

from backend.services.retrieval import hybrid_search, retrieval_confidence
from backend.store import DocumentStore


@pytest.fixture
def store():
    s = DocumentStore(path=None)
    s.add_document(
        "python.md",
        "Python is a dynamically typed programming language. "
        "It is widely used for machine learning, data science, and web backends. "
        "FastAPI is a modern Python web framework built on type hints.",
    )
    s.add_document(
        "coffee.md",
        "Espresso is brewed by forcing hot water through finely ground coffee. "
        "A cappuccino combines espresso with steamed milk and foam. "
        "Arabica beans are prized for their smooth flavor.",
    )
    return s


def test_relevant_document_ranks_first(store):
    results = hybrid_search(store, "What web framework uses Python type hints?", top_k=2)
    assert results
    assert results[0].chunk.doc_name == "python.md"


def test_off_topic_query_has_low_confidence(store):
    on_topic = hybrid_search(store, "espresso steamed milk cappuccino", top_k=2)
    off_topic = hybrid_search(store, "quantum entanglement in superconductors", top_k=2)
    assert retrieval_confidence(on_topic) > retrieval_confidence(off_topic)


def test_empty_store_returns_nothing():
    empty = DocumentStore(path=None)
    assert hybrid_search(empty, "anything", top_k=3) == []
    assert retrieval_confidence([]) == 0.0


def test_fused_scores_are_descending(store):
    results = hybrid_search(store, "coffee espresso", top_k=4)
    scores = [r.fused_score for r in results]
    assert scores == sorted(scores, reverse=True)
