from backend.services.chunking import chunk_text, split_sentences


def test_split_sentences_basic():
    text = "First sentence. Second one! Is this third? Yes."
    assert split_sentences(text) == ["First sentence.", "Second one!", "Is this third?", "Yes."]


def test_chunk_respects_size():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(20))
    chunks = chunk_text(text, chunk_size=500, overlap=100)
    assert len(chunks) > 1
    # allow slack for the overlap prefix joined with a unit
    assert all(len(c) <= 500 + 100 + 2 for c in chunks)


def test_all_content_is_preserved():
    paragraphs = [f"Unique paragraph token UPT{i}." for i in range(30)]
    chunks = chunk_text("\n\n".join(paragraphs), chunk_size=200, overlap=40)
    joined = " ".join(chunks)
    for i in range(30):
        assert f"UPT{i}" in joined


def test_oversized_paragraph_is_split():
    text = "word " * 1000  # single huge paragraph, no sentence breaks
    chunks = chunk_text(text, chunk_size=300, overlap=50)
    assert len(chunks) > 1
