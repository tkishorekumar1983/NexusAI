
from app.rag.chunker import DocumentChunker


def test_short_document_produces_one_chunk():
    chunker = DocumentChunker(chunk_size=100, overlap=10)

    chunks = chunker.chunk({
        "filename": "short.txt",
        "text": "A short enterprise AI document."
    })

    assert len(chunks) == 1
    assert chunks[0]["filename"] == "short.txt"


def test_long_document_produces_multiple_chunks():
    chunker = DocumentChunker(chunk_size=100, overlap=20)

    chunks = chunker.chunk({
        "filename": "long.txt",
        "text": "Enterprise AI architecture " * 30
    })

    assert len(chunks) > 1


def test_chunk_overlap_is_preserved():
    chunker = DocumentChunker(chunk_size=100, overlap=20)

    source_text = " ".join(
        f"word{i}" for i in range(100)
    )

    chunks = chunker.chunk({
        "filename": "overlap.txt",
        "text": source_text
    })

    assert len(chunks) > 1

    first = chunks[0]
    second = chunks[1]

    assert second["start_char"] < first["end_char"]


def test_chunk_metadata_is_preserved():
    chunker = DocumentChunker(chunk_size=100, overlap=10)

    chunks = chunker.chunk({
        "filename": "metadata.md",
        "text": "Enterprise knowledge retrieval. " * 20
    })

    assert chunks[0]["chunk_id"] == "metadata.md:0"
    assert chunks[0]["chunk_index"] == 0
    assert chunks[0]["start_char"] == 0
    assert chunks[0]["end_char"] > 0


def test_invalid_chunker_settings():
    import pytest

    with pytest.raises(ValueError):
        DocumentChunker(chunk_size=0)

    with pytest.raises(ValueError):
        DocumentChunker(chunk_size=100, overlap=100)

    with pytest.raises(ValueError):
        DocumentChunker(chunk_size=100, overlap=-1)


def test_empty_document_is_rejected():
    import pytest

    chunker = DocumentChunker()

    with pytest.raises(ValueError):
        chunker.chunk({
            "filename": "empty.txt",
            "text": ""
        })
