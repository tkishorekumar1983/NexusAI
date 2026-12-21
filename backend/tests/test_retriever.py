import pytest

from app.rag.retriever import DocumentRetriever


@pytest.fixture
def retriever():
    return DocumentRetriever()


@pytest.fixture
def sample_chunks():
    return [
        {
            "chunk_id": "guide:0",
            "filename": "guide.txt",
            "text": "Enterprise AI knowledge management platform.",
        },
        {
            "chunk_id": "guide:1",
            "filename": "guide.txt",
            "text": "Document ingestion extracts text and creates chunks.",
        },
        {
            "chunk_id": "guide:2",
            "filename": "guide.txt",
            "text": "Knowledge retrieval finds relevant document content.",
        },
    ]


def test_search_returns_relevant_chunks(retriever, sample_chunks):
    results = retriever.search("knowledge retrieval", sample_chunks)

    assert results
    assert results[0]["chunk_id"] == "guide:2"
    assert results[0]["relevance_score"] > 0


def test_search_returns_empty_for_unmatched_query(retriever, sample_chunks):
    results = retriever.search("quantum spaceship", sample_chunks)

    assert results == []


def test_search_respects_top_k(retriever, sample_chunks):
    results = retriever.search("knowledge document", sample_chunks, top_k=1)

    assert len(results) == 1


def test_search_rejects_empty_query(retriever, sample_chunks):
    with pytest.raises(ValueError, match="non-empty"):
        retriever.search("   ", sample_chunks)


def test_search_rejects_invalid_top_k(retriever, sample_chunks):
    with pytest.raises(ValueError, match="top_k"):
        retriever.search("knowledge", sample_chunks, top_k=0)


def test_search_handles_empty_chunks(retriever):
    assert retriever.search("knowledge", []) == []
