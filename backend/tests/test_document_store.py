import pytest

from app.rag.document_store import DocumentStore


@pytest.fixture
def store():
    return DocumentStore()


@pytest.fixture
def sample_data():
    metadata = {
        "filename": "guide.txt",
        "file_type": "txt",
        "chunk_count": 2,
    }

    chunks = [
        {
            "chunk_id": "guide.txt:0",
            "text": "Enterprise AI platform overview.",
        },
        {
            "chunk_id": "guide.txt:1",
            "text": "Knowledge retrieval and automation.",
        },
    ]

    return metadata, chunks


def test_add_document(store, sample_data):
    metadata, chunks = sample_data

    result = store.add_document("hash123", metadata, chunks)

    assert result["document_hash"] == "hash123"
    assert result["chunk_count"] == 2


def test_get_all_chunks(store, sample_data):
    metadata, chunks = sample_data

    store.add_document("hash123", metadata, chunks)

    results = store.get_all_chunks()

    assert len(results) == 2
    assert results[0]["chunk_id"] == "guide.txt:0"


def test_get_document(store, sample_data):
    metadata, chunks = sample_data

    store.add_document("hash123", metadata, chunks)

    result = store.get_document("hash123")

    assert result is not None
    assert result["metadata"]["filename"] == "guide.txt"
    assert len(result["chunks"]) == 2


def test_get_missing_document_returns_none(store):
    assert store.get_document("missing") is None


def test_clear_store(store, sample_data):
    metadata, chunks = sample_data

    store.add_document("hash123", metadata, chunks)
    store.clear()

    assert store.get_all_chunks() == []
    assert store.get_document("hash123") is None


def test_add_document_requires_hash(store, sample_data):
    metadata, chunks = sample_data

    with pytest.raises(ValueError, match="hash"):
        store.add_document("", metadata, chunks)


def test_store_returns_independent_copies(store, sample_data):
    metadata, chunks = sample_data

    store.add_document("hash123", metadata, chunks)

    results = store.get_all_chunks()
    results[0]["text"] = "Modified externally"

    stored = store.get_all_chunks()

    assert stored[0]["text"] == "Enterprise AI platform overview."
