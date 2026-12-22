import pytest

from app.rag.sqlite_document_store import SQLiteDocumentStore


def add_sample(store, document_hash, filename="sample.txt"):
    metadata = {
        "filename": filename,
        "file_type": "txt",
        "char_count": 20,
        "page_count": None,
        "chunk_count": 1,
    }

    chunks = [
        {
            "chunk_id": f"{document_hash}_0",
            "filename": filename,
            "chunk_index": 0,
            "text": "Enterprise AI test content.",
            "start_char": 0,
            "end_char": 28,
        }
    ]

    store.add_document(document_hash, metadata, chunks)


def test_list_documents_returns_metadata(tmp_path):
    store = SQLiteDocumentStore(tmp_path / "documents.db")

    add_sample(store, "document-hash-001", "guide.txt")
    add_sample(store, "document-hash-002", "report.txt")

    documents = store.list_documents()

    assert len(documents) == 2
    assert documents[0]["filename"] == "guide.txt"
    assert documents[1]["filename"] == "report.txt"
    assert "text" not in documents[0]


def test_list_documents_supports_pagination(tmp_path):
    store = SQLiteDocumentStore(tmp_path / "documents.db")

    for index in range(3):
        add_sample(store, f"document-hash-{index}", f"file-{index}.txt")

    first_page = store.list_documents(limit=2, offset=0)
    second_page = store.list_documents(limit=2, offset=2)

    assert len(first_page) == 2
    assert len(second_page) == 1


def test_list_documents_rejects_invalid_pagination(tmp_path):
    store = SQLiteDocumentStore(tmp_path / "documents.db")

    with pytest.raises(ValueError):
        store.list_documents(limit=0)

    with pytest.raises(ValueError):
        store.list_documents(offset=-1)


def test_delete_document_removes_document_and_chunks(tmp_path):
    store = SQLiteDocumentStore(tmp_path / "documents.db")

    add_sample(store, "document-hash-001")

    deleted = store.delete_document("document-hash-001")

    assert deleted is not None
    assert deleted["filename"] == "sample.txt"
    assert store.get_document("document-hash-001") is None
    assert store.get_all_chunks() == []


def test_delete_missing_document_returns_none(tmp_path):
    store = SQLiteDocumentStore(tmp_path / "documents.db")

    assert store.delete_document("missing-document") is None


def test_delete_document_preserves_other_documents(tmp_path):
    store = SQLiteDocumentStore(tmp_path / "documents.db")

    add_sample(store, "document-hash-001", "first.txt")
    add_sample(store, "document-hash-002", "second.txt")

    store.delete_document("document-hash-001")

    remaining = store.list_documents()

    assert len(remaining) == 1
    assert remaining[0]["document_hash"] == "document-hash-002"
    assert len(store.get_all_chunks()) == 1

def test_count_documents_returns_total(tmp_path):
    store = SQLiteDocumentStore(tmp_path / "documents.db")

    assert store.count_documents() == 0

    add_sample(store, "document-hash-001", "first.txt")
    add_sample(store, "document-hash-002", "second.txt")

    assert store.count_documents() == 2

    store.delete_document("document-hash-001")

    assert store.count_documents() == 1
