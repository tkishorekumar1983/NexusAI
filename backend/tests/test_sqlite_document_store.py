from app.rag.sqlite_document_store import SQLiteDocumentStore


def test_document_persists_after_reopening_store(tmp_path):
    database_path = tmp_path / "test_documents.db"

    metadata = {
        "filename": "sample.txt",
        "file_type": "txt",
        "char_count": 45,
        "page_count": None,
        "chunk_count": 1,
        "document_hash": "test-hash-001",
    }

    chunks = [
        {
            "chunk_id": "test-hash-001_0",
            "filename": "sample.txt",
            "chunk_index": 0,
            "text": "Enterprise AI knowledge retrieval test.",
            "start_char": 0,
            "end_char": 40,
        }
    ]

    first_store = SQLiteDocumentStore(database_path)

    result = first_store.add_document(
        document_hash="test-hash-001",
        metadata=metadata,
        chunks=chunks,
    )

    assert result["chunk_count"] == 1

    # Create a new instance to verify database persistence.
    second_store = SQLiteDocumentStore(database_path)

    document = second_store.get_document("test-hash-001")

    assert document is not None
    assert document["metadata"]["filename"] == "sample.txt"
    assert len(document["chunks"]) == 1
    assert document["chunks"][0]["text"] == (
        "Enterprise AI knowledge retrieval test."
    )

    assert len(second_store.get_all_chunks()) == 1


def test_missing_document_returns_none(tmp_path):
    store = SQLiteDocumentStore(tmp_path / "empty.db")

    assert store.get_document("missing-document") is None



def test_duplicate_document_preserves_existing_chunks(tmp_path):
    store = SQLiteDocumentStore(tmp_path / "duplicate.db")

    metadata = {
        "filename": "sample.txt",
        "file_type": "txt",
        "char_count": 10,
        "page_count": None,
        "chunk_count": 1,
    }

    first_chunk = {
        "chunk_id": "duplicate_0",
        "filename": "sample.txt",
        "chunk_index": 0,
        "text": "Original text",
        "start_char": 0,
        "end_char": 13,
    }

    second_chunk = {
        "chunk_id": "duplicate_1",
        "filename": "sample.txt",
        "chunk_index": 0,
        "text": "Updated text",
        "start_char": 0,
        "end_char": 12,
    }

    store.add_document("duplicate", metadata, [first_chunk])
    result = store.add_document("duplicate", metadata, [second_chunk])

    document = store.get_document("duplicate")

    assert document is not None
    assert result["duplicate"] is True
    assert len(document["chunks"]) == 1
    assert document["chunks"][0]["text"] == "Original text"


def test_duplicate_upload_preserves_existing_access_grants(tmp_path):
    store = SQLiteDocumentStore(tmp_path / "duplicate_access.db")

    metadata = {
        "filename": "sample.txt",
        "file_type": "txt",
        "char_count": 13,
        "page_count": None,
        "chunk_count": 1,
    }

    chunk = {
        "chunk_id": "duplicate_access_0",
        "filename": "sample.txt",
        "chunk_index": 0,
        "text": "Enterprise AI",
        "start_char": 0,
        "end_char": 13,
    }

    store.add_document(
        "duplicate-access",
        metadata,
        [chunk],
        owner_id="user-a",
    )

    store.add_document(
        "duplicate-access",
        metadata,
        [chunk],
        owner_id="user-b",
    )

    assert store.can_access_document(
        "duplicate-access", "user-a"
    )

    assert not store.can_access_document(
        "duplicate-access", "user-b"
    )

    assert store.get_document_permission(
        "duplicate-access", "user-a"
    ) == "owner"

    assert store.get_document_permission(
        "duplicate-access", "user-b"
    ) is None

    assert store.get_document("duplicate-access")["chunks"][0]["text"] == (
        "Enterprise AI"
    )