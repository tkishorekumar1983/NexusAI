import hashlib

import pytest

from app.rag.document_file_store import DocumentFileStore


def test_save_original_document(tmp_path):
    store = DocumentFileStore(tmp_path / "uploads")
    content = b"Enterprise AI knowledge storage test."

    result = store.save("guide.txt", content)

    expected_hash = hashlib.sha256(content).hexdigest()

    assert result["document_hash"] == expected_hash
    assert result["duplicate"] is False
    assert result["stored_filename"] == f"{expected_hash}.txt"
    assert store.get_path(expected_hash, "txt").read_bytes() == content


def test_duplicate_upload_does_not_create_another_file(tmp_path):
    store = DocumentFileStore(tmp_path / "uploads")
    content = b"Duplicate detection test."

    first = store.save("guide.txt", content)
    second = store.save("guide.txt", content)

    assert first["document_hash"] == second["document_hash"]
    assert first["duplicate"] is False
    assert second["duplicate"] is True
    assert len(list((tmp_path / "uploads").glob("*.txt"))) == 1


def test_save_rejects_unsupported_extension(tmp_path):
    store = DocumentFileStore(tmp_path / "uploads")

    with pytest.raises(ValueError, match="Unsupported"):
        store.save("malware.exe", b"sample")


def test_save_rejects_empty_content(tmp_path):
    store = DocumentFileStore(tmp_path / "uploads")

    with pytest.raises(ValueError, match="empty"):
        store.save("empty.txt", b"")


def test_save_rejects_oversized_content(tmp_path):
    store = DocumentFileStore(tmp_path / "uploads")

    with pytest.raises(ValueError, match="5 MB"):
        store.save("large.txt", b"A" * (5 * 1024 * 1024 + 1))


def test_save_rejects_mismatched_hash(tmp_path):
    store = DocumentFileStore(tmp_path / "uploads")

    with pytest.raises(ValueError, match="hash"):
        store.save("guide.txt", b"sample", "a" * 64)


def test_filename_path_is_sanitized(tmp_path):
    store = DocumentFileStore(tmp_path / "uploads")
    content = b"Safe filename test."

    result = store.save(r"..\..\outside\guide.txt", content)

    assert result["stored_filename"].endswith(".txt")
    assert store.get_path(result["document_hash"], "txt").is_file()


def test_delete_original_document(tmp_path):
    store = DocumentFileStore(tmp_path / "uploads")
    content = b"Delete document test."

    result = store.save("guide.txt", content)

    assert store.delete(result["document_hash"], "txt") is True
    assert store.get_path(result["document_hash"], "txt") is None


def test_delete_missing_document_returns_false(tmp_path):
    store = DocumentFileStore(tmp_path / "uploads")

    assert store.delete("a" * 64, "txt") is False
