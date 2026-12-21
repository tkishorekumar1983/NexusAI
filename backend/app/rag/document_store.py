from threading import Lock
from typing import Any


class DocumentStore:
    """Thread-safe in-memory storage for ingested document chunks."""

    def __init__(self):
        self._documents: dict[str, dict[str, Any]] = {}
        self._lock = Lock()

    def add_document(
        self,
        document_hash: str,
        metadata: dict[str, Any],
        chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not document_hash:
            raise ValueError("Document hash is required.")

        with self._lock:
            self._documents[document_hash] = {
                "metadata": metadata.copy(),
                "chunks": [chunk.copy() for chunk in chunks],
            }

        return {
            "document_hash": document_hash,
            "chunk_count": len(chunks),
        }

    def get_all_chunks(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                chunk.copy()
                for document in self._documents.values()
                for chunk in document["chunks"]
            ]

    def get_document(self, document_hash: str) -> dict[str, Any] | None:
        with self._lock:
            document = self._documents.get(document_hash)

            if document is None:
                return None

            return {
                "metadata": document["metadata"].copy(),
                "chunks": [chunk.copy() for chunk in document["chunks"]],
            }

    def clear(self) -> None:
        with self._lock:
            self._documents.clear()


document_store = DocumentStore()
