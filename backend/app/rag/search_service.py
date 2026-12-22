from typing import Any

from app.rag.sqlite_document_store import (
    SQLiteDocumentStore,
    sqlite_document_store,
)
from app.rag.retriever import DocumentRetriever, document_retriever


class DocumentSearchService:
    """Search persisted document chunks from SQLite."""

    def __init__(
        self,
        store: SQLiteDocumentStore = sqlite_document_store,
        retriever: DocumentRetriever = document_retriever,
    ):
        self.store = store
        self.retriever = retriever

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        chunks = self.store.get_all_chunks()

        return self.retriever.search(
            query=query,
            chunks=chunks,
            top_k=top_k,
        )


document_search_service = DocumentSearchService()
