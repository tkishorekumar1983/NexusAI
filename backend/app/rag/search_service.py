
from typing import Any

from app.rag.sqlite_document_store import (
    SQLiteDocumentStore,
    sqlite_document_store,
)
from app.rag.retriever import DocumentRetriever, document_retriever


class DocumentSearchService:
    """Search only document chunks authorized for the requesting user."""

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
        user_id: str | None = None,
        is_admin: bool = False,
    ) -> list[dict[str, Any]]:

        if user_id is None:
            raise ValueError(
                "Authenticated user ID is required for document search."
            )

        chunks = self.store.get_chunks_for_user(
            user_id=user_id,
            is_admin=is_admin,
        )

        return self.retriever.search(
            query=query,
            chunks=chunks,
            top_k=top_k,
        )


document_search_service = DocumentSearchService()
