from typing import Any

from app.rag.document_store import DocumentStore, document_store
from app.rag.retriever import DocumentRetriever, document_retriever


class DocumentSearchService:
    """Search all chunks currently available in the document store."""

    def __init__(
        self,
        store: DocumentStore = document_store,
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
