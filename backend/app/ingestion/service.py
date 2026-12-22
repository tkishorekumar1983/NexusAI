import hashlib
from typing import Any

from app.ingestion.document_loader import DocumentLoader, document_loader
from app.rag.chunker import DocumentChunker, document_chunker
from app.rag.sqlite_document_store import (
    SQLiteDocumentStore,
    sqlite_document_store,
)


class DocumentIngestionService:
    def __init__(
        self,
        loader: DocumentLoader = document_loader,
        chunker: DocumentChunker = document_chunker,
        store: SQLiteDocumentStore = sqlite_document_store,
    ):
        self.loader = loader
        self.chunker = chunker
        self.store = store

    def ingest(self, filename: str, content: bytes) -> dict[str, Any]:
        document = self.loader.load(filename, content)
        chunks = self.chunker.chunk(document)
        document_hash = hashlib.sha256(content).hexdigest()

        metadata = {
            "filename": document["filename"],
            "file_type": document["file_type"],
            "char_count": document["char_count"],
            "page_count": document["page_count"],
            "chunk_count": len(chunks),
            "document_hash": document_hash,
        }

        self.store.add_document(
            document_hash=document_hash,
            metadata=metadata,
            chunks=chunks,
        )

        return {
            "document": metadata,
            "chunks": chunks,
        }


document_ingestion_service = DocumentIngestionService()
