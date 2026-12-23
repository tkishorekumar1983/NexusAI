
import hashlib
from typing import Any

from app.core.config import UPLOADS_DIR
from app.ingestion.document_loader import DocumentLoader, document_loader
from app.rag.chunker import DocumentChunker, document_chunker
from app.rag.document_file_store import DocumentFileStore
from app.rag.sqlite_document_store import (
    SQLiteDocumentStore,
    sqlite_document_store,
)


class DocumentIngestionService:
    def __init__(
        self,
        loader: DocumentLoader = document_loader,
        chunker: DocumentChunker = document_chunker,
        store: Any = sqlite_document_store,
        file_store: DocumentFileStore | None = None,
    ):
        self.loader = loader
        self.chunker = chunker
        self.store = store
        self.file_store = file_store


    def ingest(
        self,
        filename: str,
        content: bytes,
        owner_id: str | None = None,
    ) -> dict[str, Any]:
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

        stored_file = None

        if self.file_store is not None:
            stored_file = self.file_store.save(
                filename=document["filename"],
                content=content,
                document_hash=document_hash,
            )

        try:
            if owner_id is None:
                self.store.add_document(
                    document_hash=document_hash,
                    metadata=metadata,
                    chunks=chunks,
                )
            else:
                self.store.add_document(
                    document_hash=document_hash,
                    metadata=metadata,
                    chunks=chunks,
                    owner_id=owner_id,
                )

        except Exception:
            if (
                stored_file is not None
                and not stored_file["duplicate"]
            ):
                self.file_store.delete(
                    document_hash,
                    document["file_type"],
                )
            raise

        result = {
            "document": metadata,
            "chunks": chunks,
        }

        if stored_file is not None:
            result["original_file"] = {
                "stored_filename": stored_file["stored_filename"],
                "duplicate": stored_file["duplicate"],
            }

        return result



document_ingestion_service = DocumentIngestionService(
    file_store=DocumentFileStore(UPLOADS_DIR)
)
