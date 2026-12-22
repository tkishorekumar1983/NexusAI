import sqlite3
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATABASE_PATH = (
    PROJECT_ROOT / "backend" / "storage" / "enterprise_ai.db"
)


class SQLiteDocumentStore:
    """Persistent SQLite storage for document metadata and chunks."""

    def __init__(self, database_path: str | Path | None = None):
        self.database_path = Path(database_path or DEFAULT_DATABASE_PATH)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.database_path,
            timeout=5,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    document_hash TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    page_count INTEGER,
                    chunk_count INTEGER NOT NULL
                )
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS document_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_hash TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    start_char INTEGER NOT NULL,
                    end_char INTEGER NOT NULL,
                    FOREIGN KEY (document_hash)
                        REFERENCES documents(document_hash)
                        ON DELETE CASCADE
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_document_chunks_document_hash
                ON document_chunks(document_hash)
            """)

    def add_document(
        self,
        document_hash: str,
        metadata: dict[str, Any],
        chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not document_hash:
            raise ValueError("Document hash is required.")

        with self._connect() as connection:
            connection.execute(
                "DELETE FROM documents WHERE document_hash = ?",
                (document_hash,),
            )

            connection.execute("""
                INSERT INTO documents (
                    document_hash,
                    filename,
                    file_type,
                    char_count,
                    page_count,
                    chunk_count
                ) VALUES (?, ?, ?, ?, ?, ?)
            """, (
                document_hash,
                metadata["filename"],
                metadata["file_type"],
                metadata["char_count"],
                metadata.get("page_count"),
                len(chunks),
            ))

            for chunk in chunks:
                connection.execute("""
                    INSERT INTO document_chunks (
                        chunk_id,
                        document_hash,
                        filename,
                        chunk_index,
                        text,
                        start_char,
                        end_char
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    chunk["chunk_id"],
                    document_hash,
                    chunk["filename"],
                    chunk["chunk_index"],
                    chunk["text"],
                    chunk["start_char"],
                    chunk["end_char"],
                ))

        return {
            "document_hash": document_hash,
            "chunk_count": len(chunks),
        }

    def get_all_chunks(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute("""
                SELECT
                    chunk_id,
                    filename,
                    chunk_index,
                    text,
                    start_char,
                    end_char
                FROM document_chunks
                ORDER BY document_hash, chunk_index
            """).fetchall()

        return [dict(row) for row in rows]

    def get_document(self, document_hash: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            document = connection.execute("""
                SELECT *
                FROM documents
                WHERE document_hash = ?
            """, (document_hash,)).fetchone()

            if document is None:
                return None

            chunks = connection.execute("""
                SELECT
                    chunk_id,
                    filename,
                    chunk_index,
                    text,
                    start_char,
                    end_char
                FROM document_chunks
                WHERE document_hash = ?
                ORDER BY chunk_index
            """, (document_hash,)).fetchall()

        return {
            "metadata": dict(document),
            "chunks": [dict(chunk) for chunk in chunks],
        }

    def count_documents(self) -> int:
        """Return the total number of stored documents."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS total FROM documents"
            ).fetchone()

        return int(row["total"])

    def list_documents(
        self,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Return document metadata without loading document chunks."""
        if not 1 <= limit <= 100:
            raise ValueError("Limit must be between 1 and 100.")

        if offset < 0:
            raise ValueError("Offset cannot be negative.")

        with self._connect() as connection:
            rows = connection.execute("""
                SELECT
                    document_hash,
                    filename,
                    file_type,
                    char_count,
                    page_count,
                    chunk_count
                FROM documents
                ORDER BY filename COLLATE NOCASE, document_hash
                LIMIT ? OFFSET ?
            """, (limit, offset)).fetchall()

        return [dict(row) for row in rows]

    def delete_document(
        self,
        document_hash: str,
    ) -> dict[str, Any] | None:
        """Delete a document and its chunks in one transaction."""
        if not document_hash:
            raise ValueError("Document hash is required.")

        with self._connect() as connection:
            document = connection.execute("""
                SELECT
                    document_hash,
                    filename,
                    file_type,
                    char_count,
                    page_count,
                    chunk_count
                FROM documents
                WHERE document_hash = ?
            """, (document_hash,)).fetchone()

            if document is None:
                return None

            connection.execute(
                "DELETE FROM documents WHERE document_hash = ?",
                (document_hash,),
            )

        return dict(document)

    def clear(self) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM document_chunks")
            connection.execute("DELETE FROM documents")

from app.core.config import DATABASE_PATH


# Shared persistent store used by document ingestion and search.
sqlite_document_store = SQLiteDocumentStore(DATABASE_PATH)
