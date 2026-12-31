
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATABASE_PATH = (
    PROJECT_ROOT / "backend" / "storage" / "enterprise_ai.db"
)


class SQLiteDocumentStore:
    """Persistent SQLite storage with document-level access control and audit history."""

    def __init__(self, database_path: str | Path | None = None):
        self.database_path = Path(database_path or DEFAULT_DATABASE_PATH)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=5)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self) -> None:
        """Create document, access and audit tables without modifying existing data."""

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

            # Separate access table: existing document records are preserved.
            connection.execute("""
                CREATE TABLE IF NOT EXISTS document_access (
                    document_hash TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    permission TEXT NOT NULL
                        CHECK (permission IN ('owner', 'read')),
                    granted_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (document_hash, user_id),
                    FOREIGN KEY (document_hash)
                        REFERENCES documents(document_hash)
                        ON DELETE CASCADE
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_document_access_user
                ON document_access(user_id, document_hash)
            """)

            # Document audit history.
            # Intentionally no foreign key to documents:
            # audit records must survive document deletion.
            connection.execute("""
                CREATE TABLE IF NOT EXISTS document_audit_logs (
                    event_id TEXT PRIMARY KEY,
                    document_hash TEXT NOT NULL,
                    actor_user_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_document_audit_document
                ON document_audit_logs(document_hash, created_at)
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_document_audit_actor
                ON document_audit_logs(actor_user_id, created_at)
            """)

    def add_document(
        self,
        document_hash: str,
        metadata: dict[str, Any],
        chunks: list[dict[str, Any]],
        owner_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Insert a new document and its ownership record.

        A document.uploaded audit event is inserted in the same transaction
        when a new document has an identified owner.
        Duplicate uploads preserve existing ownership and audit history.
        """

        if not document_hash:
            raise ValueError("Document hash is required.")

        with self._connect() as connection:
            existing = connection.execute(
                """
                SELECT chunk_count
                FROM documents
                WHERE document_hash = ?
                """,
                (document_hash,),
            ).fetchone()

            if existing is None:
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

                stored_chunk_count = len(chunks)
                duplicate = False

            else:
                stored_chunk_count = int(existing["chunk_count"])
                duplicate = True

            # Assign ownership and audit only newly created owned documents.
            if owner_id and existing is None:
                connection.execute("""
                    INSERT INTO document_access (
                        document_hash,
                        user_id,
                        permission
                    ) VALUES (?, ?, 'owner')
                    ON CONFLICT(document_hash, user_id)
                    DO NOTHING
                """, (document_hash, owner_id))

                audit_event = {
                    "event_id": str(uuid4()),
                    "document_hash": document_hash,
                    "actor_user_id": owner_id,
                    "action": "document.uploaded",
                    "details_json": json.dumps(
                        {
                            "filename": metadata["filename"],
                            "file_type": metadata["file_type"],
                            "chunk_count": len(chunks),
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }

                connection.execute("""
                    INSERT INTO document_audit_logs (
                        event_id,
                        document_hash,
                        actor_user_id,
                        action,
                        details_json,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                """, (
                    audit_event["event_id"],
                    audit_event["document_hash"],
                    audit_event["actor_user_id"],
                    audit_event["action"],
                    audit_event["details_json"],
                    audit_event["created_at"],
                ))

        return {
            "document_hash": document_hash,
            "chunk_count": stored_chunk_count,
            "duplicate": duplicate,
        }

    def grant_document_access(
        self,
        document_hash: str,
        user_id: str,
        permission: str = "read",
    ) -> None:
        """Grant read access without allowing ownership transfer."""

        if permission != "read":
            raise ValueError(
                "Only read permission can be granted through sharing."
            )

        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("User ID is required.")

        with self._connect() as connection:
            document = connection.execute(
                "SELECT 1 FROM documents WHERE document_hash = ?",
                (document_hash,),
            ).fetchone()

            if document is None:
                raise ValueError("Document not found.")

            connection.execute("""
                INSERT INTO document_access (
                    document_hash,
                    user_id,
                    permission
                ) VALUES (?, ?, 'read')
                ON CONFLICT(document_hash, user_id)
                DO NOTHING
            """, (document_hash, user_id.strip()))

    def get_document_permission(
        self,
        document_hash: str,
        user_id: str,
    ) -> str | None:
        """Return the user's permission for a document."""

        with self._connect() as connection:
            row = connection.execute("""
                SELECT permission
                FROM document_access
                WHERE document_hash = ?
                  AND user_id = ?
            """, (document_hash, user_id)).fetchone()

        return row["permission"] if row else None

    def list_document_access(
        self,
        document_hash: str,
    ) -> list[dict[str, Any]]:
        """List explicit access grants for a document."""

        with self._connect() as connection:
            rows = connection.execute("""
                SELECT
                    user_id,
                    permission,
                    granted_at
                FROM document_access
                WHERE document_hash = ?
                ORDER BY
                    CASE permission
                        WHEN 'owner' THEN 0
                        ELSE 1
                    END,
                    granted_at
            """, (document_hash,)).fetchall()

        return [dict(row) for row in rows]

    def revoke_document_access(
        self,
        document_hash: str,
        user_id: str,
    ) -> bool:
        """Revoke read access only. Ownership cannot be revoked."""

        with self._connect() as connection:
            cursor = connection.execute("""
                DELETE FROM document_access
                WHERE document_hash = ?
                  AND user_id = ?
                  AND permission = 'read'
            """, (document_hash, user_id))

            return cursor.rowcount > 0

    def can_access_document(
        self,
        document_hash: str,
        user_id: str,
        is_admin: bool = False,
    ) -> bool:
        """Check whether a user can access a document."""

        if is_admin:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT 1 FROM documents WHERE document_hash = ?",
                    (document_hash,),
                ).fetchone()

            return row is not None

        with self._connect() as connection:
            row = connection.execute("""
                SELECT 1
                FROM document_access
                WHERE document_hash = ? AND user_id = ?
            """, (document_hash, user_id)).fetchone()

        return row is not None

    def get_chunks_for_user(
        self,
        user_id: str,
        is_admin: bool = False,
    ) -> list[dict[str, Any]]:
        """Return only chunks the requesting user is authorized to search."""

        with self._connect() as connection:
            if is_admin:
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

            else:
                rows = connection.execute("""
                    SELECT
                        c.chunk_id,
                        c.filename,
                        c.chunk_index,
                        c.text,
                        c.start_char,
                        c.end_char
                    FROM document_chunks AS c
                    INNER JOIN document_access AS a
                        ON a.document_hash = c.document_hash
                    WHERE a.user_id = ?
                    ORDER BY c.document_hash, c.chunk_index
                """, (user_id,)).fetchall()

        return [dict(row) for row in rows]

    def get_all_chunks(self) -> list[dict[str, Any]]:
        """Return all chunks for trusted internal use."""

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

    def get_document_for_user(
        self,
        document_hash: str,
        user_id: str,
        is_admin: bool = False,
    ) -> dict[str, Any] | None:
        """Return a document only when the user has access."""

        if not self.can_access_document(
            document_hash,
            user_id,
            is_admin,
        ):
            return None

        return self.get_document(document_hash)

    def count_documents(self) -> int:
        """Return the total number of stored documents."""

        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS total FROM documents"
            ).fetchone()

        return int(row["total"])

    def count_documents_for_user(
        self,
        user_id: str,
        is_admin: bool = False,
    ) -> int:
        """Count documents visible to the requesting user."""

        if is_admin:
            return self.count_documents()

        with self._connect() as connection:
            row = connection.execute("""
                SELECT COUNT(*) AS total
                FROM documents AS d
                WHERE EXISTS (
                    SELECT 1
                    FROM document_access AS a
                    WHERE a.document_hash = d.document_hash
                      AND a.user_id = ?
                )
            """, (user_id,)).fetchone()

        return int(row["total"])

    def list_documents(
        self,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Return all document metadata without loading chunks."""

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

    def list_documents_for_user(
        self,
        user_id: str,
        is_admin: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List only documents visible to the requesting user."""

        if not 1 <= limit <= 100:
            raise ValueError("Limit must be between 1 and 100.")

        if offset < 0:
            raise ValueError("Offset cannot be negative.")

        if is_admin:
            return self.list_documents(limit=limit, offset=offset)

        with self._connect() as connection:
            rows = connection.execute("""
                SELECT
                    d.document_hash,
                    d.filename,
                    d.file_type,
                    d.char_count,
                    d.page_count,
                    d.chunk_count
                FROM documents AS d
                INNER JOIN document_access AS a
                    ON a.document_hash = d.document_hash
                WHERE a.user_id = ?
                ORDER BY d.filename COLLATE NOCASE, d.document_hash
                LIMIT ? OFFSET ?
            """, (user_id, limit, offset)).fetchall()

        return [dict(row) for row in rows]

    def delete_document(
        self,
        document_hash: str,
    ) -> dict[str, Any] | None:
        """Delete a document and its chunks and access grants.

        Audit history is intentionally preserved.
        """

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

    def record_audit_event(
        self,
        document_hash: str,
        actor_user_id: str,
        action: str,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record an immutable document audit event."""

        if not isinstance(document_hash, str) or not document_hash.strip():
            raise ValueError("Document hash is required.")

        if not isinstance(actor_user_id, str) or not actor_user_id.strip():
            raise ValueError("Actor user ID is required.")

        if not isinstance(action, str) or not action.strip():
            raise ValueError("Audit action is required.")

        if details is not None and not isinstance(details, dict):
            raise ValueError("Audit details must be a dictionary.")

        details_json = json.dumps(
            details or {},
            ensure_ascii=False,
            sort_keys=True,
        )

        event = {
            "event_id": str(uuid4()),
            "document_hash": document_hash.strip(),
            "actor_user_id": actor_user_id.strip(),
            "action": action.strip(),
            "details_json": details_json,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        with self._connect() as connection:
            connection.execute("""
                INSERT INTO document_audit_logs (
                    event_id,
                    document_hash,
                    actor_user_id,
                    action,
                    details_json,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                event["event_id"],
                event["document_hash"],
                event["actor_user_id"],
                event["action"],
                event["details_json"],
                event["created_at"],
            ))

        return {
            "event_id": event["event_id"],
            "document_hash": event["document_hash"],
            "actor_user_id": event["actor_user_id"],
            "action": event["action"],
            "details": json.loads(event["details_json"]),
            "created_at": event["created_at"],
        }

    def list_audit_events(
        self,
        document_hash: str,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Return audit history for a document."""

        if not isinstance(document_hash, str) or not document_hash.strip():
            raise ValueError("Document hash is required.")

        if not 1 <= limit <= 100:
            raise ValueError("Limit must be between 1 and 100.")

        if offset < 0:
            raise ValueError("Offset cannot be negative.")

        with self._connect() as connection:
            rows = connection.execute("""
                SELECT
                    event_id,
                    document_hash,
                    actor_user_id,
                    action,
                    details_json,
                    created_at
                FROM document_audit_logs
                WHERE document_hash = ?
                ORDER BY created_at DESC, event_id DESC
                LIMIT ? OFFSET ?
            """, (
                document_hash.strip(),
                limit,
                offset,
            )).fetchall()

        events = []

        for row in rows:
            event = dict(row)
            event["details"] = json.loads(event.pop("details_json"))
            events.append(event)

        return events

    def clear(self) -> None:
        """Clear document records, chunks and access grants.

        Audit history is retained.
        """

        with self._connect() as connection:
            connection.execute("DELETE FROM document_access")
            connection.execute("DELETE FROM document_chunks")
            connection.execute("DELETE FROM documents")


from app.core.config import DATABASE_PATH

# Shared persistent store used by document ingestion and search.
sqlite_document_store = SQLiteDocumentStore(DATABASE_PATH)
