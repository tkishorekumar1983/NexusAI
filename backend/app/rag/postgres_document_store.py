"""PostgreSQL-backed document store with the same public API as SQLiteDocumentStore."""
from contextlib import contextmanager
from typing import Iterator
import psycopg
from psycopg.rows import dict_row
from app.core.config import DATABASE_URL
from app.rag.sqlite_document_store import SQLiteDocumentStore


class _ConnectionAdapter:
    def __init__(self, connection):
        self._connection = connection

    def execute(self, sql, params=()):
        statement = sql.strip()
        if statement.upper().startswith("PRAGMA "):
            return self._connection.execute("SELECT 1")
        statement = statement.replace("BEGIN IMMEDIATE", "BEGIN")
        statement = statement.replace("COLLATE NOCASE", 'COLLATE "C"')
        # Existing store SQL uses qmark placeholders; psycopg uses %s.
        statement = statement.replace("?", "%s")
        return self._connection.execute(statement, params or ())


class PostgresDocumentStore(SQLiteDocumentStore):
    """PostgreSQL implementation; inherited methods retain the tested store API."""

    def __init__(self, database_url: str | None = None):
        self.database_url = (database_url or DATABASE_URL).strip()
        if not self.database_url:
            raise RuntimeError("DATABASE_URL is required for PostgreSQL document storage.")
        self.initialize()

    @contextmanager
    def _connect(self) -> Iterator[_ConnectionAdapter]:
        with psycopg.connect(self.database_url, connect_timeout=10, row_factory=dict_row) as conn:
            yield _ConnectionAdapter(conn)

    def initialize(self) -> None:
        statements = [
            """CREATE TABLE IF NOT EXISTS documents (
                document_hash TEXT PRIMARY KEY, filename TEXT NOT NULL, file_type TEXT NOT NULL,
                char_count INTEGER NOT NULL, page_count INTEGER, chunk_count INTEGER NOT NULL)""",
            """CREATE TABLE IF NOT EXISTS document_chunks (
                chunk_id TEXT PRIMARY KEY, document_hash TEXT NOT NULL REFERENCES documents(document_hash) ON DELETE CASCADE,
                filename TEXT NOT NULL, chunk_index INTEGER NOT NULL, text TEXT NOT NULL,
                start_char INTEGER NOT NULL, end_char INTEGER NOT NULL)""",
            "CREATE INDEX IF NOT EXISTS idx_document_chunks_document_hash ON document_chunks(document_hash)",
            """CREATE TABLE IF NOT EXISTS document_access (
                document_hash TEXT NOT NULL REFERENCES documents(document_hash) ON DELETE CASCADE,
                user_id TEXT NOT NULL, permission TEXT NOT NULL CHECK(permission IN ('owner','read')),
                granted_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(document_hash,user_id))""",
            "CREATE INDEX IF NOT EXISTS idx_document_access_user ON document_access(user_id,document_hash)",
            """CREATE TABLE IF NOT EXISTS document_audit_logs (
                event_id TEXT PRIMARY KEY, document_hash TEXT NOT NULL, actor_user_id TEXT NOT NULL,
                action TEXT NOT NULL, details_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL)""",
            "CREATE INDEX IF NOT EXISTS idx_document_audit_document ON document_audit_logs(document_hash,created_at)",
            "CREATE INDEX IF NOT EXISTS idx_document_audit_actor ON document_audit_logs(actor_user_id,created_at)",
        ]
        with psycopg.connect(self.database_url, connect_timeout=10) as conn:
            for statement in statements:
                conn.execute(statement)
