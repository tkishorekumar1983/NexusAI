"""PostgreSQL knowledge-base store. User IDs intentionally have no cross-DB FK."""
from contextlib import contextmanager
from typing import Iterator
import psycopg
from psycopg.rows import dict_row
from app.core.config import DATABASE_URL
from app.knowledge.sqlite_knowledge_base_store import SQLiteKnowledgeBaseStore
from app.rag.postgres_document_store import (
    _ConnectionAdapter,
    PostgresDocumentStore,
)

class PostgresKnowledgeBaseStore(SQLiteKnowledgeBaseStore):

    def __init__(self, database_url: str | None = None):
        self.database_url = (database_url or DATABASE_URL).strip()

        if not self.database_url:
            raise RuntimeError(
                "DATABASE_URL is required for PostgreSQL knowledge-base storage."
            )

        # Initialize document tables before knowledge-base tables.
        self.document_store = PostgresDocumentStore(
            database_url=self.database_url
        )

        self.initialize()

    @contextmanager
    def _connect(self) -> Iterator[_ConnectionAdapter]:
        with psycopg.connect(self.database_url, connect_timeout=10, row_factory=dict_row) as conn:
            yield _ConnectionAdapter(conn)

    def initialize(self) -> None:
        statements = [
            """CREATE TABLE IF NOT EXISTS knowledge_bases (
                knowledge_base_id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
                owner_user_id TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active','archived')),
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL)""",
            "CREATE INDEX IF NOT EXISTS idx_knowledge_bases_owner ON knowledge_bases(owner_user_id,status)",
            """CREATE TABLE IF NOT EXISTS knowledge_base_members (
                knowledge_base_id TEXT NOT NULL REFERENCES knowledge_bases(knowledge_base_id) ON DELETE CASCADE,
                user_id TEXT NOT NULL, role TEXT NOT NULL CHECK(role IN ('owner','editor','viewer')),
                added_at TEXT NOT NULL, PRIMARY KEY(knowledge_base_id,user_id))""",
            "CREATE INDEX IF NOT EXISTS idx_knowledge_base_members_user ON knowledge_base_members(user_id,knowledge_base_id)",
            """CREATE TABLE IF NOT EXISTS knowledge_base_documents (
                knowledge_base_id TEXT NOT NULL REFERENCES knowledge_bases(knowledge_base_id) ON DELETE CASCADE,
                document_hash TEXT NOT NULL REFERENCES documents(document_hash) ON DELETE CASCADE,
                added_by_user_id TEXT NOT NULL, added_at TEXT NOT NULL,
                PRIMARY KEY(knowledge_base_id,document_hash))""",
            "CREATE INDEX IF NOT EXISTS idx_knowledge_base_documents_document ON knowledge_base_documents(document_hash)",
            """CREATE TABLE IF NOT EXISTS knowledge_base_audit_logs (
                event_id TEXT PRIMARY KEY, knowledge_base_id TEXT NOT NULL, actor_user_id TEXT NOT NULL,
                action TEXT NOT NULL, details_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL)""",
            "CREATE INDEX IF NOT EXISTS idx_knowledge_base_audit_history ON knowledge_base_audit_logs(knowledge_base_id,created_at)",
        ]
        with psycopg.connect(self.database_url, connect_timeout=10) as conn:
            for statement in statements:
                conn.execute(statement)
