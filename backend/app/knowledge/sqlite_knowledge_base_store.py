from contextlib import contextmanager
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.core.config import DATABASE_PATH


class SQLiteKnowledgeBaseStore:
    """Persistent knowledge-base storage with membership and audit controls."""

    VALID_ROLES = {"owner", "editor", "viewer"}
    VALID_STATUSES = {"active", "archived"}

    def __init__(self, database_path: str | Path | None = None):
        self.database_path = Path(database_path or DATABASE_PATH)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

            @contextmanager
    def _connect(self):
        connection = sqlite3.connect(
            str(self.database_path),
            timeout=10,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")

        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        """Create additive knowledge-base tables."""

        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS knowledge_bases (
                    knowledge_base_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    owner_user_id TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active'
                        CHECK (status IN ('active', 'archived')),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (owner_user_id)
                        REFERENCES users(user_id)
                        ON DELETE RESTRICT
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_knowledge_bases_owner
                ON knowledge_bases(owner_user_id, status)
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS knowledge_base_members (
                    knowledge_base_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL
                        CHECK (role IN ('owner', 'editor', 'viewer')),
                    added_at TEXT NOT NULL,
                    PRIMARY KEY (knowledge_base_id, user_id),
                    FOREIGN KEY (knowledge_base_id)
                        REFERENCES knowledge_bases(knowledge_base_id)
                        ON DELETE CASCADE,
                    FOREIGN KEY (user_id)
                        REFERENCES users(user_id)
                        ON DELETE RESTRICT
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_knowledge_base_members_user
                ON knowledge_base_members(user_id, knowledge_base_id)
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS knowledge_base_documents (
                    knowledge_base_id TEXT NOT NULL,
                    document_hash TEXT NOT NULL,
                    added_by_user_id TEXT NOT NULL,
                    added_at TEXT NOT NULL,
                    PRIMARY KEY (knowledge_base_id, document_hash),
                    FOREIGN KEY (knowledge_base_id)
                        REFERENCES knowledge_bases(knowledge_base_id)
                        ON DELETE CASCADE,
                    FOREIGN KEY (document_hash)
                        REFERENCES documents(document_hash)
                        ON DELETE CASCADE,
                    FOREIGN KEY (added_by_user_id)
                        REFERENCES users(user_id)
                        ON DELETE RESTRICT
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_knowledge_base_documents_document
                ON knowledge_base_documents(document_hash)
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS knowledge_base_audit_logs (
                    event_id TEXT PRIMARY KEY,
                    knowledge_base_id TEXT NOT NULL,
                    actor_user_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_knowledge_base_audit_history
                ON knowledge_base_audit_logs(
                    knowledge_base_id,
                    created_at
                )
            """)

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _validate_text(
        value: str,
        field: str,
        maximum: int,
        allow_empty: bool = False,
    ) -> str:
        if not isinstance(value, str):
            raise ValueError(f"{field} must be text.")

        value = value.strip()

        if not allow_empty and not value:
            raise ValueError(f"{field} is required.")

        if len(value) > maximum:
            raise ValueError(f"{field} exceeds {maximum} characters.")

        return value

    def _record_event(
        self,
        connection: sqlite3.Connection,
        knowledge_base_id: str,
        actor_user_id: str,
        action: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        connection.execute("""
            INSERT INTO knowledge_base_audit_logs (
                event_id,
                knowledge_base_id,
                actor_user_id,
                action,
                details_json,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
        """, (
            str(uuid4()),
            knowledge_base_id,
            actor_user_id,
            action,
            json.dumps(details or {}, ensure_ascii=False, sort_keys=True),
            self._timestamp(),
        ))

    def create_knowledge_base(
        self,
        name: str,
        description: str,
        owner_user_id: str,
    ) -> dict[str, Any]:
        name = self._validate_text(name, "Name", 150)
        description = self._validate_text(
            description,
            "Description",
            2000,
            allow_empty=True,
        )
        owner_user_id = self._validate_text(
            owner_user_id,
            "Owner user ID",
            128,
        )

        knowledge_base_id = str(uuid4())
        now = self._timestamp()

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")

            connection.execute("""
                INSERT INTO knowledge_bases (
                    knowledge_base_id,
                    name,
                    description,
                    owner_user_id,
                    status,
                    created_at,
                    updated_at
                ) VALUES (?, ?, ?, ?, 'active', ?, ?)
            """, (
                knowledge_base_id,
                name,
                description,
                owner_user_id,
                now,
                now,
            ))

            connection.execute("""
                INSERT INTO knowledge_base_members (
                    knowledge_base_id,
                    user_id,
                    role,
                    added_at
                ) VALUES (?, ?, 'owner', ?)
            """, (knowledge_base_id, owner_user_id, now))

            self._record_event(
                connection,
                knowledge_base_id,
                owner_user_id,
                "knowledge_base.created",
                {"name": name},
            )

        return self.get_knowledge_base(
            knowledge_base_id,
            owner_user_id,
            is_admin=True,
        )

    def get_knowledge_base(
        self,
        knowledge_base_id: str,
        user_id: str,
        is_admin: bool = False,
    ) -> dict[str, Any] | None:
        with self._connect() as connection:
            if is_admin:
                row = connection.execute("""
                    SELECT * FROM knowledge_bases
                    WHERE knowledge_base_id = ?
                """, (knowledge_base_id,)).fetchone()
            else:
                row = connection.execute("""
                    SELECT kb.*
                    FROM knowledge_bases AS kb
                    INNER JOIN knowledge_base_members AS m
                        ON m.knowledge_base_id = kb.knowledge_base_id
                    WHERE kb.knowledge_base_id = ?
                      AND m.user_id = ?
                """, (knowledge_base_id, user_id)).fetchone()

        return dict(row) if row else None

    def list_knowledge_bases(
        self,
        user_id: str,
        is_admin: bool = False,
    ) -> list[dict[str, Any]]:
        with self._connect() as connection:
            if is_admin:
                rows = connection.execute("""
                    SELECT
                        kb.*,
                        COUNT(DISTINCT m.user_id) AS member_count,
                        COUNT(DISTINCT d.document_hash) AS document_count
                    FROM knowledge_bases AS kb
                    LEFT JOIN knowledge_base_members AS m
                        ON m.knowledge_base_id = kb.knowledge_base_id
                    LEFT JOIN knowledge_base_documents AS d
                        ON d.knowledge_base_id = kb.knowledge_base_id
                    GROUP BY kb.knowledge_base_id
                    ORDER BY kb.created_at DESC
                """).fetchall()
            else:
                rows = connection.execute("""
                    SELECT
                        kb.*,
                        COUNT(DISTINCT m.user_id) AS member_count,
                        COUNT(DISTINCT d.document_hash) AS document_count
                    FROM knowledge_bases AS kb
                    INNER JOIN knowledge_base_members AS mine
                        ON mine.knowledge_base_id = kb.knowledge_base_id
                       AND mine.user_id = ?
                    LEFT JOIN knowledge_base_members AS m
                        ON m.knowledge_base_id = kb.knowledge_base_id
                    LEFT JOIN knowledge_base_documents AS d
                        ON d.knowledge_base_id = kb.knowledge_base_id
                    GROUP BY kb.knowledge_base_id
                    ORDER BY kb.created_at DESC
                """, (user_id,)).fetchall()

        return [dict(row) for row in rows]

    def get_member_role(
        self,
        knowledge_base_id: str,
        user_id: str,
    ) -> str | None:
        with self._connect() as connection:
            row = connection.execute("""
                SELECT role
                FROM knowledge_base_members
                WHERE knowledge_base_id = ?
                  AND user_id = ?
            """, (knowledge_base_id, user_id)).fetchone()

        return row["role"] if row else None

    def add_member(
        self,
        knowledge_base_id: str,
        actor_user_id: str,
        member_user_id: str,
        role: str = "viewer",
    ) -> None:
        if role not in {"editor", "viewer"}:
            raise ValueError("New members must be editor or viewer.")

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")

            actor = connection.execute("""
                SELECT role
                FROM knowledge_base_members
                WHERE knowledge_base_id = ?
                  AND user_id = ?
            """, (knowledge_base_id, actor_user_id)).fetchone()

            if actor is None or actor["role"] != "owner":
                raise PermissionError("Only the owner can add members.")

            connection.execute("""
                INSERT INTO knowledge_base_members (
                    knowledge_base_id,
                    user_id,
                    role,
                    added_at
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(knowledge_base_id, user_id)
                DO UPDATE SET role = excluded.role
            """, (
                knowledge_base_id,
                member_user_id,
                role,
                self._timestamp(),
            ))

            self._record_event(
                connection,
                knowledge_base_id,
                actor_user_id,
                "knowledge_base.member_added",
                {"member_user_id": member_user_id, "role": role},
            )

    def add_document(
        self,
        knowledge_base_id: str,
        document_hash: str,
        actor_user_id: str,
        is_admin: bool = False,
    ) -> None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")

            kb = connection.execute("""
                SELECT status
                FROM knowledge_bases
                WHERE knowledge_base_id = ?
            """, (knowledge_base_id,)).fetchone()

            if kb is None:
                raise ValueError("Knowledge base not found.")

            if kb["status"] != "active":
                raise ValueError("Archived knowledge bases cannot be modified.")

            member = connection.execute("""
                SELECT role
                FROM knowledge_base_members
                WHERE knowledge_base_id = ?
                  AND user_id = ?
            """, (knowledge_base_id, actor_user_id)).fetchone()

            if not is_admin and (
                member is None or member["role"] not in {"owner", "editor"}
            ):
                raise PermissionError("Editor access is required.")

            connection.execute("""
                INSERT INTO knowledge_base_documents (
                    knowledge_base_id,
                    document_hash,
                    added_by_user_id,
                    added_at
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(knowledge_base_id, document_hash)
                DO NOTHING
            """, (
                knowledge_base_id,
                document_hash,
                actor_user_id,
                self._timestamp(),
            ))

            self._record_event(
                connection,
                knowledge_base_id,
                actor_user_id,
                "knowledge_base.document_added",
                {"document_hash": document_hash},
            )

    def list_documents(
        self,
        knowledge_base_id: str,
        user_id: str,
        is_admin: bool = False,
    ) -> list[dict[str, Any]]:
        with self._connect() as connection:
            if not is_admin:
                member = connection.execute("""
                    SELECT 1
                    FROM knowledge_base_members
                    WHERE knowledge_base_id = ?
                      AND user_id = ?
                """, (knowledge_base_id, user_id)).fetchone()

                if member is None:
                    raise PermissionError("Knowledge-base access denied.")

            rows = connection.execute("""
                SELECT
                    d.document_hash,
                    d.filename,
                    d.file_type,
                    d.char_count,
                    d.page_count,
                    d.chunk_count,
                    kbd.added_by_user_id,
                    kbd.added_at
                FROM knowledge_base_documents AS kbd
                INNER JOIN documents AS d
                    ON d.document_hash = kbd.document_hash
                WHERE kbd.knowledge_base_id = ?
                ORDER BY d.filename COLLATE NOCASE
            """, (knowledge_base_id,)).fetchall()

        return [dict(row) for row in rows]

    def update_status(
        self,
        knowledge_base_id: str,
        actor_user_id: str,
        status: str,
        is_admin: bool = False,
    ) -> bool:
        if status not in self.VALID_STATUSES:
            raise ValueError("Invalid knowledge-base status.")

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")

            row = connection.execute("""
                SELECT owner_user_id
                FROM knowledge_bases
                WHERE knowledge_base_id = ?
            """, (knowledge_base_id,)).fetchone()

            if row is None:
                return False

            if not is_admin and row["owner_user_id"] != actor_user_id:
                raise PermissionError("Only the owner can change status.")

            connection.execute("""
                UPDATE knowledge_bases
                SET status = ?, updated_at = ?
                WHERE knowledge_base_id = ?
            """, (status, self._timestamp(), knowledge_base_id))

            self._record_event(
                connection,
                knowledge_base_id,
                actor_user_id,
                f"knowledge_base.{status}",
            )

        return True

    def list_audit_events(
        self,
        knowledge_base_id: str,
        user_id: str,
        is_admin: bool = False,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        if not 1 <= limit <= 100:
            raise ValueError("Limit must be between 1 and 100.")

        with self._connect() as connection:
            if not is_admin:
                member = connection.execute("""
                    SELECT 1
                    FROM knowledge_base_members
                    WHERE knowledge_base_id = ?
                      AND user_id = ?
                """, (knowledge_base_id, user_id)).fetchone()

                if member is None:
                    raise PermissionError("Knowledge-base access denied.")

            rows = connection.execute("""
                SELECT *
                FROM knowledge_base_audit_logs
                WHERE knowledge_base_id = ?
                ORDER BY created_at DESC, event_id DESC
                LIMIT ?
            """, (knowledge_base_id, limit)).fetchall()

        events = []

        for row in rows:
            event = dict(row)
            event["details"] = json.loads(event.pop("details_json"))
            events.append(event)

        return events


sqlite_knowledge_base_store = SQLiteKnowledgeBaseStore()
