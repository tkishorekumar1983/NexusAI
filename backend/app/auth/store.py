
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from app.core.config import DATABASE_PATH


class SQLiteUserStore:
    """SQLite persistence for application users and roles."""

    def __init__(self, database_path: str | Path | None = None):
        self.database_path = Path(database_path or DATABASE_PATH)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Manage SQLite connection, transactions and cleanup."""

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
        """Create authentication tables without changing document tables."""

        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL
                        CHECK (role IN ('admin', 'user')),
                    is_active INTEGER NOT NULL DEFAULT 1
                        CHECK (is_active IN (0, 1)),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_users_role
                ON users(role)
            """)

    @staticmethod
    def _validate_email(email: str) -> str:
        if not isinstance(email, str):
            raise ValueError("A valid email address is required.")

        normalized = email.strip().lower()

        if len(normalized) > 254 or not re.fullmatch(
            r"[^@\s]+@[^@\s]+\.[^@\s]+",
            normalized,
        ):
            raise ValueError("A valid email address is required.")

        return normalized

    def create_user(
        self,
        user_id: str,
        email: str,
        password_hash: str,
        role: str = "user",
    ) -> dict[str, Any]:

        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("User ID is required.")

        if not isinstance(password_hash, str) or not password_hash.strip():
            raise ValueError("Password hash is required.")

        if role not in {"admin", "user"}:
            raise ValueError("Role must be admin or user.")

        normalized_email = self._validate_email(email)
        normalized_user_id = user_id.strip()

        with self._connect() as connection:
            try:
                connection.execute("""
                    INSERT INTO users (
                        user_id,
                        email,
                        password_hash,
                        role
                    ) VALUES (?, ?, ?, ?)
                """, (
                    normalized_user_id,
                    normalized_email,
                    password_hash,
                    role,
                ))

            except sqlite3.IntegrityError as exc:
                raise ValueError(
                    "User ID or email address already exists."
                ) from exc

            row = connection.execute("""
                SELECT user_id, email, role, is_active, created_at
                FROM users
                WHERE user_id = ?
            """, (normalized_user_id,)).fetchone()

        return dict(row)

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        normalized_email = self._validate_email(email)

        with self._connect() as connection:
            row = connection.execute("""
                SELECT *
                FROM users
                WHERE email = ?
            """, (normalized_email,)).fetchone()

        return dict(row) if row else None

    def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute("""
                SELECT *
                FROM users
                WHERE user_id = ?
            """, (user_id,)).fetchone()

        return dict(row) if row else None

    def list_users(
        self,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:

        if not 1 <= limit <= 100 or offset < 0:
            raise ValueError("Invalid pagination values.")

        with self._connect() as connection:
            rows = connection.execute("""
                SELECT user_id, email, role, is_active, created_at
                FROM users
                ORDER BY created_at, user_id
                LIMIT ? OFFSET ?
            """, (limit, offset)).fetchall()

        return [dict(row) for row in rows]

    def update_role(self, user_id: str, role: str) -> bool:
        if role not in {"admin", "user"}:
            raise ValueError("Role must be admin or user.")

        with self._connect() as connection:
            # Serialize administrator changes to prevent race conditions.
            connection.execute("BEGIN IMMEDIATE")

            current_user = connection.execute("""
                SELECT role, is_active
                FROM users
                WHERE user_id = ?
            """, (user_id,)).fetchone()

            if current_user is None:
                return False

            if (
                current_user["role"] == "admin"
                and current_user["is_active"]
                and role != "admin"
            ):
                active_admins = connection.execute("""
                    SELECT COUNT(*)
                    FROM users
                    WHERE role = 'admin'
                      AND is_active = 1
                """).fetchone()[0]

                if active_admins <= 1:
                    raise ValueError(
                        "Cannot demote the last active administrator."
                    )

            connection.execute("""
                UPDATE users
                SET role = ?
                WHERE user_id = ?
            """, (role, user_id))

        return True

    def set_active(self, user_id: str, is_active: bool) -> bool:
        if not isinstance(is_active, bool):
            raise ValueError("Account status must be boolean.")

        with self._connect() as connection:
            # Serialize administrator changes to prevent race conditions.
            connection.execute("BEGIN IMMEDIATE")

            current_user = connection.execute("""
                SELECT role, is_active
                FROM users
                WHERE user_id = ?
            """, (user_id,)).fetchone()

            if current_user is None:
                return False

            if (
                current_user["role"] == "admin"
                and current_user["is_active"]
                and not is_active
            ):
                active_admins = connection.execute("""
                    SELECT COUNT(*)
                    FROM users
                    WHERE role = 'admin'
                      AND is_active = 1
                """).fetchone()[0]

                if active_admins <= 1:
                    raise ValueError(
                        "Cannot deactivate the last active administrator."
                    )

            connection.execute("""
                UPDATE users
                SET is_active = ?
                WHERE user_id = ?
            """, (int(is_active), user_id))

        return True


# Shared application user-store instance
sqlite_user_store = SQLiteUserStore()
