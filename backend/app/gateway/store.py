import hashlib
import math
import json
import secrets
import sqlite3
import uuid
from decimal import Decimal, InvalidOperation
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from app.core.config import DATABASE_PATH


API_KEY_PREFIX = "nxs_live_"
VALID_ROUTING_POLICIES = {"balanced", "cheapest", "fastest", "quality"}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_iso(value: datetime | None = None) -> str:
    return (value or utc_now()).isoformat()


def hash_api_key(api_key: str) -> str:
    if not isinstance(api_key, str) or not api_key:
        raise ValueError("API key is required.")

    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()



class BudgetExceededError(ValueError):
    """Raised when a team's available budget cannot cover a reservation."""


class SQLiteGatewayStore:
    """Persistent storage for NexusAI teams and gateway API keys."""

    def __init__(self, database_path: str | Path | None = None):
        self.database_path = Path(database_path or DATABASE_PATH)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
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
        """Create gateway tables without modifying existing application tables."""

        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS gateway_teams (
                    team_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    rpm_limit INTEGER NOT NULL DEFAULT 60
                        CHECK (rpm_limit BETWEEN 1 AND 100000),
                    budget_inr REAL NOT NULL DEFAULT 0
                        CHECK (budget_inr >= 0),
                    routing_policy TEXT NOT NULL DEFAULT 'balanced'
                        CHECK (
                            routing_policy IN (
                                'balanced',
                                'cheapest',
                                'fastest',
                                'quality'
                            )
                        ),
                    blocked_topics_json TEXT NOT NULL DEFAULT '[]',
                    is_active INTEGER NOT NULL DEFAULT 1
                        CHECK (is_active IN (0, 1)),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)

            connection.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS idx_gateway_teams_name
                ON gateway_teams(name COLLATE NOCASE)
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS gateway_api_keys (
                    key_id TEXT PRIMARY KEY,
                    team_id TEXT NOT NULL,
                    name TEXT NOT NULL DEFAULT 'Default key',
                    key_prefix TEXT NOT NULL,
                    key_hash TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    expires_at TEXT,
                    revoked_at TEXT,
                    last_used_at TEXT,
                    FOREIGN KEY (team_id)
                        REFERENCES gateway_teams(team_id)
                        ON DELETE CASCADE
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_gateway_api_keys_team
                ON gateway_api_keys(team_id)
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_gateway_api_keys_hash
                ON gateway_api_keys(key_hash)
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS gateway_request_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    team_id TEXT NOT NULL,
                    requested_at REAL NOT NULL,
                    FOREIGN KEY (team_id)
                        REFERENCES gateway_teams(team_id)
                        ON DELETE CASCADE
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_gateway_request_events_team_time
                ON gateway_request_events(team_id, requested_at)
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS gateway_budget_reservations (
                    reservation_id TEXT PRIMARY KEY,
                    team_id TEXT NOT NULL,
                    estimated_cost_inr TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (
                        status IN (
                            'reserved',
                            'reconciled',
                            'released',
                            'unresolved'
                        )
                    ),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (team_id)
                        REFERENCES gateway_teams(team_id)
                        ON DELETE CASCADE
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_gateway_budget_reservations_team_status
                ON gateway_budget_reservations(team_id, status)
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS gateway_usage_ledger (
                    usage_id TEXT PRIMARY KEY,
                    reservation_id TEXT NOT NULL UNIQUE,
                    team_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL CHECK (prompt_tokens >= 0),
                    completion_tokens INTEGER NOT NULL CHECK (completion_tokens >= 0),
                    total_tokens INTEGER NOT NULL CHECK (total_tokens >= 0),
                    cost_inr TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (reservation_id)
                        REFERENCES gateway_budget_reservations(reservation_id),
                    FOREIGN KEY (team_id)
                        REFERENCES gateway_teams(team_id)
                        ON DELETE CASCADE
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_gateway_usage_ledger_team_time
                ON gateway_usage_ledger(team_id, created_at)
            """)

    @staticmethod
    def _validate_team_settings(
        name: str,
        rpm: int,
        budget_inr: float,
        routing_policy: str,
        blocked_topics: list[str],
    ) -> tuple[str, int, float, str, list[str]]:

        if not isinstance(name, str):
            raise ValueError("Team name is required.")

        normalized_name = name.strip()

        if not normalized_name or len(normalized_name) > 120:
            raise ValueError("Team name must contain 1 to 120 characters.")

        if isinstance(rpm, bool) or not isinstance(rpm, int):
            raise ValueError("RPM must be an integer.")

        if not 1 <= rpm <= 100000:
            raise ValueError("RPM must be between 1 and 100000.")

        if isinstance(budget_inr, bool) or not isinstance(
            budget_inr, (int, float)
        ):
            raise ValueError("Budget must be a number.")

        if not math.isfinite(float(budget_inr)):
            raise ValueError("Budget must be a finite number.")

        if budget_inr < 0:
            raise ValueError("Budget cannot be negative.")

        if not isinstance(routing_policy, str):
            raise ValueError("Invalid routing policy.")

        normalized_policy = routing_policy.strip().lower()

        if normalized_policy not in VALID_ROUTING_POLICIES:
            raise ValueError("Unsupported routing policy.")

        if not isinstance(blocked_topics, list):
            raise ValueError("Blocked topics must be a list.")

        normalized_topics = []

        for topic in blocked_topics:
            if not isinstance(topic, str):
                raise ValueError("Blocked topics must contain strings.")

            topic = topic.strip()

            if not topic or len(topic) > 200:
                raise ValueError(
                    "Each blocked topic must contain 1 to 200 characters."
                )

            normalized_topics.append(topic)

        return (
            normalized_name,
            rpm,
            float(budget_inr),
            normalized_policy,
            normalized_topics,
        )

    def create_team(
        self,
        name: str,
        rpm: int = 60,
        budget_inr: float = 0,
        blocked_topics: list[str] | None = None,
        routing_policy: str = "balanced",
        key_name: str = "Default key",
        expires_in_days: int | None = None,
    ) -> dict[str, Any]:
        """Create a team and return its newly generated API key once."""

        if not isinstance(key_name, str) or not key_name.strip():
            raise ValueError("API key name is required.")

        if len(key_name.strip()) > 120:
            raise ValueError("API key name is too long.")

        if expires_in_days is not None:
            if (
                isinstance(expires_in_days, bool)
                or not isinstance(expires_in_days, int)
                or not 1 <= expires_in_days <= 3650
            ):
                raise ValueError(
                    "Key expiry must be between 1 and 3650 days."
                )

        (
            normalized_name,
            normalized_rpm,
            normalized_budget,
            normalized_policy,
            normalized_topics,
        ) = self._validate_team_settings(
            name=name,
            rpm=rpm,
            budget_inr=budget_inr,
            routing_policy=routing_policy,
            blocked_topics=(
                [] if blocked_topics is None else blocked_topics
            ),
        )

        team_id = f"team_{secrets.token_hex(12)}"
        key_id = f"key_{secrets.token_hex(12)}"

        raw_api_key = API_KEY_PREFIX + secrets.token_urlsafe(32)
        key_hash = hash_api_key(raw_api_key)
        key_prefix = raw_api_key[:len(API_KEY_PREFIX) + 8]

        created_at = utc_now()
        expires_at = (
            utc_iso(created_at + timedelta(days=expires_in_days))
            if expires_in_days is not None
            else None
        )

        try:
            with self._connect() as connection:
                connection.execute("""
                    INSERT INTO gateway_teams (
                        team_id,
                        name,
                        rpm_limit,
                        budget_inr,
                        routing_policy,
                        blocked_topics_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (
                    team_id,
                    normalized_name,
                    normalized_rpm,
                    normalized_budget,
                    normalized_policy,
                    json.dumps(normalized_topics),
                ))

                connection.execute("""
                    INSERT INTO gateway_api_keys (
                        key_id,
                        team_id,
                        name,
                        key_prefix,
                        key_hash,
                        created_at,
                        expires_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    key_id,
                    team_id,
                    key_name.strip(),
                    key_prefix,
                    key_hash,
                    utc_iso(created_at),
                    expires_at,
                ))

        except sqlite3.IntegrityError as exc:
            raise ValueError(
                "Team name already exists or team creation failed."
            ) from exc

        return {
            "team": {
                "team_id": team_id,
                "name": normalized_name,
                "rpm_limit": normalized_rpm,
                "budget_inr": normalized_budget,
                "routing_policy": normalized_policy,
                "blocked_topics": normalized_topics,
                "is_active": True,
            },
            "api_key": raw_api_key,
            "key": {
                "key_id": key_id,
                "name": key_name.strip(),
                "key_prefix": key_prefix,
                "expires_at": expires_at,
            },
        }

    def get_team(self, team_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute("""
                SELECT *
                FROM gateway_teams
                WHERE team_id = ?
            """, (team_id,)).fetchone()

        if row is None:
            return None

        result = dict(row)
        result["is_active"] = bool(result["is_active"])

        try:
            result["blocked_topics"] = json.loads(
                result.pop("blocked_topics_json")
            )
        except (TypeError, ValueError):
            result["blocked_topics"] = []

        return result

    def authenticate_api_key(
        self,
        api_key: str,
    ) -> dict[str, Any] | None:
        """Validate a key and return its active team context."""

        if (
            not isinstance(api_key, str)
            or not api_key.startswith(API_KEY_PREFIX)
            or len(api_key) > 200
        ):
            return None

        key_hash = hash_api_key(api_key)
        now = utc_now()
        now_string = utc_iso(now)

        with self._connect() as connection:
            row = connection.execute("""
                SELECT
                    k.key_id,
                    k.team_id,
                    k.name AS key_name,
                    k.key_prefix,
                    k.expires_at,
                    k.revoked_at,
                    t.name AS team_name,
                    t.rpm_limit,
                    t.budget_inr,
                    t.routing_policy,
                    t.blocked_topics_json,
                    t.is_active AS team_is_active
                FROM gateway_api_keys AS k
                JOIN gateway_teams AS t
                    ON t.team_id = k.team_id
                WHERE k.key_hash = ?
            """, (key_hash,)).fetchone()

            if row is None:
                return None

            if row["revoked_at"] is not None:
                return None

            if not row["team_is_active"]:
                return None

            if row["expires_at"] is not None:
                try:
                    expiry = datetime.fromisoformat(row["expires_at"])
                    if expiry.tzinfo is None:
                        expiry = expiry.replace(tzinfo=timezone.utc)

                    if expiry <= now:
                        return None
                except ValueError:
                    return None

            connection.execute("""
                UPDATE gateway_api_keys
                SET last_used_at = ?
                WHERE key_id = ?
            """, (now_string, row["key_id"]))

        return {
            "auth_type": "api_key",
            "team_id": row["team_id"],
            "team_name": row["team_name"],
            "key_id": row["key_id"],
            "key_name": row["key_name"],
            "rpm_limit": row["rpm_limit"],
            "budget_inr": row["budget_inr"],
            "routing_policy": row["routing_policy"],
            "blocked_topics": json.loads(
                row["blocked_topics_json"]
            ),
        }

    def consume_request_slot(
        self,
        team_id: str,
        rpm_limit: int,
        window_seconds: int = 60,
        now: float | None = None,
    ) -> tuple[bool, int]:
        """Atomically enforce a team's rolling request-per-minute limit."""

        if not isinstance(team_id, str) or not team_id.strip():
            raise ValueError("A valid team ID is required.")

        if (
            isinstance(rpm_limit, bool)
            or not isinstance(rpm_limit, int)
            or rpm_limit < 1
        ):
            raise ValueError("RPM limit must be a positive integer.")

        if (
            isinstance(window_seconds, bool)
            or not isinstance(window_seconds, int)
            or window_seconds < 1
        ):
            raise ValueError("Window must be a positive integer.")

        current_time = utc_now().timestamp() if now is None else float(now)

        if not math.isfinite(current_time):
            raise ValueError("Request timestamp must be finite.")

        cutoff = current_time - window_seconds

        with self._connect() as connection:
            # Serialize concurrent quota checks across SQLite connections.
            connection.execute("BEGIN IMMEDIATE")

            connection.execute(
                """
                DELETE FROM gateway_request_events
                WHERE team_id = ?
                  AND requested_at <= ?
                """,
                (team_id, cutoff),
            )

            row = connection.execute(
                """
                SELECT COUNT(*) AS request_count,
                       MIN(requested_at) AS oldest_request
                FROM gateway_request_events
                WHERE team_id = ?
                  AND requested_at > ?
                """,
                (team_id, cutoff),
            ).fetchone()

            if row["request_count"] >= rpm_limit:
                oldest_request = row["oldest_request"]
                retry_after = max(
                    1,
                    math.ceil(
                        window_seconds - (current_time - oldest_request)
                    ),
                )
                return False, retry_after

            connection.execute(
                """
                INSERT INTO gateway_request_events (
                    team_id,
                    requested_at
                )
                VALUES (?, ?)
                """,
                (team_id, current_time),
            )

            return True, 0

    def revoke_api_key(self, key_id: str, team_id: str) -> bool:
        """Revoke a key belonging to the specified team."""

        with self._connect() as connection:
            cursor = connection.execute("""
                UPDATE gateway_api_keys
                SET revoked_at = ?
                WHERE key_id = ?
                  AND team_id = ?
                  AND revoked_at IS NULL
            """, (
                utc_iso(),
                key_id,
                team_id,
            ))

            return cursor.rowcount == 1

    def list_api_keys(self, team_id: str) -> list[dict[str, Any]]:
        """List key metadata without exposing key hashes or secrets."""

        with self._connect() as connection:
            rows = connection.execute("""
                SELECT
                    key_id,
                    team_id,
                    name,
                    key_prefix,
                    created_at,
                    expires_at,
                    revoked_at,
                    last_used_at
                FROM gateway_api_keys
                WHERE team_id = ?
                ORDER BY created_at DESC
            """, (team_id,)).fetchall()

        return [dict(row) for row in rows]



    @staticmethod
    def _validated_money(value: Decimal | str | int | float) -> Decimal:
        """Validate a non-negative finite INR amount."""
        if isinstance(value, bool):
            raise ValueError("Monetary amount must be a valid number.")

        try:
            amount = Decimal(str(value))
        except (InvalidOperation, TypeError, ValueError) as exc:
            raise ValueError("Monetary amount must be a valid number.") from exc

        if not amount.is_finite() or amount < 0:
            raise ValueError("Monetary amount must be finite and non-negative.")

        return amount

    def reserve_budget(
        self,
        team_id: str,
        estimated_cost_inr: Decimal | str | int | float,
    ) -> str:
        """
        Atomically reserve estimated spend.

        A zero team budget means unlimited spend. Reservations are still
        recorded for accounting and reconciliation.
        """
        if not isinstance(team_id, str) or not team_id.strip():
            raise ValueError("A valid team ID is required.")

        estimate = self._validated_money(estimated_cost_inr)
        reservation_id = f"res_{uuid.uuid4().hex}"
        now = utc_iso()

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")

            team = connection.execute(
                """
                SELECT budget_inr
                FROM gateway_teams
                WHERE team_id = ?
                """,
                (team_id,),
            ).fetchone()

            if team is None:
                raise ValueError("Team not found.")

            budget = Decimal(str(team["budget_inr"]))

            ledger_rows = connection.execute(
                """
                SELECT cost_inr
                FROM gateway_usage_ledger
                WHERE team_id = ?
                """,
                (team_id,),
            ).fetchall()

            reserved_rows = connection.execute(
                """
                SELECT estimated_cost_inr
                FROM gateway_budget_reservations
                WHERE team_id = ?
                  AND status IN ('reserved', 'unresolved')
                """,
                (team_id,),
            ).fetchall()

            spent = sum(
                (Decimal(row["cost_inr"]) for row in ledger_rows),
                Decimal("0"),
            )
            held = sum(
                (
                    Decimal(row["estimated_cost_inr"])
                    for row in reserved_rows
                ),
                Decimal("0"),
            )

            if budget > 0 and spent + held + estimate > budget:
                raise BudgetExceededError(
                    "Team budget would be exceeded by this request."
                )

            connection.execute(
                """
                INSERT INTO gateway_budget_reservations (
                    reservation_id,
                    team_id,
                    estimated_cost_inr,
                    status,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, 'reserved', ?, ?)
                """,
                (
                    reservation_id,
                    team_id,
                    str(estimate),
                    now,
                    now,
                ),
            )

        return reservation_id

    def settle_budget_reservation(
        self,
        reservation_id: str,
        team_id: str,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_inr: Decimal | str | int | float,
    ) -> dict[str, Any]:
        """Atomically reconcile a reservation owned by the specified team."""
        if not isinstance(team_id, str) or not team_id.strip():
            raise ValueError("A valid team ID is required.")
        if not isinstance(provider, str) or not provider.strip():
            raise ValueError("Provider is required.")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Model is required.")

        for field_name, value in (
            ("prompt_tokens", prompt_tokens),
            ("completion_tokens", completion_tokens),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer.")

        actual_cost = self._validated_money(cost_inr)
        total_tokens = prompt_tokens + completion_tokens
        now = utc_iso()
        usage_id = f"usage_{uuid.uuid4().hex}"

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")

            reservation = connection.execute(
                """
                SELECT team_id, status
                FROM gateway_budget_reservations
                WHERE reservation_id = ?
                  AND team_id = ?
                """,
                (reservation_id, team_id),
            ).fetchone()

            if reservation is None:
                raise ValueError("Budget reservation not found for team.")

            if reservation["status"] != "reserved":
                raise ValueError(
                    "Only an active reservation can be reconciled."
                )

            connection.execute(
                """
                INSERT INTO gateway_usage_ledger (
                    usage_id,
                    reservation_id,
                    team_id,
                    provider,
                    model,
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    cost_inr,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    usage_id,
                    reservation_id,
                    reservation["team_id"],
                    provider.strip().lower(),
                    model.strip(),
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    str(actual_cost),
                    now,
                ),
            )

            connection.execute(
                """
                UPDATE gateway_budget_reservations
                SET status = 'reconciled',
                    updated_at = ?
                WHERE reservation_id = ?
                  AND team_id = ?
                  AND status = 'reserved'
                """,
                (now, reservation_id, team_id),
            )

        return {
            "usage_id": usage_id,
            "reservation_id": reservation_id,
            "team_id": reservation["team_id"],
            "provider": provider.strip().lower(),
            "model": model.strip(),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cost_inr": str(actual_cost),
        }

    def release_budget_reservation(
        self,
        reservation_id: str,
        team_id: str,
    ) -> bool:
        """Release an active reservation owned by the specified team."""
        if not isinstance(team_id, str) or not team_id.strip():
            raise ValueError("A valid team ID is required.")
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE gateway_budget_reservations
                SET status = 'released',
                    updated_at = ?
                WHERE reservation_id = ?
                  AND team_id = ?
                  AND status = 'reserved'
                """,
                (utc_iso(), reservation_id, team_id),
            )
            return cursor.rowcount == 1

    def mark_budget_reservation_unresolved(
        self,
        reservation_id: str,
        team_id: str,
    ) -> bool:
        """
        Retain the reservation when a provider succeeded but reliable
        token usage was unavailable. It must not be silently released.
        The reservation must belong to the specified team.
        """
        if not isinstance(team_id, str) or not team_id.strip():
            raise ValueError("A valid team ID is required.")
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE gateway_budget_reservations
                SET status = 'unresolved',
                    updated_at = ?
                WHERE reservation_id = ?
                  AND team_id = ?
                  AND status = 'reserved'
                """,
                (utc_iso(), reservation_id, team_id),
            )
            return cursor.rowcount == 1

    def get_team_budget_summary(self, team_id: str) -> dict[str, Any]:
        """Return settled spend and currently held reservations."""
        with self._connect() as connection:
            team = connection.execute(
                """
                SELECT budget_inr
                FROM gateway_teams
                WHERE team_id = ?
                """,
                (team_id,),
            ).fetchone()

            if team is None:
                raise ValueError("Team not found.")

            ledger_rows = connection.execute(
                """
                SELECT cost_inr
                FROM gateway_usage_ledger
                WHERE team_id = ?
                """,
                (team_id,),
            ).fetchall()

            reservation_rows = connection.execute(
                """
                SELECT estimated_cost_inr
                FROM gateway_budget_reservations
                WHERE team_id = ?
                  AND status IN ('reserved', 'unresolved')
                """,
                (team_id,),
            ).fetchall()

        spent = sum(
            (Decimal(row["cost_inr"]) for row in ledger_rows),
            Decimal("0"),
        )
        held = sum(
            (
                Decimal(row["estimated_cost_inr"])
                for row in reservation_rows
            ),
            Decimal("0"),
        )
        budget = Decimal(str(team["budget_inr"]))

        return {
            "team_id": team_id,
            "budget_inr": str(budget),
            "spent_inr": str(spent),
            "reserved_inr": str(held),
            "remaining_inr": (
                None if budget == 0 else str(max(Decimal("0"), budget - spent - held))
            ),
            "unlimited": budget == 0,
        }

sqlite_gateway_store = SQLiteGatewayStore()


# Select gateway storage from DATABASE_BACKEND. SQLite remains available.
from app.core.config import DATABASE_BACKEND

if DATABASE_BACKEND == "postgres":
    from app.gateway.postgres_store import PostgresGatewayStore
    gateway_store = PostgresGatewayStore()
else:
    gateway_store = sqlite_gateway_store
