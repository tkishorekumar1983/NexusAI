'''PostgreSQL implementation for NexusAI gateway persistence.'''
import json
import math
import secrets
import uuid
from contextlib import contextmanager
from datetime import timedelta
from decimal import Decimal
from typing import Any, Iterator

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.core.config import DATABASE_URL
from app.gateway.store import (
    API_KEY_PREFIX, BudgetExceededError, SQLiteGatewayStore, hash_api_key, utc_now
)


class PostgresGatewayStore:
    def __init__(self, database_url: str | None = None):
        self.database_url = (database_url or DATABASE_URL).strip()
        if not self.database_url:
            raise RuntimeError("DATABASE_URL is required for PostgreSQL gateway storage.")

        # Ensure gateway tables exist before the store is used.
        self.initialize()

    @contextmanager
    def _connect(self) -> Iterator[psycopg.Connection]:
        with psycopg.connect(self.database_url, connect_timeout=10, row_factory=dict_row) as conn:
            yield conn

    def initialize(self) -> None:
        statements = [
            '''
            CREATE TABLE IF NOT EXISTS gateway_teams (
                team_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                rpm_limit INTEGER NOT NULL DEFAULT 60 CHECK (rpm_limit BETWEEN 1 AND 100000),
                budget_inr NUMERIC(20,6) NOT NULL DEFAULT 0 CHECK (budget_inr >= 0),
                routing_policy TEXT NOT NULL DEFAULT 'balanced'
                    CHECK (routing_policy IN ('balanced','cheapest','fastest','quality')),
                blocked_topics_json JSONB NOT NULL DEFAULT '[]'::jsonb,
                is_active BOOLEAN NOT NULL DEFAULT TRUE,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            ''',
            'CREATE UNIQUE INDEX IF NOT EXISTS idx_gateway_teams_name ON gateway_teams (LOWER(name))',
            '''
            CREATE TABLE IF NOT EXISTS gateway_api_keys (
                key_id TEXT PRIMARY KEY,
                team_id TEXT NOT NULL REFERENCES gateway_teams(team_id) ON DELETE CASCADE,
                name TEXT NOT NULL DEFAULT 'Default key',
                key_prefix TEXT NOT NULL,
                key_hash TEXT NOT NULL UNIQUE,
                created_at TIMESTAMPTZ NOT NULL,
                expires_at TIMESTAMPTZ,
                revoked_at TIMESTAMPTZ,
                last_used_at TIMESTAMPTZ
            )
            ''',
            'CREATE INDEX IF NOT EXISTS idx_gateway_api_keys_team ON gateway_api_keys(team_id)',
            '''
            CREATE TABLE IF NOT EXISTS gateway_request_events (
                event_id BIGSERIAL PRIMARY KEY,
                team_id TEXT NOT NULL REFERENCES gateway_teams(team_id) ON DELETE CASCADE,
                requested_at DOUBLE PRECISION NOT NULL
            )
            ''',
            'CREATE INDEX IF NOT EXISTS idx_gateway_request_events_team_time ON gateway_request_events(team_id, requested_at)',
            '''
            CREATE TABLE IF NOT EXISTS gateway_budget_reservations (
                reservation_id TEXT PRIMARY KEY,
                team_id TEXT NOT NULL REFERENCES gateway_teams(team_id) ON DELETE CASCADE,
                estimated_cost_inr NUMERIC(24,10) NOT NULL CHECK (estimated_cost_inr >= 0),
                status TEXT NOT NULL CHECK (status IN ('reserved','reconciled','released','unresolved')),
                created_at TIMESTAMPTZ NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL
            )
            ''',
            'CREATE INDEX IF NOT EXISTS idx_gateway_budget_reservations_team_status ON gateway_budget_reservations(team_id, status)',
            '''
            CREATE TABLE IF NOT EXISTS gateway_usage_ledger (
                usage_id TEXT PRIMARY KEY,
                reservation_id TEXT NOT NULL UNIQUE REFERENCES gateway_budget_reservations(reservation_id),
                team_id TEXT NOT NULL REFERENCES gateway_teams(team_id) ON DELETE CASCADE,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                prompt_tokens BIGINT NOT NULL CHECK (prompt_tokens >= 0),
                completion_tokens BIGINT NOT NULL CHECK (completion_tokens >= 0),
                total_tokens BIGINT NOT NULL CHECK (total_tokens >= 0),
                cost_inr NUMERIC(24,10) NOT NULL CHECK (cost_inr >= 0),
                created_at TIMESTAMPTZ NOT NULL
            )
            ''',
            'CREATE INDEX IF NOT EXISTS idx_gateway_usage_ledger_team_time ON gateway_usage_ledger(team_id, created_at)',
        ]
        with self._connect() as conn:
            for statement in statements:
                conn.execute(statement)

    @staticmethod
    def _validate_team_settings(name, rpm, budget_inr, routing_policy, blocked_topics):
        return SQLiteGatewayStore._validate_team_settings(
            name, rpm, budget_inr, routing_policy, blocked_topics
        )

    @staticmethod
    def _validated_money(value):
        return SQLiteGatewayStore._validated_money(value)

    @staticmethod
    def _topics(value) -> list[str]:
        if isinstance(value, list):
            return value
        if isinstance(value, str):
            try:
                result = json.loads(value)
                return result if isinstance(result, list) else []
            except (TypeError, ValueError):
                return []
        return []

    @staticmethod
    def _iso(value):
        return value.isoformat() if hasattr(value, "isoformat") else value

    def create_team(
        self, name: str, rpm: int = 60, budget_inr: float = 0,
        blocked_topics: list[str] | None = None, routing_policy: str = "balanced",
        key_name: str = "Default key", expires_in_days: int | None = None,
    ) -> dict[str, Any]:
        if not isinstance(key_name, str) or not key_name.strip():
            raise ValueError("API key name is required.")
        if len(key_name.strip()) > 120:
            raise ValueError("API key name is too long.")
        if expires_in_days is not None and (
            isinstance(expires_in_days, bool) or not isinstance(expires_in_days, int)
            or not 1 <= expires_in_days <= 3650
        ):
            raise ValueError("Key expiry must be between 1 and 3650 days.")
        n, rpm_value, budget, policy, topics = self._validate_team_settings(
            name, rpm, budget_inr, routing_policy, [] if blocked_topics is None else blocked_topics
        )
        team_id = f"team_{secrets.token_hex(12)}"
        key_id = f"key_{secrets.token_hex(12)}"
        raw_key = API_KEY_PREFIX + secrets.token_urlsafe(32)
        prefix = raw_key[:len(API_KEY_PREFIX) + 8]
        now = utc_now()
        expires = now + timedelta(days=expires_in_days) if expires_in_days else None
        try:
            with self._connect() as conn:
                conn.execute(
                    '''INSERT INTO gateway_teams
                    (team_id,name,rpm_limit,budget_inr,routing_policy,blocked_topics_json)
                    VALUES (%s,%s,%s,%s,%s,%s)''',
                    (team_id, n, rpm_value, budget, policy, Jsonb(topics)),
                )
                conn.execute(
                    '''INSERT INTO gateway_api_keys
                    (key_id,team_id,name,key_prefix,key_hash,created_at,expires_at)
                    VALUES (%s,%s,%s,%s,%s,%s,%s)''',
                    (key_id, team_id, key_name.strip(), prefix, hash_api_key(raw_key), now, expires),
                )
        except psycopg.errors.UniqueViolation as exc:
            raise ValueError("Team name already exists or team creation failed.") from exc
        return {
            "team": {"team_id": team_id, "name": n, "rpm_limit": rpm_value,
                     "budget_inr": budget, "routing_policy": policy,
                     "blocked_topics": topics, "is_active": True},
            "api_key": raw_key,
            "key": {"key_id": key_id, "name": key_name.strip(),
                    "key_prefix": prefix, "expires_at": self._iso(expires)},
        }

    def get_team(self, team_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute('SELECT * FROM gateway_teams WHERE team_id=%s', (team_id,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["budget_inr"] = float(result["budget_inr"])
        result["is_active"] = bool(result["is_active"])
        result["created_at"] = self._iso(result["created_at"])
        result["blocked_topics"] = self._topics(result.pop("blocked_topics_json", []))
        return result

    def authenticate_api_key(self, api_key: str) -> dict[str, Any] | None:
        if not isinstance(api_key, str) or not api_key.startswith(API_KEY_PREFIX) or len(api_key) > 200:
            return None
        with self._connect() as conn:
            row = conn.execute(
                '''SELECT k.key_id,k.team_id,k.name AS key_name,k.key_prefix,k.expires_at,
                k.revoked_at,t.name AS team_name,t.rpm_limit,t.budget_inr,t.routing_policy,
                t.blocked_topics_json,t.is_active AS team_is_active
                FROM gateway_api_keys k JOIN gateway_teams t ON t.team_id=k.team_id
                WHERE k.key_hash=%s''',
                (hash_api_key(api_key),),
            ).fetchone()
            if row is None or row["revoked_at"] is not None or not row["team_is_active"]:
                return None
            if row["expires_at"] is not None and row["expires_at"] <= utc_now():
                return None
            conn.execute('UPDATE gateway_api_keys SET last_used_at=%s WHERE key_id=%s',
                         (utc_now(), row["key_id"]))
        return {
            "auth_type": "api_key", "team_id": row["team_id"], "team_name": row["team_name"],
            "key_id": row["key_id"], "key_name": row["key_name"], "rpm_limit": row["rpm_limit"],
            "budget_inr": float(row["budget_inr"]), "routing_policy": row["routing_policy"],
            "blocked_topics": self._topics(row["blocked_topics_json"]),
        }

    def consume_request_slot(self, team_id: str, rpm_limit: int, window_seconds: int = 60,
                             now: float | None = None) -> tuple[bool, int]:
        if not isinstance(team_id, str) or not team_id.strip():
            raise ValueError("A valid team ID is required.")
        if isinstance(rpm_limit, bool) or not isinstance(rpm_limit, int) or rpm_limit < 1:
            raise ValueError("RPM limit must be a positive integer.")
        if isinstance(window_seconds, bool) or not isinstance(window_seconds, int) or window_seconds < 1:
            raise ValueError("Window must be a positive integer.")
        current = utc_now().timestamp() if now is None else float(now)
        if not math.isfinite(current):
            raise ValueError("Request timestamp must be finite.")
        cutoff = current - window_seconds
        with self._connect() as conn:
            team = conn.execute('SELECT team_id FROM gateway_teams WHERE team_id=%s FOR UPDATE',
                                (team_id,)).fetchone()
            if team is None:
                raise ValueError("Team not found.")
            conn.execute('DELETE FROM gateway_request_events WHERE team_id=%s AND requested_at <= %s',
                         (team_id, cutoff))
            row = conn.execute(
                '''SELECT COUNT(*) AS request_count, MIN(requested_at) AS oldest_request
                FROM gateway_request_events WHERE team_id=%s AND requested_at > %s''',
                (team_id, cutoff),
            ).fetchone()
            if row["request_count"] >= rpm_limit:
                retry = max(1, math.ceil(window_seconds - (current - row["oldest_request"])))
                return False, retry
            conn.execute('INSERT INTO gateway_request_events(team_id,requested_at) VALUES(%s,%s)',
                         (team_id, current))
        return True, 0

    def revoke_api_key(self, key_id: str, team_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                '''UPDATE gateway_api_keys SET revoked_at=%s
                WHERE key_id=%s AND team_id=%s AND revoked_at IS NULL''',
                (utc_now(), key_id, team_id),
            )
            return cur.rowcount == 1

    def list_api_keys(self, team_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                '''SELECT key_id,team_id,name,key_prefix,created_at,expires_at,revoked_at,last_used_at
                FROM gateway_api_keys WHERE team_id=%s ORDER BY created_at DESC''',
                (team_id,),
            ).fetchall()
        return [{k: self._iso(v) for k, v in dict(row).items()} for row in rows]

    def reserve_budget(self, team_id: str, estimated_cost_inr: Decimal | str | int | float) -> str:
        if not isinstance(team_id, str) or not team_id.strip():
            raise ValueError("A valid team ID is required.")
        estimate = self._validated_money(estimated_cost_inr)
        reservation_id = f"res_{uuid.uuid4().hex}"
        now = utc_now()
        with self._connect() as conn:
            team = conn.execute('SELECT budget_inr FROM gateway_teams WHERE team_id=%s FOR UPDATE',
                                (team_id,)).fetchone()
            if team is None:
                raise ValueError("Team not found.")
            spent = conn.execute(
                'SELECT COALESCE(SUM(cost_inr),0) AS amount FROM gateway_usage_ledger WHERE team_id=%s',
                (team_id,),
            ).fetchone()["amount"]
            held = conn.execute(
                '''SELECT COALESCE(SUM(estimated_cost_inr),0) AS amount
                FROM gateway_budget_reservations WHERE team_id=%s
                AND status IN ('reserved','unresolved')''',
                (team_id,),
            ).fetchone()["amount"]
            budget = Decimal(str(team["budget_inr"]))
            if budget > 0 and Decimal(str(spent)) + Decimal(str(held)) + estimate > budget:
                raise BudgetExceededError("Team budget would be exceeded by this request.")
            conn.execute(
                '''INSERT INTO gateway_budget_reservations
                (reservation_id,team_id,estimated_cost_inr,status,created_at,updated_at)
                VALUES (%s,%s,%s,'reserved',%s,%s)''',
                (reservation_id, team_id, estimate, now, now),
            )
        return reservation_id

    def settle_budget_reservation(self, reservation_id: str, team_id: str, provider: str,
                                  model: str, prompt_tokens: int, completion_tokens: int,
                                  cost_inr: Decimal | str | int | float) -> dict[str, Any]:
        if not isinstance(team_id, str) or not team_id.strip():
            raise ValueError("A valid team ID is required.")
        if not isinstance(provider, str) or not provider.strip():
            raise ValueError("Provider is required.")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Model is required.")
        for field, value in (("prompt_tokens", prompt_tokens), ("completion_tokens", completion_tokens)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field} must be a non-negative integer.")
        actual = self._validated_money(cost_inr)
        now = utc_now()
        usage_id = f"usage_{uuid.uuid4().hex}"
        with self._connect() as conn:
            reservation = conn.execute(
                '''SELECT team_id,status FROM gateway_budget_reservations
                WHERE reservation_id=%s AND team_id=%s FOR UPDATE''',
                (reservation_id, team_id),
            ).fetchone()
            if reservation is None:
                raise ValueError("Budget reservation not found for team.")
            if reservation["status"] != "reserved":
                raise ValueError("Only an active reservation can be reconciled.")
            conn.execute(
                '''INSERT INTO gateway_usage_ledger
                (usage_id,reservation_id,team_id,provider,model,prompt_tokens,completion_tokens,
                 total_tokens,cost_inr,created_at)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)''',
                (usage_id, reservation_id, team_id, provider.strip().lower(), model.strip(),
                 prompt_tokens, completion_tokens, prompt_tokens + completion_tokens, actual, now),
            )
            conn.execute(
                '''UPDATE gateway_budget_reservations SET status='reconciled',updated_at=%s
                WHERE reservation_id=%s AND team_id=%s AND status='reserved' ''',
                (now, reservation_id, team_id),
            )
        return {"usage_id": usage_id, "reservation_id": reservation_id, "team_id": team_id,
                "provider": provider.strip().lower(), "model": model.strip(),
                "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens, "cost_inr": str(actual)}

    def release_budget_reservation(self, reservation_id: str, team_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                '''UPDATE gateway_budget_reservations SET status='released',updated_at=%s
                WHERE reservation_id=%s AND team_id=%s AND status='reserved' ''',
                (utc_now(), reservation_id, team_id),
            )
            return cur.rowcount == 1

    def mark_budget_reservation_unresolved(self, reservation_id: str, team_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                '''UPDATE gateway_budget_reservations SET status='unresolved',updated_at=%s
                WHERE reservation_id=%s AND team_id=%s AND status='reserved' ''',
                (utc_now(), reservation_id, team_id),
            )
            return cur.rowcount == 1

    def get_team_budget_summary(self, team_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            team = conn.execute('SELECT budget_inr FROM gateway_teams WHERE team_id=%s',
                                (team_id,)).fetchone()
            if team is None:
                raise ValueError("Team not found.")
            spent = conn.execute(
                'SELECT COALESCE(SUM(cost_inr),0) AS amount FROM gateway_usage_ledger WHERE team_id=%s',
                (team_id,),
            ).fetchone()["amount"]
            held = conn.execute(
                '''SELECT COALESCE(SUM(estimated_cost_inr),0) AS amount
                FROM gateway_budget_reservations WHERE team_id=%s
                AND status IN ('reserved','unresolved')''',
                (team_id,),
            ).fetchone()["amount"]
        budget, spent, held = Decimal(str(team["budget_inr"])), Decimal(str(spent)), Decimal(str(held))
        return {"team_id": team_id, "budget_inr": str(budget), "spent_inr": str(spent),
                "reserved_inr": str(held),
                "remaining_inr": None if budget == 0 else str(max(Decimal("0"), budget-spent-held)),
                "unlimited": budget == 0}
