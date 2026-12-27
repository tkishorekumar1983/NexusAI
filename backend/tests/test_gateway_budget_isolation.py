from decimal import Decimal

import pytest

from app.gateway.store import SQLiteGatewayStore


@pytest.fixture
def store(tmp_path):
    instance = SQLiteGatewayStore(tmp_path / "budget_isolation.db")
    instance.initialize()
    return instance


def make_team(store, name):
    return store.create_team(name=name, rpm=60, budget_inr=1000)["team"]["team_id"]


def reserve(store, team_id):
    return store.reserve_budget(team_id, Decimal("10"))


def assert_held(store, team_id):
    summary = store.get_team_budget_summary(team_id)
    assert Decimal(summary["spent_inr"]) == Decimal("0")
    assert Decimal(summary["reserved_inr"]) == Decimal("10")


def test_other_team_cannot_settle_reservation(store):
    a, b = make_team(store, "Settlement A"), make_team(store, "Settlement B")
    rid = reserve(store, a)
    with pytest.raises(ValueError, match="not found for team"):
        store.settle_budget_reservation(rid, b, "gemini", "gemini-3.5-flash-lite", 10, 5, Decimal("2"))
    assert_held(store, a)
    result = store.settle_budget_reservation(rid, a, "gemini", "gemini-3.5-flash-lite", 10, 5, Decimal("2"))
    assert result["team_id"] == a


def test_other_team_cannot_release_reservation(store):
    a, b = make_team(store, "Release A"), make_team(store, "Release B")
    rid = reserve(store, a)
    assert store.release_budget_reservation(rid, b) is False
    assert_held(store, a)
    assert store.release_budget_reservation(rid, a) is True


def test_other_team_cannot_mark_reservation_unresolved(store):
    a, b = make_team(store, "Unresolved A"), make_team(store, "Unresolved B")
    rid = reserve(store, a)
    assert store.mark_budget_reservation_unresolved(rid, b) is False
    assert_held(store, a)
    assert store.mark_budget_reservation_unresolved(rid, a) is True
