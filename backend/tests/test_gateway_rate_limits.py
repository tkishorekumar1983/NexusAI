from concurrent.futures import ThreadPoolExecutor

from app.gateway.store import SQLiteGatewayStore


def create_store(tmp_path):
    store = SQLiteGatewayStore(tmp_path / "rpm_test.db")
    store.initialize()
    created = store.create_team(
        name="RPM Test Team",
        rpm=3,
        budget_inr=0,
    )
    return store, created["team"]["team_id"]


def test_rpm_limit_allows_requests_within_limit(tmp_path):
    store, team_id = create_store(tmp_path)

    for timestamp in (1000, 1001, 1002):
        allowed, retry_after = store.consume_request_slot(
            team_id,
            rpm_limit=3,
            now=timestamp,
        )
        assert allowed is True
        assert retry_after == 0


def test_rpm_limit_rejects_request_above_limit(tmp_path):
    store, team_id = create_store(tmp_path)

    for timestamp in (1000, 1001, 1002):
        store.consume_request_slot(team_id, 3, now=timestamp)

    allowed, retry_after = store.consume_request_slot(
        team_id,
        rpm_limit=3,
        now=1003,
    )

    assert allowed is False
    assert retry_after > 0


def test_rpm_limit_resets_after_rolling_window(tmp_path):
    store, team_id = create_store(tmp_path)

    for timestamp in (1000, 1001, 1002):
        store.consume_request_slot(team_id, 3, now=timestamp)

    allowed, retry_after = store.consume_request_slot(
        team_id,
        rpm_limit=3,
        now=1061,
    )

    assert allowed is True
    assert retry_after == 0


def test_rpm_limits_are_isolated_between_teams(tmp_path):
    store = SQLiteGatewayStore(tmp_path / "rpm_isolation.db")
    store.initialize()

    team_a = store.create_team(name="RPM Team A", rpm=1)
    team_b = store.create_team(name="RPM Team B", rpm=1)

    allowed_a, _ = store.consume_request_slot(
        team_a["team"]["team_id"], 1, now=1000
    )
    allowed_b, _ = store.consume_request_slot(
        team_b["team"]["team_id"], 1, now=1000
    )

    assert allowed_a is True
    assert allowed_b is True


def test_concurrent_requests_cannot_exceed_rpm_limit(tmp_path):
    store, team_id = create_store(tmp_path)

    def make_request(_):
        return store.consume_request_slot(
            team_id,
            rpm_limit=3,
            now=2000,
        )[0]

    with ThreadPoolExecutor(max_workers=12) as executor:
        results = list(executor.map(make_request, range(12)))

    assert sum(results) == 3
