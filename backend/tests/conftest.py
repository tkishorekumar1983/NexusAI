
import pytest

from app.main import app
from app.auth.dependencies import get_current_user, require_admin
from app.gateway.authentication import get_gateway_identity


@pytest.fixture(autouse=True)
def override_authentication_for_api_tests(request):
    """Provide test-only authentication for ordinary API tests."""

    # Dedicated security tests must exercise real authentication.
    if request.node.path.name in {
        "test_auth_security.py",
        "test_gateway_api_keys.py",
    }:
        yield
        return

    original_overrides = app.dependency_overrides.copy()

    test_user = {
        "user_id": "test-user-001",
        "email": "user@example.test",
        "role": "user",
        "is_active": True,
    }

    test_admin = {
        "user_id": "test-admin-001",
        "email": "admin@example.test",
        "role": "admin",
        "is_active": True,
    }

    app.dependency_overrides[get_current_user] = lambda: test_user
    app.dependency_overrides[get_gateway_identity] = lambda: test_user
    app.dependency_overrides[require_admin] = lambda: test_admin

    try:
        yield
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(original_overrides)
