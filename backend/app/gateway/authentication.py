from fastapi import Depends, HTTPException, status
from fastapi.security import (
    HTTPAuthorizationCredentials,
    HTTPBearer,
)

from app.auth.dependencies import get_current_user
from app.gateway.store import (
    API_KEY_PREFIX,
    sqlite_gateway_store,
)


gateway_bearer_scheme = HTTPBearer(auto_error=False)


def get_gateway_identity(
    credentials: HTTPAuthorizationCredentials | None = Depends(
        gateway_bearer_scheme
    ),
) -> dict:
    """
    Authenticate NexusAI gateway requests using either:

    1. Existing application JWT access tokens.
    2. NexusAI team API keys beginning with nxs_live_.
    """

    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication credentials.",
        headers={"WWW-Authenticate": "Bearer"},
    )

    if credentials is None:
        raise unauthorized

    if credentials.scheme.lower() != "bearer":
        raise unauthorized

    token = credentials.credentials

    if not token:
        raise unauthorized

    # NexusAI team API-key authentication.
    if token.startswith(API_KEY_PREFIX):
        identity = sqlite_gateway_store.authenticate_api_key(token)

        if identity is None:
            raise unauthorized

        return identity

    # Preserve existing JWT authentication.
    return get_current_user(credentials)
