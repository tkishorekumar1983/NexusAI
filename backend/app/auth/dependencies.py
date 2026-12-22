
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import InvalidTokenError

from app.auth.security import decode_access_token
from app.auth.store import sqlite_user_store


bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
):
    """Validate the JWT and retrieve the current active user."""

    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication credentials.",
        headers={"WWW-Authenticate": "Bearer"},
    )

    if credentials is None or credentials.scheme.lower() != "bearer":
        raise unauthorized

    try:
        payload = decode_access_token(credentials.credentials)
    except InvalidTokenError:
        raise unauthorized

    user = sqlite_user_store.get_user_by_id(payload["sub"])

    if user is None or not user["is_active"]:
        raise unauthorized

    return {
        "user_id": user["user_id"],
        "email": user["email"],
        "role": user["role"],
        "is_active": bool(user["is_active"]),
    }


def require_admin(
    current_user: dict = Depends(get_current_user),
):
    """Allow access only to users with the current admin role."""

    if current_user["role"] != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator privileges required.",
        )

    return current_user
