from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from passlib.context import CryptContext

from app.core.config import settings
from app.database.mongodb import get_db

# Dùng pbkdf2_sha256 để tránh lỗi bcrypt trên một số môi trường,
# đồng thời không bị giới hạn 72 bytes cho mật khẩu.
pwd_context = CryptContext(schemes=["pbkdf2_sha256"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login")


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    return pwd_context.verify(password, password_hash)


def _create_token(subject: str, expires_delta: timedelta, token_type: str, extra: dict[str, Any] | None = None) -> str:
    now = datetime.now(timezone.utc)
    expire = now + expires_delta

    payload: dict[str, Any] = {
        "sub": subject,
        "iat": int(now.timestamp()),
        "exp": int(expire.timestamp()),
        "type": token_type,
    }
    if extra:
        payload.update(extra)

    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def create_access_token(subject: str, extra: dict[str, Any] | None = None) -> str:
    return _create_token(
        subject,
        timedelta(minutes=settings.access_token_expire_minutes),
        "access",
        extra,
    )


def create_refresh_token(subject: str, extra: dict[str, Any] | None = None) -> str:
    return _create_token(
        subject,
        timedelta(minutes=settings.refresh_token_expire_minutes),
        "refresh",
        extra,
    )


def _unauthorized(detail: str = "Could not validate credentials") -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={"message": detail},
        headers={"WWW-Authenticate": "Bearer"},
    )


async def get_current_user(token: str = Depends(oauth2_scheme)) -> dict[str, Any]:
    try:
        payload = jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
        sub = payload.get("sub")
        token_type = payload.get("type", "access")
        if not sub:
            raise _unauthorized()
        if token_type != "access":
            raise _unauthorized("Invalid access token")
        user_id = int(sub)
    except (JWTError, ValueError):
        raise _unauthorized()

    db = get_db()
    user = await db.users.find_one({"id": user_id})
    if not user:
        raise _unauthorized("User not found")
    return user


async def get_current_user_id(user: dict[str, Any] = Depends(get_current_user)) -> int:
    return int(user["id"])


async def get_user_id_from_refresh_token(refresh_token: str) -> int:
    try:
        payload = jwt.decode(refresh_token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
        sub = payload.get("sub")
        if not sub or payload.get("type") != "refresh":
            raise _unauthorized("Invalid refresh token")
        user_id = int(sub)
    except (JWTError, ValueError):
        raise _unauthorized("Invalid refresh token")

    db = get_db()
    user = await db.users.find_one({"id": user_id})
    if not user:
        raise _unauthorized("User not found")
    return user_id

