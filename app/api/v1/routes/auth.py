from __future__ import annotations

from datetime import date, datetime, timezone

from fastapi import APIRouter, HTTPException, status
from pymongo.errors import DuplicateKeyError

from app.database.counters import next_sequence
from app.database.mongodb import get_db
from app.models.common import ErrorResponse, Response
from app.models.users import (
    LoginRequest,
    TokenResponse,
    UserCreate,
    UserPublic,
)
from app.services.security import create_access_token, hash_password, verify_password

router = APIRouter(
    responses={
        400: {"model": ErrorResponse, "description": "Bad Request"},
        401: {"model": ErrorResponse, "description": "Unauthorized"},
        409: {"model": ErrorResponse, "description": "Conflict"},
    }
)


@router.post(
    "/register",
    response_model=Response[UserPublic],
    status_code=status.HTTP_201_CREATED,
    summary="Đăng ký tài khoản người dùng",
)
async def register(payload: UserCreate) -> Response[UserPublic]:
    db = get_db()
    existing = await db.users.find_one({"email": payload.email})
    if existing:
        raise HTTPException(status_code=409, detail={"message": "Email already exists"})

    user_id = await next_sequence(db, "users")
    now = datetime.now(timezone.utc)
    dob_dt: datetime | None = None
    if isinstance(payload.dob, date):
        dob_dt = datetime(payload.dob.year, payload.dob.month, payload.dob.day, tzinfo=timezone.utc)
    doc = {
        "id": user_id,
        "email": payload.email,
        "password_hash": hash_password(payload.password),
        "full_name": payload.full_name,
        "gender": payload.gender,
        "dob": dob_dt,
        "weight": payload.weight,
        "height": payload.height,
        "created_at": now,
    }
    try:
        await db.users.insert_one(doc)
    except DuplicateKeyError:
        raise HTTPException(status_code=409, detail={"message": "Email already exists"})
    return Response(message="Register successfully", data=UserPublic(**doc))


@router.post(
    "/login",
    response_model=Response[TokenResponse],
    summary="Đăng nhập, trả về access token",
)
async def login(payload: LoginRequest) -> Response[TokenResponse]:
    db = get_db()
    user = await db.users.find_one({"email": payload.email})
    if not user or not verify_password(payload.password, user["password_hash"]):
        raise HTTPException(
            status_code=400,
            detail={"message": "Incorrect email or password"},
        )

    token = create_access_token(subject=str(user["id"]))
    return Response(message="Login successfully", data=TokenResponse(access_token=token))

