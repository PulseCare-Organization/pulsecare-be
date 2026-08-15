from __future__ import annotations

from datetime import date, datetime, timezone

from fastapi import APIRouter, Depends, Form, HTTPException, status
from pymongo.errors import DuplicateKeyError

from app.database.counters import next_sequence
from app.database.mongodb import get_db
from app.models.common import ErrorResponse, Response
from app.models.users import (
    LoginResponse,
    RefreshTokenRequest,
    TokenResponse,
    UserCreate,
    UserPublic,
)
from app.services.security import (
    create_access_token,
    create_refresh_token,
    get_user_id_from_refresh_token,
    hash_password,
    verify_password,
)


class LoginForm:
    """Custom form chỉ expose username và password, ẩn các trường thừa của OAuth2."""

    def __init__(
        self,
        username: str = Form(..., description="Email của người dùng"),
        password: str = Form(..., description="Mật khẩu"),
    ) -> None:
        self.username = username
        self.password = password

router = APIRouter(
    responses={
        400: {
            "model": ErrorResponse,
            "description": "Lỗi thông tin đầu vào (Bad Request). Ví dụ: sai email/mật khẩu khi đăng nhập, hoặc điền thiếu thông tin yêu cầu.",
            "content": {"application/json": {"example": {"message": "Bad Request"}}},
        },
        401: {
            "model": ErrorResponse,
            "description": "Lỗi chưa xác thực (Unauthorized). Ví dụ: Access Token không được cung cấp hoặc đã bị vô hiệu.",
            "content": {"application/json": {"example": {"message": "Unauthorized"}}},
        },
        409: {
            "model": ErrorResponse,
            "description": "Lỗi xung đột dữ liệu (Conflict). Xảy ra khi đăng ký tài khoản mới mà email đó đã tồn tại trong hệ thống.",
            "content": {"application/json": {"example": {"message": "Conflict"}}},
        },
    }
)


@router.post(
    "/register",
    response_model=Response[UserPublic],
    status_code=status.HTTP_201_CREATED,
    summary="Đăng ký tài khoản người dùng",
    responses={
        409: {
            "model": ErrorResponse,
            "description": "Conflict",
            "content": {
                "application/json": {
                    "example": {"message": "Email already exists"}
                }
            },
        }
    },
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
    response_model=LoginResponse,
    summary="Đăng nhập, trả về access token",
    responses={
        400: {
            "model": ErrorResponse,
            "description": "Bad Request",
            "content": {
                "application/json": {
                    "example": {"message": "Incorrect email or password"}
                }
            },
        }
    },
)
async def login(form_data: LoginForm = Depends()) -> LoginResponse:
    db = get_db()
    user = await db.users.find_one({"email": form_data.username})
    if not user or not verify_password(form_data.password, user["password_hash"]):
        raise HTTPException(
            status_code=400,
            detail={"message": "Incorrect email or password"},
        )

    access_token = create_access_token(subject=str(user["id"]))
    refresh_token = create_refresh_token(subject=str(user["id"]))
    t_resp = TokenResponse(access_token=access_token, refresh_token=refresh_token)
    return LoginResponse(
        message="Login successfully",
        data=t_resp,
        access_token=t_resp.access_token,
        refresh_token=t_resp.refresh_token,
        token_type=t_resp.token_type,
    )


@router.post(
    "/refresh",
    response_model=LoginResponse,
    summary="Làm mới access token bằng refresh token",
    responses={
        401: {
            "model": ErrorResponse,
            "description": "Unauthorized",
            "content": {
                "application/json": {
                    "example": {"message": "Invalid refresh token"}
                }
            },
        }
    },
)
async def refresh(payload: RefreshTokenRequest) -> LoginResponse:
    user_id = await get_user_id_from_refresh_token(payload.refresh_token)
    access_token = create_access_token(subject=str(user_id))
    refresh_token = create_refresh_token(subject=str(user_id))
    t_resp = TokenResponse(access_token=access_token, refresh_token=refresh_token)
    return LoginResponse(
        message="Refresh token successfully",
        data=t_resp,
        access_token=t_resp.access_token,
        refresh_token=t_resp.refresh_token,
        token_type=t_resp.token_type,
    )

