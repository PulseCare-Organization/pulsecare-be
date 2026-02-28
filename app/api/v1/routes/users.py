from __future__ import annotations

from fastapi import APIRouter, Depends
from datetime import date, datetime, timezone

from app.database.mongodb import get_db
from app.models.common import ErrorResponse, Response
from app.models.users import UserPublic, UserUpdate
from app.services.security import get_current_user, get_current_user_id

router = APIRouter(
    responses={
        401: {
            "model": ErrorResponse,
            "description": "Lỗi không có quyền truy cập (Unauthorized). Cần truyền chuỗi JWT Token hợp lệ vào header `Authorization: Bearer <token>`.",
            "content": {"application/json": {"example": {"message": "Unauthorized"}}},
        },
    }
)


@router.get(
    "/me",
    response_model=Response[UserPublic],
    summary="Lấy thông tin tài khoản hiện tại",
)
async def me(user=Depends(get_current_user)) -> Response[UserPublic]:
    user.pop("_id", None)
    user.pop("password_hash", None)
    return Response(message="Get profile successfully", data=UserPublic(**user))


@router.put(
    "/me",
    response_model=Response[UserPublic],
    summary="Cập nhật hồ sơ người dùng hiện tại",
)
async def update_me(payload: UserUpdate, user_id: int = Depends(get_current_user_id)) -> Response[UserPublic]:
    db = get_db()
    update_raw = {k: v for k, v in payload.model_dump().items() if v is not None}
    update: dict = {}
    for key, value in update_raw.items():
        if key == "dob" and isinstance(value, date):
            update[key] = datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
        else:
            update[key] = value
    if update:
        await db.users.update_one({"id": user_id}, {"$set": update})
    user = await db.users.find_one({"id": user_id})
    user.pop("_id", None)
    user.pop("password_hash", None)
    return Response(message="Update profile successfully", data=UserPublic(**user))

