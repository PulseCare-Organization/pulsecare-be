from __future__ import annotations

from datetime import date, datetime
from typing import Optional

from pydantic import BaseModel, EmailStr, Field

from app.models.common import Response


class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=6, max_length=200)
    full_name: Optional[str] = None
    gender: Optional[str] = Field(default=None, max_length=10)
    dob: Optional[date] = None
    weight: Optional[float] = Field(default=None, gt=0)
    height: Optional[float] = Field(default=None, gt=0)


class UserUpdate(BaseModel):
    full_name: Optional[str] = None
    gender: Optional[str] = Field(default=None, max_length=10)
    dob: Optional[date] = None
    weight: Optional[float] = Field(default=None, gt=0)
    height: Optional[float] = Field(default=None, gt=0)


class UserPublic(BaseModel):
    id: int
    email: EmailStr
    full_name: Optional[str] = None
    gender: Optional[str] = None
    dob: Optional[date] = None
    weight: Optional[float] = Field(default=None, gt=0)
    height: Optional[float] = Field(default=None, gt=0)
    created_at: datetime




class TokenResponse(BaseModel):
    access_token: str
    refresh_token: Optional[str] = None
    token_type: str = "bearer"


class LoginResponse(Response[TokenResponse]):
    """
    Kế thừa Response[TokenResponse] để API trả về đúng chuẩn Response[T] của project,
    đồng thời khai báo thêm access_token và token_type ở root để Swagger UI có thể
    tự động lấy được token (vì Swagger UI yêu cầu chuẩn OAuth2 cấp cao nhất).
    """
    access_token: str
    refresh_token: Optional[str] = None
    token_type: str = "bearer"


class RefreshTokenRequest(BaseModel):
    refresh_token: str = Field(min_length=1)

