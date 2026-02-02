from __future__ import annotations

from datetime import date, datetime
from typing import Optional

from pydantic import BaseModel, EmailStr, Field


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


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=6, max_length=200)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"

