from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class DeviceCreate(BaseModel):
    device_token: str = Field(min_length=8, max_length=200)
    device_name: Optional[str] = Field(default=None, max_length=100)


class DeviceUpdate(BaseModel):
    device_name: Optional[str] = Field(default=None, max_length=100)
    is_active: Optional[bool] = None
    last_seen: Optional[datetime] = None


class DevicePublic(BaseModel):
    id: int
    user_id: int
    device_token: str
    device_name: Optional[str] = None
    is_active: bool = True
    last_seen: Optional[datetime] = None

