from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class ChatSessionCreate(BaseModel):
    title: Optional[str] = Field(default=None, max_length=200)


class ChatSessionPublic(BaseModel):
    id: int
    user_id: int
    title: Optional[str] = None
    created_at: datetime


class ChatMessageCreate(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)
    metadata: Optional[dict[str, Any]] = None


class ChatMessagePublic(BaseModel):
    id: int
    session_id: int
    role: str
    content: str
    metadata: Optional[dict[str, Any]] = None
    created_at: datetime


class ChatAIRequest(BaseModel):
    content: str = Field(min_length=1)


class ChatAICompletePublic(BaseModel):
    user_message: ChatMessagePublic
    assistant_message: ChatMessagePublic
