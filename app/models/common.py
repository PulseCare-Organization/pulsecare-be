from __future__ import annotations

from pydantic import BaseModel
from typing import Generic, TypeVar, List, Optional


class ErrorResponse(BaseModel):
    message: str


T = TypeVar("T")


class Response(BaseModel, Generic[T]):
    message: str
    data: Optional[T] = None


class PaginatedResponse(BaseModel, Generic[T]):
    message: str
    data: List[T]
    total: int
    page: int
    page_size: int


