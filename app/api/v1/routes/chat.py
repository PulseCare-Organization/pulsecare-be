from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.core.config import settings
from app.database.counters import next_sequence
from app.database.mongodb import get_db
from app.models.chat import (
    ChatAICompletePublic,
    ChatAIRequest,
    ChatMessageCreate,
    ChatMessagePublic,
    ChatSessionCreate,
    ChatSessionPublic,
)
from app.models.common import ErrorResponse, PaginatedResponse, Response
from app.services.medical_rag import (
    chat_history_message_fetch_limit,
    pairs_from_db_messages,
    run_medical_rag,
)
from app.services.security import get_current_user_id

logger = logging.getLogger(__name__)

router = APIRouter(
    responses={
        400: {
            "model": ErrorResponse,
            "description": "Lỗi dữ liệu đầu vào không hợp lệ (Bad Request). Ví dụ: payload sai định dạng, thiếu trường bắt buộc, hoặc tham số không hợp lệ.",
            "content": {"application/json": {"example": {"message": "Bad Request"}}},
        },
        401: {
            "model": ErrorResponse,
            "description": "Lỗi không có quyền truy cập (Unauthorized). Nguyên nhân có thể do chưa cung cấp access token, token đã hết hạn, hoặc token không hợp lệ.",
            "content": {"application/json": {"example": {"message": "Unauthorized"}}},
        },
        404: {
            "model": ErrorResponse,
            "description": "Lỗi không tìm thấy tài nguyên (Not Found). Ví dụ: chat session không tồn tại hoặc không thuộc quyền sở hữu của người dùng hiện tại.",
            "content": {"application/json": {"example": {"message": "Not Found"}}},
        },
    }
)


@router.post(
    "/sessions",
    response_model=Response[ChatSessionPublic],
    status_code=status.HTTP_201_CREATED,
    summary="Tạo session chat mới cho người dùng",
)
async def create_session(
    payload: ChatSessionCreate,
    user_id: int = Depends(get_current_user_id),
) -> Response[ChatSessionPublic]:
    db = get_db()
    session_id = await next_sequence(db, "chat_sessions")
    doc = {
        "id": session_id,
        "user_id": user_id,
        "title": payload.title,
        "created_at": datetime.now(timezone.utc),
    }
    await db.chat_sessions.insert_one(doc)
    return Response(message="Create chat session successfully", data=ChatSessionPublic(**doc))


@router.get(
    "/sessions",
    response_model=PaginatedResponse[ChatSessionPublic],
    summary="Danh sách các session chat của người dùng",
)
async def list_sessions(
    user_id: int = Depends(get_current_user_id),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=200),
) -> PaginatedResponse[ChatSessionPublic]:
    db = get_db()

    skip = (page - 1) * page_size

    query = {"user_id": user_id}
    total = await db.chat_sessions.count_documents(query)

    cursor = db.chat_sessions.find(query).sort("created_at", -1).skip(skip).limit(page_size)
    res: list[ChatSessionPublic] = []
    async for s in cursor:
        s.pop("_id", None)
        res.append(ChatSessionPublic(**s))
    return PaginatedResponse(
        message="Get chat sessions successfully",
        data=res,
        total=total,
        page=page,
        page_size=page_size,
    )


@router.post(
    "/sessions/{session_id}/messages",
    response_model=Response[ChatMessagePublic],
    status_code=status.HTTP_201_CREATED,
    summary="Thêm tin nhắn mới vào session",
    responses={
        404: {
            "model": ErrorResponse,
            "description": "Not Found",
            "content": {"application/json": {"example": {"message": "Session not found"}}},
        }
    },
)
async def add_message(
    session_id: int,
    payload: ChatMessageCreate,
    user_id: int = Depends(get_current_user_id),
) -> Response[ChatMessagePublic]:
    db = get_db()
    session = await db.chat_sessions.find_one({"id": session_id, "user_id": user_id})
    if not session:
        raise HTTPException(status_code=404, detail={"message": "Session not found"})

    msg_id = await next_sequence(db, "chat_messages")
    doc = {
        "id": msg_id,
        "session_id": session_id,
        "role": payload.role,
        "content": payload.content,
        "metadata": payload.metadata,
        "created_at": datetime.now(timezone.utc),
    }
    await db.chat_messages.insert_one(doc)
    return Response(message="Add message successfully", data=ChatMessagePublic(**doc))


@router.post(
    "/sessions/{session_id}/messages/ai",
    response_model=Response[ChatAICompletePublic],
    status_code=status.HTTP_201_CREATED,
    summary="Gửi tin nhắn người dùng, truy xuất RAG và trả lời bằng Groq",
    responses={
        404: {
            "model": ErrorResponse,
            "description": "Not Found",
            "content": {"application/json": {"example": {"message": "Session not found"}}},
        },
        503: {
            "model": ErrorResponse,
            "description": "Service Unavailable — thiếu GROQ_API_KEY hoặc RAG chưa sẵn sàng",
            "content": {"application/json": {"example": {"message": "AI chat unavailable"}}},
        },
    },
)
async def add_message_with_ai(
    session_id: int,
    payload: ChatAIRequest,
    user_id: int = Depends(get_current_user_id),
) -> Response[ChatAICompletePublic]:
    if not settings.groq_api_key.strip():
        raise HTTPException(
            status_code=503,
            detail={"message": "Chưa cấu hình GROQ_API_KEY — không thể sinh câu trả lời."},
        )

    db = get_db()
    session = await db.chat_sessions.find_one({"id": session_id, "user_id": user_id})
    if not session:
        raise HTTPException(status_code=404, detail={"message": "Session not found"})

    fetch_n = chat_history_message_fetch_limit()
    cursor = (
        db.chat_messages.find({"session_id": session_id}).sort("created_at", -1).limit(fetch_n)
    )
    prior_newest_first: list[dict] = []
    async for m in cursor:
        m.pop("_id", None)
        prior_newest_first.append(m)
    prior = list(reversed(prior_newest_first))

    history_pairs = pairs_from_db_messages(prior)

    user_msg_id = await next_sequence(db, "chat_messages")
    user_doc = {
        "id": user_msg_id,
        "session_id": session_id,
        "role": "user",
        "content": payload.content,
        "metadata": None,
        "created_at": datetime.now(timezone.utc),
    }
    await db.chat_messages.insert_one(user_doc)

    try:
        reply_text = await asyncio.to_thread(
            run_medical_rag,
            payload.content,
            history_pairs,
        )
    except ValueError as e:
        await db.chat_messages.delete_one({"id": user_msg_id, "session_id": session_id})
        raise HTTPException(status_code=503, detail={"message": str(e)}) from e
    except Exception as e:
        logger.exception("RAG / Groq failed")
        await db.chat_messages.delete_one({"id": user_msg_id, "session_id": session_id})
        raise HTTPException(
            status_code=502,
            detail={"message": "Không tạo được câu trả lời AI. Kiểm tra MongoDB vector và cấu hình RAG."},
        ) from e

    asst_id = await next_sequence(db, "chat_messages")
    asst_doc = {
        "id": asst_id,
        "session_id": session_id,
        "role": "assistant",
        "content": reply_text,
        "metadata": {"source": "rag_groq"},
        "created_at": datetime.now(timezone.utc),
    }
    await db.chat_messages.insert_one(asst_doc)

    return Response(
        message="AI reply created successfully",
        data=ChatAICompletePublic(
            user_message=ChatMessagePublic(**user_doc),
            assistant_message=ChatMessagePublic(**asst_doc),
        ),
    )


@router.get(
    "/sessions/{session_id}/messages",
    response_model=PaginatedResponse[ChatMessagePublic],
    summary="Danh sách tin nhắn trong một session",
    responses={
        404: {
            "model": ErrorResponse,
            "description": "Not Found",
            "content": {"application/json": {"example": {"message": "Session not found"}}},
        }
    },
)
async def list_messages(
    session_id: int,
    user_id: int = Depends(get_current_user_id),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=500),
) -> PaginatedResponse[ChatMessagePublic]:
    db = get_db()
    session = await db.chat_sessions.find_one({"id": session_id, "user_id": user_id})
    if not session:
        raise HTTPException(status_code=404, detail={"message": "Session not found"})

    if page < 1:
        page = 1
    if page_size < 1:
        page_size = 50
    skip = (page - 1) * page_size

    query = {"session_id": session_id}
    total = await db.chat_messages.count_documents(query)

    cursor = db.chat_messages.find(query).sort("created_at", 1).skip(skip).limit(page_size)
    res: list[ChatMessagePublic] = []
    async for m in cursor:
        m.pop("_id", None)
        res.append(ChatMessagePublic(**m))
    return PaginatedResponse(
        message="Get messages successfully",
        data=res,
        total=total,
        page=page,
        page_size=page_size,
    )
