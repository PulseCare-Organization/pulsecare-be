from __future__ import annotations

import os

# Phải chạy trước khi import transformers / sentence_transformers (giảm progress bar + bảng LOAD REPORT).
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import logging
from threading import Lock
from typing import Any

from groq import Groq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_mongodb import MongoDBAtlasVectorSearch
from pymongo import MongoClient
from sentence_transformers import CrossEncoder

from app.core.config import settings

logger = logging.getLogger(__name__)

_MISSING_METADATA_ANSWER = "(không có câu trả lời sẵn trong metadata)"


def _metadata_answer_for_prompt(raw: Any) -> str:
    if raw is None:
        return _MISSING_METADATA_ANSWER
    s = str(raw).strip()
    return s if s else _MISSING_METADATA_ANSWER


def _clip_for_groq(text: str, max_len: int | None = None) -> str:
    cap = max_len if max_len is not None else settings.rag_prompt_max_chars_per_field
    if cap <= 0:
        return text
    text = text.strip()
    if len(text) <= cap:
        return text
    return text[: cap - 1] + "…"


def chat_history_message_fetch_limit() -> int:
    if settings.rag_chat_history_message_limit > 0:
        return settings.rag_chat_history_message_limit
    return max(8, 2 * settings.rag_history_turns + 4)

for _log_name in (
    "transformers",
    "transformers.modeling_utils",
    "sentence_transformers",
    "huggingface_hub",
):
    logging.getLogger(_log_name).setLevel(logging.WARNING)

_rag_lock = Lock()
_embeddings: HuggingFaceEmbeddings | None = None
_reranker: CrossEncoder | None = None
_vector_db: MongoDBAtlasVectorSearch | None = None
_sync_mongo_client: MongoClient | None = None
_groq_client: Groq | None = None
_rag_loaded: bool = False


def _effective_rag_mongodb_url() -> str:
    return settings.rag_mongodb_url or settings.mongodb_url


def _get_sync_mongo_client() -> MongoClient:
    global _sync_mongo_client
    if _sync_mongo_client is None:
        url = _effective_rag_mongodb_url()
        if settings.rag_mongodb_tls_allow_invalid:
            _sync_mongo_client = MongoClient(url, tls=True, tlsAllowInvalidCertificates=True)
        else:
            import certifi

            _sync_mongo_client = MongoClient(url, tlsCAFile=certifi.where())
    return _sync_mongo_client


def load_rag_models() -> None:
    """Tải embedding, reranker và vector store một lần — gọi từ lifespan/startup của app."""
    global _embeddings, _reranker, _vector_db, _rag_loaded
    with _rag_lock:
        if _rag_loaded:
            return
        dev = settings.rag_torch_device
        logger.info(
            "Loading RAG models (embeddings, reranker, vector store), torch device=%s...",
            dev,
        )
        if dev == "auto":
            _embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model_name)
            _reranker = CrossEncoder(settings.cross_encoder_model)
        else:
            _embeddings = HuggingFaceEmbeddings(
                model_name=settings.embedding_model_name,
                model_kwargs={"device": dev},
            )
            _reranker = CrossEncoder(settings.cross_encoder_model, device=dev)
        client = _get_sync_mongo_client()
        collection = client[settings.rag_database_name][settings.rag_collection_name]
        _vector_db = MongoDBAtlasVectorSearch(
            collection=collection,
            embedding=_embeddings,
            index_name=settings.rag_vector_index_name,
        )
        _rag_loaded = True
        logger.info("RAG models loaded.")


def load_groq_client() -> None:
    """Khởi tạo client Groq một lần khi có GROQ_API_KEY."""
    global _groq_client
    if _groq_client is not None:
        return
    key = settings.groq_api_key.strip()
    if not key:
        return
    _groq_client = Groq(api_key=key)
    logger.info("Groq client initialized.")


def _groq_complete(
    system_prompt: str,
    user_prompt: str,
    *,
    temperature: float = 0.35,
    max_tokens: int | None = None,
) -> str:
    if not settings.groq_api_key:
        raise ValueError("Chưa cấu hình GROQ_API_KEY")
    load_groq_client()
    if _groq_client is None:
        raise ValueError("Groq client chưa sẵn sàng")
    kwargs: dict[str, Any] = {
        "model": settings.groq_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    completion = _groq_client.chat.completions.create(**kwargs)
    text = completion.choices[0].message.content
    return (text or "").strip()


def rewrite_query(user_query: str, history: list[dict[str, str]]) -> str:
    if not history:
        return user_query
    cap = settings.rag_prompt_max_chars_per_field
    lines = []
    for h in history[-settings.rag_history_turns :]:
        lines.append(f"User: {_clip_for_groq(h['q'], cap)}\nAI: {_clip_for_groq(h['a'], cap)}")
    history_text = "\n".join(lines)
    system = (
        "Bạn viết lại câu hỏi người dùng thành một câu truy vấn độc lập, đầy đủ để tìm kiếm "
        "trong cơ sở dữ liệu y khoa. Chỉ trả về câu hỏi đã viết lại, không giải thích."
    )
    user = f"""LỊCH SỬ:
{history_text}

CÂU HỎI MỚI: {user_query}

CÂU HỎI ĐỘC LẬP:"""
    return _groq_complete(system, user, temperature=0.2, max_tokens=220)


def run_medical_rag(user_input: str, history: list[dict[str, str]]) -> str:
    """
    Retrieval: MongoDB vector search + cross-encoder rerank (theo notebook pulse-care).
    Generation: Groq chat completions.
    """
    if not _rag_loaded or _vector_db is None or _reranker is None:
        raise RuntimeError(
            "RAG chưa được tải — load_rag_models() phải chạy khi khởi động ứng dụng."
        )
    vector_db = _vector_db

    search_query = rewrite_query(user_input, history)
    results = vector_db.similarity_search_with_score(search_query, k=settings.rag_similarity_k)
    if not results:
        context_str = (
            "(Với câu hỏi này, dữ liệu y khoa mà trợ lý PulseCare được trang bị không có mục phù hợp "
            "để trả lời chi tiết — không dùng nội dung bịa.)"
        )
    else:
        pairs = [[search_query, doc.page_content] for doc, _score in results]
        rerank_scores = _reranker.predict(pairs)
        scored_docs = sorted(
            [
                {
                    "text": results[i][0].page_content,
                    "ans": _metadata_answer_for_prompt(results[i][0].metadata.get("answer")),
                    "score": float(rerank_scores[i]),
                }
                for i in range(len(results))
            ],
            key=lambda x: x["score"],
            reverse=True,
        )[: settings.rag_top_n]
        cap = settings.rag_prompt_max_chars_per_field
        context_str = "\n".join(
            [
                f"- Hỏi: {_clip_for_groq(d['text'], cap)}\n  Đáp: {_clip_for_groq(d['ans'], cap)}"
                for d in scored_docs
            ]
        )

    cap = settings.rag_prompt_max_chars_per_field
    history_str = "\n".join(
        [
            f"Người dùng: {_clip_for_groq(h['q'], cap)}\nBác sĩ: {_clip_for_groq(h['a'], cap)}"
            for h in history[-settings.rag_history_turns :]
        ]
    )
    system = (
        "Bạn là trợ lý y khoa PulseCare. Nhiệm vụ của bạn là diễn đạt lại mượt mà, dễ đọc nhưng "
        "BẮT BUỘC giữ nguyên ý nghĩa và thông tin y khoa lấy từ khối «NGUỒN DỮ LIỆU Y KHOA» bên dưới.\n"
        "Quy tắc: (1) Không thêm triệu chứng, nguyên nhân, chẩn đoán, thuốc hoặc khuyến nghị mà nguồn không nêu. "
        "(2) Không suy diễn, không đổi khái niệm tương đương nếu làm lệch nghĩa (vd. nguyên nhân ↔ triệu chứng). "
        "(3) Được phép sắp xếp câu, thay từ đồng nghĩa nhẹ khi KHÔNG đổi nội dung thực tế. "
        "(4) Khi nguồn không đủ hoặc không có mục phù hợp: nói ngắn gọn rằng vấn đề đó không có (hoặc chưa có) "
        "trong dữ liệu y khoa mà bạn (trợ lý) được trang bị / mà hệ thống PulseCare có — dùng ngôi «tôi» hoặc «trợ lý» "
        "cho tự nhiên. TUYỆT ĐỐI KHÔNG dùng các cách nói kiểu «không có trong tài liệu», «không tìm thấy trong tài liệu», "
        "«trong tài liệu không có». Sau đó có thể khuyên gặp bác sĩ khi cần; không bịa chi tiết y khoa. "
        "Trả lời NGẮN: 2–3 câu hoặc tối đa 3 gạch đầu dòng; không lan man."
    )
    user = f"""NGUỒN DỮ LIỆU Y KHOA (đây là nguồn duy nhất cho nội dung thực tế; không được mâu thuẫn hoặc làm sai lệch):
{context_str}

LỊCH SỬ TRÒ CHUYỆN (chỉ để hiểu ngữ cảnh, không thay thế nguồn dữ liệu y khoa):
{history_str}

CÂU HỎI HIỆN TẠI: {user_input}

Hãy trả lời ngắn gọn, lời văn tự nhiên; mọi chi tiết y khoa phải khớp nguồn trên. Nếu thiếu thông tin trong nguồn, nói là không có trong dữ liệu y khoa của bạn (trợ lý), không nói «trong tài liệu»:"""
    return _groq_complete(
        system,
        user,
        temperature=0.28,
        max_tokens=settings.groq_reply_max_tokens,
    )


def pairs_from_db_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """messages: sorted theo thời gian tăng dần, role user|assistant."""
    out: list[dict[str, str]] = []
    pending_q: str | None = None
    for m in messages:
        role = m.get("role")
        content = m.get("content") or ""
        if role == "user":
            pending_q = content
        elif role == "assistant" and pending_q is not None:
            out.append({"q": pending_q, "a": content})
            pending_q = None
    return out
