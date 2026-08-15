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

# Thứ tự hiển thị trong câu trả lời (trùng trường metadata «loai» + prefix [Loại] trong text)
RAG_CATEGORY_LABELS: tuple[str, ...] = (
    "Thông tin chung",
    "Triệu chứng",
    "Phòng ngừa",
    "Điều trị",
)


def _canonical_loai(metadata_loai: Any, page_content: str) -> str | None:
    """Map metadata.loai hoặc [Tiêu đề] đầu page_content về một trong 4 loại chuẩn."""
    candidates: list[str] = []
    if metadata_loai is not None:
        s = str(metadata_loai).strip()
        if s:
            candidates.append(s)
    pc = (page_content or "").strip()
    if pc.startswith("["):
        end = pc.find("]")
        if end > 1:
            candidates.append(pc[1:end].strip())
    for cand in candidates:
        cl = cand.strip().lower()
        for label in RAG_CATEGORY_LABELS:
            if cand == label or cl == label.lower():
                return label
            if label.lower() in cl or cl in label.lower():
                return label
    return None


def _present_categories(docs: list[dict[str, Any]]) -> set[str]:
    return {d["loai"] for d in docs if d.get("loai") in RAG_CATEGORY_LABELS}


def _category_coverage_instructions(present: set[str]) -> str:
    """Hướng dẫn LLM: vẫn bao quát đủ khía cạnh theo loại nhưng trả lời như hội thoại, không liệt kê mục."""
    missing = [c for c in RAG_CATEGORY_LABELS if c not in present]
    if not present:
        return ""
    parts = [
        "HƯỚNG DẪN TRÌNH BÀY (khi đã có nguồn theo loại):\n"
        "Ưu tiên MỘT đoạn ngắn hoặc HAI đoạn rất gọn; tổng thể khoảng 4–8 câu, dễ hiểu với người không chuyên y. "
        "Tránh lặp lại cùng một từ hoặc cụm (vd. không nhắc đi nhắc lại «dữ liệu», «thông tin» — thay bằng cách diễn đạt khác hoặc gộp ý). "
        "KHÔNG danh sách đánh số, KHÔNG gạch đầu dòng, KHÔNG tiêu đề rời «Thông tin chung:»…\n"
        "Lồng ghép khía cạnh có trong nguồn bằng câu nối mượt; phần thiếu: tối đa một câu gọn cho mỗi khía cạnh thiếu, không lặp cùng mẫu câu."
    ]
    if missing:
        miss_txt = ", ".join(f"«{m}»" for m in missing)
        parts.append(
            f"Không có trong nguồn lần này: {miss_txt}. "
            "Gộp ý «thiếu» thành ít câu nhất có thể, diễn đạt khác nhau để tránh lặp từ; không bịa chi tiết."
        )
    else:
        parts.append(
            "Nguồn gồm đủ bốn khía cạnh: gộp hết vào luồng chữ tự nhiên, không thêm câu «thiếu loại»."
        )
    parts.append(
        "Nội dung «chưa phân loại» trong nguồn (nếu có): nhập vào đoạn ở chỗ hợp lý, không tạo mục riêng."
    )
    return "\n".join(parts)


def _rag_context_block(page_content: str, metadata_answer: Any, loai: str | None) -> str:
    """Một đoạn nguồn gọn, có nhãn loại nội bộ (LLM không cần lặp dạng mục khi trả lời user)."""
    cap = settings.rag_prompt_max_chars_per_field
    body = _clip_for_groq(page_content, cap)
    tag = loai if loai else "chưa phân loại"
    chunk = f"(Loại nguồn: {tag}) {body}"
    if metadata_answer is not None:
        ans = str(metadata_answer).strip()
        if ans:
            chunk += f" — Bổ sung: {_clip_for_groq(ans, cap)}"
    return chunk


def _grouped_rag_context(scored_docs: list[dict[str, Any]]) -> str:
    buckets: dict[str, list[dict[str, Any]]] = {c: [] for c in RAG_CATEGORY_LABELS}
    unknown: list[dict[str, Any]] = []
    for d in scored_docs:
        lo = d.get("loai")
        if lo in buckets:
            buckets[lo].append(d)
        else:
            unknown.append(d)
    parts: list[str] = []
    for cat in RAG_CATEGORY_LABELS:
        items = buckets[cat]
        if not items:
            continue
        sub = "\n".join(
            _rag_context_block(it["text"], it.get("answer"), cat) for it in items
        )
        parts.append(sub)
    if unknown:
        sub = "\n".join(
            _rag_context_block(it["text"], it.get("answer"), None) for it in unknown
        )
        parts.append(sub)
    return "\n\n".join(parts)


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


def _needs_tls(url: str) -> bool:
    u = (url or "").lower()
    return (
        u.startswith("mongodb+srv://")
        or "mongodb.net" in u
        or "tls=true" in u
        or "ssl=true" in u
    )


def _effective_rag_mongodb_url() -> str:
    return settings.rag_mongodb_url or settings.mongodb_url


def _get_sync_mongo_client() -> MongoClient:
    global _sync_mongo_client
    if _sync_mongo_client is None:
        url = _effective_rag_mongodb_url()
        common_client_options = {
            "appname": settings.mongo_app_name,
            "maxPoolSize": min(10, settings.mongo_max_pool_size),
            "minPoolSize": settings.mongo_min_pool_size,
            "maxIdleTimeMS": settings.mongo_max_idle_time_ms,
            "heartbeatFrequencyMS": settings.mongo_heartbeat_frequency_ms,
            "connectTimeoutMS": settings.mongo_connect_timeout_ms,
            "serverSelectionTimeoutMS": settings.mongo_server_selection_timeout_ms,
        }
        if settings.rag_mongodb_tls_allow_invalid:
            _sync_mongo_client = MongoClient(
                url,
                tls=True,
                tlsAllowInvalidCertificates=True,
                **common_client_options,
            )
        else:
            if _needs_tls(url):
                import certifi

                _sync_mongo_client = MongoClient(
                    url,
                    tlsCAFile=certifi.where(),
                    **common_client_options,
                )
            else:
                _sync_mongo_client = MongoClient(url, **common_client_options)
    return _sync_mongo_client


def close_rag_clients() -> None:
    global _sync_mongo_client
    if _sync_mongo_client is not None:
        _sync_mongo_client.close()
    _sync_mongo_client = None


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


def run_medical_rag(
    user_input: str,
    history: list[dict[str, str]],
    *,
    user_measurement_context: str | None = None,
) -> str:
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
    has_retrieval = bool(results)
    scored_docs: list[dict[str, Any]] = []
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
                    "answer": (results[i][0].metadata or {}).get("answer"),
                    "loai": _canonical_loai(
                        (results[i][0].metadata or {}).get("loai"),
                        results[i][0].page_content or "",
                    ),
                    "score": float(rerank_scores[i]),
                }
                for i in range(len(results))
            ],
            key=lambda x: x["score"],
            reverse=True,
        )[: settings.rag_top_n]
        context_str = _grouped_rag_context(scored_docs)

    structure_hint = ""
    if has_retrieval and scored_docs:
        inst = _category_coverage_instructions(_present_categories(scored_docs))
        if inst:
            structure_hint = f"\n\n{inst}"

    cap = settings.rag_prompt_max_chars_per_field
    history_str = "\n".join(
        [
            f"Người dùng: {_clip_for_groq(h['q'], cap)}\nBác sĩ: {_clip_for_groq(h['a'], cap)}"
            for h in history[-settings.rag_history_turns :]
        ]
    )
    measurement_block = ""
    if user_measurement_context:
        measurement_block = (
            f"\n\n{user_measurement_context}\n\n"
            "Khi người dùng hỏi về nhịp tim/BPM của chính họ, ưu tiên giải thích dựa trên "
            "«DỮ LIỆU ĐO NHỊP TIM CÁ NHÂN» (nếu có) kết hợp «NGUỒN DỮ LIỆU Y KHOA». "
            "Chỉ dùng phép đo đáng tin cậy đã liệt kê; không chẩn đoán bệnh, không kết luận lâm sàng.\n"
        )

    system = (
        "Bạn là trợ lý y khoa PulseCare. Diễn đạt mượt, dễ đọc nhưng BẮT BUỘC bám sát khối «NGUỒN DỮ LIỆU Y KHOA».\n"
        "(0) Có mục «Ngữ cảnh truy xuất»/«Bổ sung từ metadata» mà nội dung liên quan tới câu hỏi (kể cả khớp một phần, "
        "vd. người hỏi “đau đầu” mà nguồn nói “đau nửa đầu”): PHẢI trả lời trực tiếp từ nguồn đó. "
        "CẤM mở bài bằng «tôi không có thông tin», «không có thông tin cụ thể trong dữ liệu», «không có trong dữ liệu» "
        "rồi mới «tuy nhiên» nêu nội dung từ nguồn — đó là mâu thuẫn.\n"
        "(1) Nếu nguồn chỉ che được một phần câu hỏi: trình bày phần có trong nguồn trước; có thể thêm một câu ngắn "
        "giới hạn phạm vi; không từ chối toàn phần rồi mới bổ sung.\n"
        "(2) Không thêm chi tiết y khoa mà nguồn không nêu. Không suy diễn làm lệch nghĩa.\n"
        "(3) Viết ngắn gọn, câu đơn giản; ưu tiên từ thông dụng. Tránh lặp cùng từ/cụm (dùng đại từ, đồng nghĩa, hoặc gộp ý). "
        "Được sắp xếp câu khi không đổi ý nghĩa.\n"
        "(4) CHỈ khi nguồn là thông báo “không truy xuất được mục phù hợp” HOẶC các mục truy xuất hoàn toàn không liên quan: "
        "mới nói ngắn là trong dữ liệu y khoa trợ lý không có thông tin phù hợp (dùng «tôi»/«trợ lý»). "
        "Không dùng «trong tài liệu không có».\n"
        "(5) Nguồn có thể phân loại ngầm (Thông tin chung, Triệu chứng, Phòng ngừa, Điều trị). "
        "Nếu có «HƯỚNG DẪN TRÌNH BÀY»: đoạn văn tự nhiên, không liệt kê/tiêu đề rời; súc tích, tránh dông dài."
    )
    if has_retrieval:
        user = (
            f"NGUỒN DỮ LIỆU Y KHOA (chỉ dùng nội dung dưới đây; không mâu thuẫn nguồn):\n"
            f"{context_str}"
            f"{measurement_block}\n"
            f"LỊCH SỬ TRÒ CHUYỆN (chỉ ngữ cảnh):\n"
            f"{history_str}\n\n"
            f"CÂU HỎI HIỆN TẠI: {user_input}\n\n"
            "ĐÃ CÓ ngữ cảnh truy xuất ở trên. Bắt đầu bằng ý chính từ nguồn (có thể khớp một phần). "
            "Không mở đầu phủ định rồi «tuy nhiên» nêu nguồn. "
            "Trả lời ngắn, dễ hiểu, tránh lặp từ."
            f"{structure_hint}"
        )
        reply_temp = 0.24
    else:
        user = (
            f"NGUỒN DỮ LIỆU Y KHOA:\n{context_str}"
            f"{measurement_block}\n"
            f"LỊCH SỬ TRÒ CHUYỆN (chỉ ngữ cảnh):\n{history_str}\n\n"
            f"CÂU HỎI HIỆN TẠI: {user_input}\n\n"
            "Không có mục truy xuất hữu ích — trả lời ngắn theo quy tắc (4)."
        )
        reply_temp = 0.28
    return _groq_complete(
        system,
        user,
        temperature=reply_temp,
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
