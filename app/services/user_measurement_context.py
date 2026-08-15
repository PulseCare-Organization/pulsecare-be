from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def _is_trusted_measurement(doc: dict[str, Any]) -> bool:
    edge_class = doc.get("edge_quality_class")
    if edge_class is not None:
        return edge_class == "good_quality"
    quality = doc.get("quality")
    return quality is not None and quality >= 60


def _format_timestamp(value: Any) -> str:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return str(value or "unknown")


def _format_measurement_line(doc: dict[str, Any]) -> str:
    parts = [f"- {_format_timestamp(doc.get('recorded_at'))}: BPM {doc.get('heart_rate')}"]
    quality = doc.get("quality")
    if quality is not None:
        parts.append(f"quality {quality}")
    edge_class = doc.get("edge_quality_class")
    if edge_class:
        parts.append(f"edge {edge_class}")
    confidence = doc.get("edge_confidence")
    if confidence is not None:
        parts.append(f"conf {float(confidence):.2f}")
    source = doc.get("heart_rate_source")
    if source:
        parts.append(f"source {source}")
    return ", ".join(parts)


async def build_user_measurement_context(db, user_id: int, limit: int) -> str:
    """Build a compact wellness context block from recent trusted heart-rate measurements."""
    if limit <= 0:
        return ""

    fetch_limit = max(limit * 4, limit)
    cursor = (
        db.health_measurements.find({"user_id": user_id})
        .sort("recorded_at", -1)
        .limit(fetch_limit)
    )

    trusted: list[dict[str, Any]] = []
    async for doc in cursor:
        if _is_trusted_measurement(doc):
            trusted.append(doc)
        if len(trusted) >= limit:
            break

    if not trusted:
        return (
            "DỮ LIỆU ĐO NHỊP TIM CÁ NHÂN:\n"
            "(Chưa có phép đo nhịp tim đáng tin cậy gần đây. "
            "Không suy diễn BPM cá nhân; chỉ trả lời từ nguồn y khoa chung nếu phù hợp.)"
        )

    lines = [
        "DỮ LIỆU ĐO NHỊP TIM CÁ NHÂN (wellness — chỉ phép đo đã qua quality gate; KHÔNG dùng để chẩn đoán):",
        *[_format_measurement_line(doc) for doc in trusted],
    ]

    heart_rates = [
        float(doc["heart_rate"])
        for doc in trusted
        if doc.get("heart_rate") is not None
    ]
    if heart_rates:
        avg = sum(heart_rates) / len(heart_rates)
        lines.append(
            f"Tóm tắt {len(heart_rates)} phép đo gần nhất: "
            f"BPM trung bình ~{avg:.0f}, thấp nhất {min(heart_rates):.0f}, cao nhất {max(heart_rates):.0f}."
        )

    return "\n".join(lines)
