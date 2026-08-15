from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Header, HTTPException, Query, status, Depends
from starlette.websockets import WebSocketDisconnect, WebSocket

from app.calculate.hr_from_fft import compute_hr_from_fft
from app.calculate.ppg_validation import compute_neurokit_ppg_rate
from app.database.counters import next_sequence
from app.database.mongodb import get_db
from app.models.common import ErrorResponse, Response, PaginatedResponse
from app.models.health_measurements import FFTMeasurementCreate, HealthMeasurementPublic
from app.services.security import get_current_user_id

router = APIRouter(
    responses={
        400: {
            "model": ErrorResponse,
            "description": "Lỗi dữ liệu đầu vào hoặc thao tác không hợp lệ (Bad Request). Ví dụ: gửi nhịp tim âm hoặc định dạng ngày tháng sai.",
            "content": {"application/json": {"example": {"message": "Bad Request"}}},
        },
        401: {
            "model": ErrorResponse,
            "description": "Lỗi xác thực (Unauthorized). Nguyên nhân: Không tìm thấy device token (X-Device-Token) hoặc access token của người dùng không hợp lệ.",
            "content": {"application/json": {"example": {"message": "Invalid device token"}}},
        },
        403: {
            "model": ErrorResponse,
            "description": "Lỗi bị từ chối truy cập (Forbidden). Token hợp lệ nhưng thiết bị hiện đang bị khóa (is_active=False) nên không thể gửi dữ liệu.",
            "content": {"application/json": {"example": {"message": "Device is inactive"}}},
        },
    }
)


@router.post(
    "",
    response_model=Response[HealthMeasurementPublic],
    status_code=status.HTTP_201_CREATED,
    summary="ESP32 gửi Fourier spectrum (PPG FFT)",
    responses={
        401: {
            "model": ErrorResponse,
            "description": "Unauthorized",
            "content": {
                "application/json": {
                    "example": {"message": "Invalid device token"}
                }
            },
        },
        403: {
            "model": ErrorResponse,
            "description": "Forbidden",
            "content": {
                "application/json": {
                    "example": {"message": "Device is inactive"}
                }
            },
        },
    },
)
async def collect_measurement(
    payload: FFTMeasurementCreate,
    x_device_token: str = Header(alias="X-Device-Token"),
):
    db = get_db()

    device = await db.devices.find_one({"device_token": x_device_token})
    if not device:
        raise HTTPException(status_code=401, detail={"message": "Invalid device token"})
    if not device.get("is_active", True):
        raise HTTPException(status_code=403, detail={"message": "Device is inactive"})

    if not payload.fourier:
        raise HTTPException(status_code=400, detail={"message": "FFT data is empty"})

    now = datetime.now(timezone.utc)
    recorded_at = payload.recorded_at or now

    measurement_id = await next_sequence(db, "health_measurements")

    fs = payload.fs if payload.fs is not None else 50
    fft_size = payload.fft_size

    fft_heart_rate = compute_hr_from_fft(
        payload.fourier,
        fs,
        fft_size
    )
    neurokit_samples = payload.ppg_samples_ac or payload.ppg_samples or []
    neurokit_heart_rate = compute_neurokit_ppg_rate(neurokit_samples, fs)
    local_heart_rate = payload.heart_rate
    local_is_reliable = (
        local_heart_rate is not None
        and payload.quality is not None
        and payload.quality >= 60
        and (payload.valid_beat_count or 0) >= 8
    )
    heart_rate = local_heart_rate if local_is_reliable else fft_heart_rate
    heart_rate_source = "device_beat" if local_is_reliable else "fft"
    neurokit_delta_bpm = (
        round(abs(heart_rate - neurokit_heart_rate), 2)
        if heart_rate is not None and neurokit_heart_rate is not None
        else None
    )

    doc = {
        "id": measurement_id,
        "user_id": int(device["user_id"]),
        "device_id": int(device["id"]),
        "fourier": payload.fourier,
        "ppg_samples": payload.ppg_samples,
        "ppg_samples_ac": payload.ppg_samples_ac,
        "ppg_samples_ac_original": payload.ppg_samples_ac_original,
        "fft_size": fft_size,
        "heart_rate": heart_rate,
        "fft_heart_rate": fft_heart_rate,
        "neurokit_heart_rate": neurokit_heart_rate,
        "neurokit_delta_bpm": neurokit_delta_bpm,
        "heart_rate_source": heart_rate_source,
        "quality": payload.quality,
        "valid_beat_count": payload.valid_beat_count,
        "fs": fs,
        "window_start_ms": payload.window_start_ms,
        "window_end_ms": payload.window_end_ms,
        "edge_ai_enabled": payload.edge_ai_enabled,
        "edge_ai_status": payload.edge_ai_status,
        "edge_model": payload.edge_model,
        "edge_model_version": payload.edge_model_version,
        "edge_runtime": payload.edge_runtime,
        "edge_quality_class": payload.edge_quality_class,
        "edge_confidence": payload.edge_confidence,
        "edge_inference_ms": payload.edge_inference_ms,
        "edge_ai_error": payload.edge_ai_error,
        "edge_recovered": payload.edge_recovered,
        "edge_recon_rmse": payload.edge_recon_rmse,
        "edge_recon_masked_ratio": payload.edge_recon_masked_ratio,
        "edge_recon_ms": payload.edge_recon_ms,
        "edge_recon_model": payload.edge_recon_model,
        "edge_recon_model_version": payload.edge_recon_model_version,
        "edge_recon_status": payload.edge_recon_status,
        "edge_recon_error": payload.edge_recon_error,
        "recorded_at": recorded_at,
        "type": "PPG_FFT"
    }

    await db.health_measurements.insert_one(doc)

    await db.devices.update_one(
        {"id": int(device["id"])},
        {"$set": {"last_seen": now}}
    )

    return Response(
        message="Collect FFT spectrum successfully",
        data=HealthMeasurementPublic(**doc)
    )

@router.get(
    "",
    response_model=PaginatedResponse[HealthMeasurementPublic],
    summary="Lấy lịch sử nhịp tim của người dùng hiện tại",
)
async def list_measurements(
    user_id: int = Depends(get_current_user_id),
    device_id: Optional[int] = Query(default=None),
    start: Optional[datetime] = Query(default=None),
    end: Optional[datetime] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=100, ge=1, le=1000),
) -> PaginatedResponse[HealthMeasurementPublic]:
    db = get_db()
    q: dict = {"user_id": user_id}
    if device_id is not None:
        q["device_id"] = device_id
    if start or end:
        q["recorded_at"] = {}
        if start:
            q["recorded_at"]["$gte"] = start
        if end:
            q["recorded_at"]["$lte"] = end

    if page < 1:
        page = 1
    if page_size < 1:
        page_size = 100
    skip = (page - 1) * page_size

    total = await db.health_measurements.count_documents(q)

    cursor = db.health_measurements.find(q).sort("recorded_at", -1).skip(skip).limit(page_size)
    res: list[HealthMeasurementPublic] = []
    async for m in cursor:
        m.pop("_id", None)
        res.append(HealthMeasurementPublic(**m))
    return PaginatedResponse(
        message="Get measurements successfully",
        data=res,
        total=total,
        page=page,
        page_size=page_size,
    )

@router.websocket("/ws/fourier")
async def websocket_fourier(
    websocket: WebSocket,
    device_id: Optional[int] = Query(None),
    chunk_size: int = Query(1,ge=1),
    interval: float = Query(1.5, ge = 0.0),
    poll_interval: float = Query(3.0, ge=0.5),
):
    await websocket.accept()

    db = get_db()
    last_recorded_at = None

    try:
        while True:
            q = {}
            if device_id:
                q["device_id"] = device_id

            if last_recorded_at:
                q["recorded_at"] = {"$gt": last_recorded_at}

            cursor = (
                db.health_measurements
                .find(q)
                .sort("recorded_at", -1)
                .limit(1)
            )

            m = None
            async for doc in cursor:
                m = doc

            if not m:
                await asyncio.sleep(poll_interval)
                continue

            last_recorded_at = m["recorded_at"]

            fourier = m.get("fourier") or []
            fft_size = len(fourier)

            if fft_size == 0:
                await asyncio.sleep(poll_interval)
                continue

            fs = m.get("fs")

            for start in range(0, fft_size, chunk_size):

                end = min(start + chunk_size, fft_size)
                slice_fft = fourier[start:end]

                data = {
                    "device_id": m.get("device_id"),
                    "recorded_at": m.get("recorded_at").isoformat() if m.get("recorded_at") else None,
                    "heart_rate": m.get("heart_rate"),
                    "heart_rate_source": m.get("heart_rate_source"),
                    "fs": fs,
                    "fft_size": fft_size,
                    "start_index": start,
                    "edge_ai_enabled": m.get("edge_ai_enabled"),
                    "edge_ai_status": m.get("edge_ai_status"),
                    "edge_model": m.get("edge_model"),
                    "edge_model_version": m.get("edge_model_version"),
                    "edge_runtime": m.get("edge_runtime"),
                    "edge_quality_class": m.get("edge_quality_class"),
                    "edge_confidence": m.get("edge_confidence"),
                    "edge_inference_ms": m.get("edge_inference_ms"),
                    "fourier": slice_fft
                }

                await websocket.send_json(data)


                await asyncio.sleep(interval)

    except WebSocketDisconnect:
        print("Client disconnected")
