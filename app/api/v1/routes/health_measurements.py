from __future__ import annotations

import asyncio
import math
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, status
from starlette.websockets import WebSocketDisconnect, WebSocket

from app.calculate.hr_from_fft import compute_hr_from_fft
from app.database.counters import next_sequence
from app.database.mongodb import get_db
from app.models.common import ErrorResponse, PaginatedResponse, Response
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

    heart_rate = compute_hr_from_fft(payload.fourier, fs)

    doc = {
        "id": measurement_id,
        "user_id": int(device["user_id"]),
        "device_id": int(device["id"]),
        "fourier": payload.fourier,
        "fft_size": len(payload.fourier),
        "heart_rate": heart_rate,
        "fs": fs,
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


@router.websocket("/ws/fourier")
async def websocket_fourier(
    websocket: WebSocket,
    device_id: Optional[int] = Query(None),
    chunk_size: int = Query(2),
    interval: float = Query(1.0)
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
                await asyncio.sleep(1)
                continue

            last_recorded_at = m["recorded_at"]

            fourier = m.get("fourier") or []
            fft_size = len(fourier)

            if fft_size == 0:
                continue

            fs = m.get("fs")

            # chia FFT thành các chunk nhỏ
            for start in range(0, fft_size, chunk_size):

                end = min(start + chunk_size, fft_size)
                slice_fft = fourier[start:end]

                data = {
                    "fs": fs,
                    "fft_size": fft_size,
                    "start_index": start,
                    "fourier": slice_fft
                }

                await websocket.send_json(data)


                await asyncio.sleep(interval)

    except WebSocketDisconnect:
        print("Client disconnected")