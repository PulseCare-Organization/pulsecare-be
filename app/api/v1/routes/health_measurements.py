from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, status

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

