from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pymongo.errors import DuplicateKeyError

from app.database.counters import next_sequence
from app.database.mongodb import get_db
from app.models.common import ErrorResponse, PaginatedResponse, Response
from app.models.devices import DeviceCreate, DevicePublic, DeviceUpdate
from app.services.security import get_current_user_id

router = APIRouter(
    responses={
        400: {"model": ErrorResponse, "description": "Bad Request"},
        401: {"model": ErrorResponse, "description": "Unauthorized"},
        403: {"model": ErrorResponse, "description": "Forbidden"},
        404: {"model": ErrorResponse, "description": "Not Found"},
        409: {"model": ErrorResponse, "description": "Conflict"},
    }
)


@router.post(
    "",
    response_model=Response[DevicePublic],
    status_code=status.HTTP_201_CREATED,
    summary="Đăng ký thiết bị ESP32 cho người dùng hiện tại",
    responses={
        409: {
            "model": ErrorResponse,
            "description": "Conflict",
            "content": {
                "application/json": {
                    "examples": {
                        "TokenExists": {
                            "summary": "Token already exists",
                            "value": {"message": "device_token already exists"},
                        },
                        "DuplicateKey": {
                            "summary": "Duplicate key error",
                            "value": {"message": "Device token already exists"},
                        },
                    }
                }
            },
        }
    },
)
async def register_device(payload: DeviceCreate, user_id: int = Depends(get_current_user_id)) -> Response[DevicePublic]:
    db = get_db()

    if await db.devices.find_one({"device_token": payload.device_token}):
        raise HTTPException(status_code=409, detail={"message": "device_token already exists"})

    device_id = await next_sequence(db, "devices")
    now = datetime.now(timezone.utc)
    doc = {
        "id": device_id,
        "user_id": user_id,
        "device_token": payload.device_token,
        "device_name": payload.device_name,
        "is_active": True,
        "last_seen": now,
    }
    try:
        await db.devices.insert_one(doc)
    except DuplicateKeyError:
        raise HTTPException(status_code=409, detail={"message": "Device token already exists"})
    return Response(message="Register device successfully", data=DevicePublic(**doc))


@router.get(
    "",
    response_model=PaginatedResponse[DevicePublic],
    summary="Danh sách thiết bị của người dùng hiện tại",
)
async def list_devices(
    user_id: int = Depends(get_current_user_id),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
) -> PaginatedResponse[DevicePublic]:
    db = get_db()
    skip = (page - 1) * page_size

    query = {"user_id": user_id}
    total = await db.devices.count_documents(query)

    cursor = db.devices.find(query).sort("id", 1).skip(skip).limit(page_size)
    items: list[DevicePublic] = []
    async for d in cursor:
        d.pop("_id", None)
        items.append(DevicePublic(**d))

    return PaginatedResponse(
        message="Get devices successfully",
        data=items,
        total=total,
        page=page,
        page_size=page_size,
    )


@router.patch(
    "/{device_id}",
    response_model=Response[DevicePublic],
    summary="Cập nhật thông tin thiết bị",
    responses={
        404: {
            "model": ErrorResponse,
            "description": "Not Found",
            "content": {
                "application/json": {
                    "example": {"message": "Device not found"}
                }
            },
        }
    },
)
async def update_device(
    device_id: int,
    payload: DeviceUpdate,
    user_id: int = Depends(get_current_user_id),
) -> Response[DevicePublic]:
    db = get_db()
    device = await db.devices.find_one({"id": device_id, "user_id": user_id})
    if not device:
        raise HTTPException(status_code=404, detail={"message": "Device not found"})

    update = {k: v for k, v in payload.model_dump().items() if v is not None}
    if update:
        await db.devices.update_one({"id": device_id}, {"$set": update})
    device = await db.devices.find_one({"id": device_id})
    device.pop("_id", None)
    return Response(message="Update device successfully", data=DevicePublic(**device))

