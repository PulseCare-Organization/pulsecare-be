from __future__ import annotations

from motor.motor_asyncio import AsyncIOMotorDatabase


async def ensure_indexes(db: AsyncIOMotorDatabase) -> None:
    # users
    await db.users.create_index("email", unique=True)

    # devices
    await db.devices.create_index("device_token", unique=True)
    await db.devices.create_index([("user_id", 1)])
    await db.devices.create_index([("user_id", 1), ("device_name", 1)], unique=True)

    # measurements
    await db.health_measurements.create_index([("user_id", 1), ("recorded_at", -1)], name="chart_index")
    await db.health_measurements.create_index([("device_id", 1), ("recorded_at", -1)])

    # chat
    await db.chat_sessions.create_index([("user_id", 1), ("created_at", -1)])
    await db.chat_messages.create_index([("session_id", 1), ("created_at", 1)])

