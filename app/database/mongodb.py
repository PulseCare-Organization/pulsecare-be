from __future__ import annotations

import certifi
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

from app.core.config import settings

_client: AsyncIOMotorClient | None = None
_db: AsyncIOMotorDatabase | None = None


def get_client() -> AsyncIOMotorClient:
    global _client
    if _client is None:
        _client = AsyncIOMotorClient(
            settings.mongodb_url,
            tlsCAFile=certifi.where(),
            maxPoolSize=20,
            minPoolSize=1,
            maxIdleTimeMS=60000,
            heartbeatFrequencyMS=30000,
        )
    return _client


def get_db() -> AsyncIOMotorDatabase:
    global _db
    if _db is None:
        _db = get_client()[settings.database_name]
    return _db


async def ping() -> bool:
    try:
        db = get_db()
        await db.command("ping")
        return True
    except Exception:
        return False
