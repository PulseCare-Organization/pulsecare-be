from __future__ import annotations

import certifi
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

from app.core.config import settings

_client: AsyncIOMotorClient | None = None
_db: AsyncIOMotorDatabase | None = None


def _needs_tls(url: str) -> bool:
    u = (url or "").lower()
    return (
        u.startswith("mongodb+srv://")
        or "mongodb.net" in u
        or "tls=true" in u
        or "ssl=true" in u
    )


def get_client() -> AsyncIOMotorClient:
    global _client
    if _client is None:
        client_kwargs = {
            "appname": settings.mongo_app_name,
            "maxPoolSize": settings.mongo_max_pool_size,
            "minPoolSize": settings.mongo_min_pool_size,
            "maxIdleTimeMS": settings.mongo_max_idle_time_ms,
            "heartbeatFrequencyMS": settings.mongo_heartbeat_frequency_ms,
            "connectTimeoutMS": settings.mongo_connect_timeout_ms,
            "serverSelectionTimeoutMS": settings.mongo_server_selection_timeout_ms,
        }
        if _needs_tls(settings.mongodb_url):
            client_kwargs["tlsCAFile"] = certifi.where()
        _client = AsyncIOMotorClient(settings.mongodb_url, **client_kwargs)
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


async def close() -> None:
    global _client, _db
    if _client is not None:
        _client.close()
    _client = None
    _db = None
