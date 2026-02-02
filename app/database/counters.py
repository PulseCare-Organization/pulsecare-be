from __future__ import annotations

from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo import ReturnDocument


async def next_sequence(db: AsyncIOMotorDatabase, name: str) -> int:
    """
    Auto-increment helper for MongoDB.
    Stores counters in collection: `counters` with shape { _id: <name>, seq: <int> }.
    """
    doc = await db.counters.find_one_and_update(
        {"_id": name},
        {"$inc": {"seq": 1}},
        upsert=True,
        return_document=ReturnDocument.AFTER,
    )
    return int(doc["seq"])

