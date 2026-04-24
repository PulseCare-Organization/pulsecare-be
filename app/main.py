from __future__ import annotations

import asyncio

from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware

from app.api.v1.router import api_router
from app.database.indexes import ensure_indexes
from app.core.config import settings
from app.database.mongodb import close as close_mongo, get_db, ping
from app.services.medical_rag import load_groq_client, load_rag_models
from app.services.medical_rag import close_rag_clients

app = FastAPI(
    title="PulseCare Backend",
    version="0.1.0",
    description=(
        "API hệ thống theo dõi sức khỏe IoT + AI Chatbot.\n\n"
        "- Auth + Users\n"
        "- Devices (ESP32)\n"
        "- Health measurements (nhịp tim)\n"
        "- Chat sessions & messages cho AI chatbot\n\n"
        "Tài liệu Swagger UI: /docs\n"
        "OpenAPI JSON: /openapi.json"
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)
app.include_router(api_router)


_readyz_cache: dict[str, object] = {"ts": 0.0, "ok": False}


@app.on_event("startup")
async def on_startup() -> None:
    await ping()
    await ensure_indexes(get_db())
    await asyncio.to_thread(load_rag_models)
    load_groq_client()


@app.on_event("shutdown")
async def on_shutdown() -> None:
    close_rag_clients()
    await close_mongo()


@app.get("/healthz")
async def healthz() -> dict:
    return {"ok": True}


@app.get("/readyz")
async def readyz() -> dict:
    now = asyncio.get_running_loop().time()
    ttl = max(0, int(settings.readyz_cache_seconds))
    ts = float(_readyz_cache["ts"])
    if ttl > 0 and (now - ts) < ttl:
        return {"ok": bool(_readyz_cache["ok"]), "cached": True}
    ok = await ping()
    _readyz_cache["ts"] = now
    _readyz_cache["ok"] = ok
    return {"ok": ok, "cached": False}

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
