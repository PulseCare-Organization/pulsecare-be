from __future__ import annotations

import asyncio

from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware

from app.api.v1.router import api_router
from app.database.indexes import ensure_indexes
from app.database.mongodb import get_db, ping
from app.services.medical_rag import load_groq_client, load_rag_models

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


@app.on_event("startup")
async def on_startup() -> None:
    await ping()
    await ensure_indexes(get_db())
    await asyncio.to_thread(load_rag_models)
    load_groq_client()


@app.get("/healthz")
async def healthz() -> dict:
    return {"ok": True}


@app.get("/readyz")
async def readyz() -> dict:
    return {"ok": await ping()}

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
