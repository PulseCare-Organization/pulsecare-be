from fastapi import APIRouter

from app.api.v1.routes import auth, chat, devices, health_measurements, users

api_router = APIRouter(prefix="/api/v1")

api_router.include_router(auth.router, prefix="/auth", tags=["auth"])
api_router.include_router(users.router, prefix="/users", tags=["users"])
api_router.include_router(devices.router, prefix="/devices", tags=["devices"])
api_router.include_router(health_measurements.router, prefix="/health-measurements", tags=["health_measurements"])
api_router.include_router(chat.router, prefix="/chat", tags=["chat"])


