from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class HealthMeasurementCreateByDevice(BaseModel):
    heart_rate: float = Field(gt=0, lt=400)
    recorded_at: Optional[datetime] = None


class HealthMeasurementPublic(BaseModel):
    id: int
    user_id: int
    device_id: int
    heart_rate: float
    recorded_at: datetime

