from __future__ import annotations

from pydantic import BaseModel
from datetime import datetime
from typing import List, Optional

class FFTMeasurementCreate(BaseModel):
    fourier: List[float]
    recorded_at: Optional[datetime] = None
    fft_size: int
    fs: Optional[int] = 50


class HealthMeasurementPublic(BaseModel):
    id: int
    user_id: int
    device_id: int

    heart_rate: Optional[float] = None

    fourier: Optional[List[float]] = None
    fft_size: Optional[int] = None
    fs: Optional[int] = None

    type: str
    recorded_at: datetime
    

