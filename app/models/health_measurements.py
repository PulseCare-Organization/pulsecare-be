from __future__ import annotations

from pydantic import BaseModel, Field
from datetime import datetime
from typing import List, Optional

class FFTMeasurementCreate(BaseModel):
    fourier: List[float]
    recorded_at: Optional[datetime] = None
    fft_size: int
    fs: Optional[float] = 50
    heart_rate: Optional[float] = Field(default=None, ge=40, le=170)
    quality: Optional[int] = Field(default=None, ge=0, le=100)
    valid_beat_count: Optional[int] = Field(default=None, ge=0)
    ppg_samples: Optional[List[float]] = None
    ppg_samples_ac: Optional[List[float]] = None
    window_start_ms: Optional[int] = None
    window_end_ms: Optional[int] = None


class HealthMeasurementPublic(BaseModel):
    id: int
    user_id: int
    device_id: int

    heart_rate: Optional[float] = None
    fft_heart_rate: Optional[float] = None
    neurokit_heart_rate: Optional[float] = None
    neurokit_delta_bpm: Optional[float] = None
    heart_rate_source: Optional[str] = None
    quality: Optional[int] = None
    valid_beat_count: Optional[int] = None

    fourier: Optional[List[float]] = None
    ppg_samples: Optional[List[float]] = None
    ppg_samples_ac: Optional[List[float]] = None
    fft_size: Optional[int] = None
    fs: Optional[float] = None
    window_start_ms: Optional[int] = None
    window_end_ms: Optional[int] = None

    type: str
    recorded_at: datetime
    

