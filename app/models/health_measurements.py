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
    ppg_samples_ac_original: Optional[List[float]] = None
    window_start_ms: Optional[int] = None
    window_end_ms: Optional[int] = None
    edge_ai_enabled: Optional[bool] = None
    edge_ai_status: Optional[str] = None
    edge_model: Optional[str] = None
    edge_model_version: Optional[str] = None
    edge_runtime: Optional[str] = None
    edge_quality_class: Optional[str] = None
    edge_confidence: Optional[float] = Field(default=None, ge=0, le=1)
    edge_inference_ms: Optional[float] = Field(default=None, ge=0)
    edge_ai_error: Optional[str] = None
    edge_recovered: Optional[bool] = None
    edge_recon_rmse: Optional[float] = Field(default=None, ge=0)
    edge_recon_masked_ratio: Optional[float] = Field(default=None, ge=0, le=1)
    edge_recon_ms: Optional[float] = Field(default=None, ge=0)
    edge_recon_model: Optional[str] = None
    edge_recon_model_version: Optional[str] = None
    edge_recon_status: Optional[str] = None
    edge_recon_error: Optional[str] = None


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
    ppg_samples_ac_original: Optional[List[float]] = None
    fft_size: Optional[int] = None
    fs: Optional[float] = None
    window_start_ms: Optional[int] = None
    window_end_ms: Optional[int] = None
    edge_ai_enabled: Optional[bool] = None
    edge_ai_status: Optional[str] = None
    edge_model: Optional[str] = None
    edge_model_version: Optional[str] = None
    edge_runtime: Optional[str] = None
    edge_quality_class: Optional[str] = None
    edge_confidence: Optional[float] = None
    edge_inference_ms: Optional[float] = None
    edge_ai_error: Optional[str] = None
    edge_recovered: Optional[bool] = None
    edge_recon_rmse: Optional[float] = None
    edge_recon_masked_ratio: Optional[float] = None
    edge_recon_ms: Optional[float] = None
    edge_recon_model: Optional[str] = None
    edge_recon_model_version: Optional[str] = None
    edge_recon_status: Optional[str] = None
    edge_recon_error: Optional[str] = None

    type: str
    recorded_at: datetime
    

