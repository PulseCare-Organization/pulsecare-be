from __future__ import annotations

from statistics import mean
from typing import Optional


def _rate_from_signal(signal, sampling_rate):
    try:
        import neurokit2 as nk
    except ImportError:
        return None, 0

    try:
        signals, _info = nk.ppg_process(signal, sampling_rate=sampling_rate)
    except Exception:
        return None, 0

    rates = [
        float(value)
        for value in signals["PPG_Rate"].dropna().to_list()
        if 40.0 <= float(value) <= 170.0
    ]
    if not rates:
        return None, 0

    return round(mean(rates), 2), len(rates)


def compute_neurokit_ppg_rate(samples: list[float], sampling_rate: float) -> Optional[float]:
    if len(samples) < max(128, sampling_rate * 8):
        return None

    try:
        import numpy as np
    except ImportError:
        return None

    signal = np.array(samples, dtype=float)
    if signal.size == 0 or not np.all(np.isfinite(signal)):
        return None

    original_rate, original_count = _rate_from_signal(signal, sampling_rate)
    inverted_rate, inverted_count = _rate_from_signal(-signal, sampling_rate)

    if inverted_count > original_count:
        return inverted_rate
    return original_rate
