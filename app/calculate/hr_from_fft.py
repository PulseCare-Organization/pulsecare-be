import numpy as np

MIN_HEART_RATE_BPM = 40.0
MAX_HEART_RATE_BPM = 170.0


def compute_hr_from_fft(fourier, fs, fft_size):
    if not fourier or fs <= 0 or fft_size <= 0:
        return None

    mags = np.array(fourier, dtype=float)
    if mags.size < 3 or not np.all(np.isfinite(mags)):
        return None

    freq_step = fs / fft_size
    freqs = np.arange(len(mags)) * freq_step
    min_freq = MIN_HEART_RATE_BPM / 60.0
    max_freq = MAX_HEART_RATE_BPM / 60.0
    mask = (freqs >= min_freq) & (freqs <= max_freq)
    candidate_indexes = np.flatnonzero(mask)

    if candidate_indexes.size == 0:
        return None

    hr_mags = mags[candidate_indexes]
    peak_position = int(np.argmax(hr_mags))
    peak_index = int(candidate_indexes[peak_position])
    peak_magnitude = float(mags[peak_index])
    if peak_magnitude <= 0.0:
        return None

    # Parabolic interpolation improves BPM resolution beyond the raw FFT bin size.
    offset = 0.0
    if 0 < peak_index < mags.size - 1:
        left = float(mags[peak_index - 1])
        center = peak_magnitude
        right = float(mags[peak_index + 1])
        denominator = left - (2.0 * center) + right
        if abs(denominator) > 1e-12:
            offset = 0.5 * (left - right) / denominator
            offset = float(np.clip(offset, -0.5, 0.5))

    f_peak = (peak_index + offset) * freq_step
    bpm = f_peak * 60.0
    if bpm < MIN_HEART_RATE_BPM or bpm > MAX_HEART_RATE_BPM:
        return None

    return round(bpm, 2)
