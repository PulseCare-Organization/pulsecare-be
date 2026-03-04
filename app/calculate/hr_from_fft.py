import numpy as np

def compute_hr_from_fft(fourier: list[float], fs: int) -> float | None:
    if not fourier or len(fourier) < 4:
        return None

    N = len(fourier)
    magnitudes = np.array(fourier)

    freqs = np.fft.fftfreq(N, d=1/fs)

    mask = freqs > 0
    freqs = freqs[mask]
    magnitudes = magnitudes[mask]

    hr_mask = (freqs >= 0.7) & (freqs <= 3.5)

    freqs_hr = freqs[hr_mask]
    magnitudes_hr = magnitudes[hr_mask]

    if len(freqs_hr) == 0:
        return None

    peak_idx = np.argmax(magnitudes_hr)
    f_peak = freqs_hr[peak_idx]

    return round(float(f_peak * 60), 2)