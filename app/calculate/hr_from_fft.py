import numpy as np

def compute_hr_from_fft(fourier, fs, fft_size):

    mags = np.array(fourier)

    freqs = np.arange(len(mags)) * fs / fft_size

    mask = (freqs >= 0.8) & (freqs <= 2.5)

    freqs_hr = freqs[mask]
    mags_hr = mags[mask]

    if len(freqs_hr) == 0:
        return None

    peak_idx = np.argmax(mags_hr)
    f_peak = freqs_hr[peak_idx]

    return round(f_peak * 60, 2)