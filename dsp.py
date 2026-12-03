"""Small signal helpers shared by render.py, holds.py and effects.py. Audio is
float64, shaped (samples, channels)."""

import numpy as np
from scipy import signal

# Band split of the mix: low below this, mid up to HIGH_CUTOFF_HZ, high above.
LOW_CUTOFF_HZ = 250.0
HIGH_CUTOFF_HZ = 2000.0
# Playback rates this close to 1.0 are played as they are.
RATE_EPSILON = 1e-3


def pad_or_trim(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) == n:
        return x
    if len(x) > n:
        return x[:n]
    return np.concatenate([x, np.zeros((n - len(x), x.shape[1]), dtype=x.dtype)], axis=0)


def fit_length(x: np.ndarray, n: int) -> np.ndarray:
    """x resampled linearly to exactly n samples."""
    if len(x) == n:
        return x
    if len(x) < 2:
        return pad_or_trim(x, n)
    idx = np.linspace(0, len(x) - 1, n)
    src = np.arange(len(x))
    return np.stack([np.interp(idx, src, x[:, ch]) for ch in range(x.shape[1])], axis=1)


def lr_lowpass(x: np.ndarray, cutoff: float, sr: int) -> np.ndarray:
    """4th-order Linkwitz-Riley lowpass: two cascaded 2nd-order Butterworths, zero-phase."""
    sos = signal.butter(2, cutoff, btype="low", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, signal.sosfiltfilt(sos, x, axis=0), axis=0)


def highpass(x: np.ndarray, hz: float, sr: int) -> np.ndarray:
    """2nd-order Butterworth highpass, causal."""
    return signal.sosfilt(signal.butter(2, hz, "high", fs=sr, output="sos"), x, axis=0)


def lowpass(x: np.ndarray, hz: float, sr: int) -> np.ndarray:
    """2nd-order Butterworth lowpass, causal."""
    return signal.sosfilt(signal.butter(2, hz, "low", fs=sr, output="sos"), x, axis=0)


def ramp_time(x, start: float, length: float, rate: float):
    """Where time x of a song lands when it plays at 1.0 until `start`, then
    speeds up (or slows down) evenly to `rate` over `length` seconds of its own,
    and keeps that rate after."""
    x = np.asarray(x, dtype=float)
    u = np.maximum(x - start, 0.0)
    inside = np.minimum(u, length)
    k = (rate - 1.0) / length
    ramped = inside if abs(k) < 1e-12 else np.log1p(k * inside) / k
    return np.where(x < start, x, start + ramped + np.maximum(u - length, 0.0) / rate)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2))) + 1e-9
