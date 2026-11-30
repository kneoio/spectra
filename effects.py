"""Effects that end the outgoing song where it cannot be blended well: echo, reverb
and filter sweep. Every effect starts from the untouched signal."""

import numpy as np
from scipy import signal

EDGE_SEC = 0.008
WIDE_CROSSOVER_HZ = 250.0
SWEEP_CUTOFFS_HZ = np.geomspace(60.0, 6000.0, 9)
REVERB_PREDELAY_SEC = 0.02
REVERB_SEED = 7
REVERB_SEND_CURVE = 3.0
REVERB_DRY_FADE_SEC = 0.25


def _highpass(x: np.ndarray, hz: float, sr: int) -> np.ndarray:
    return signal.sosfilt(signal.butter(2, hz, "high", fs=sr, output="sos"), x, axis=0)


def _lowpass(x: np.ndarray, hz: float, sr: int) -> np.ndarray:
    return signal.sosfilt(signal.butter(2, hz, "low", fs=sr, output="sos"), x, axis=0)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2))) + 1e-9


def _edges(x: np.ndarray, sr: int) -> np.ndarray:
    n = min(int(EDGE_SEC * sr), len(x) // 2)
    gain = np.ones(len(x))
    gain[:n] = np.linspace(0, 1, n)
    gain[len(x) - n:] = np.linspace(1, 0, n)
    return x * gain[:, None]


def widen(x: np.ndarray, sr: int, amount: np.ndarray) -> np.ndarray:
    """Stereo width per sample: 0 leaves the sound alone, 1 doubles the side
    signal. The low end stays as it is."""
    side = (x[:, 0] - x[:, 1]) / 2
    sos = signal.butter(2, WIDE_CROSSOVER_HZ, "high", fs=sr, output="sos")
    extra = signal.sosfiltfilt(sos, side) * amount
    return x + np.stack([extra, -extra], axis=1)


def echo_tail(source: np.ndarray, sr: int, delay_sec: float, feedback: float, repeats: int, length: int,
              drastic: bool, loudness: float, pans: list[float]) -> np.ndarray:
    """`source` (at least near `loudness`) repeated every delay_sec, each time quieter, thinner and darker, at
    its own place in `pans` (-1 left to 1 right); a drastic one also gets slightly saturated."""
    out = np.zeros((length, 2))
    sound = _edges(_highpass(source, 120.0, sr), sr)
    level = max(_rms(sound), 0.6 * loudness)
    for n in range(repeats):
        at = int(round(n * delay_sec * sr))
        if at >= length:
            break
        sound = _lowpass(_highpass(sound, 160.0 if drastic else 220.0, sr), 9000.0 if drastic else 7000.0, sr)
        if drastic:
            drive = 0.35 / max(float(np.abs(sound).max()), 1e-6) * (1 + 0.15 * n)
            sound = np.tanh(sound * drive) / drive
        sound *= level * feedback ** n / _rms(sound)
        pan = pans[n]
        left, right = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
        piece = _edges(sound, sr)[:length - at]
        mono = piece.mean(axis=1, keepdims=True)
        spread = piece * (1 - abs(pan)) + mono * abs(pan)
        out[at:at + len(piece)] += spread * (np.array([left, right]) * np.sqrt(2))
    return _fade_end(out, sr)


def reverb_send(a: np.ndarray, sr: int, start: int, cut: int, effect: dict, length: int) -> np.ndarray:
    """The reverb of A from `start` on, for `length` samples. It is fed more and
    more up to the cut (mostly by the last second), so it grows under A instead of
    starting at the cut. `level` is its loudness at the cut relative to A; the
    impulse is wide decaying noise that gets darker."""
    decay = effect["decay_sec"]
    rng = np.random.default_rng(REVERB_SEED)
    n = int(decay * sr)
    t = np.arange(n) / sr
    noise = rng.standard_normal((n, 2))
    bright = noise * np.exp(-6.9 * t / (decay * 0.45))[:, None]
    dark = _lowpass(noise, 1800.0, sr) * 2.0 * np.exp(-6.9 * t / decay)[:, None]
    impulse = np.concatenate([np.zeros((int(REVERB_PREDELAY_SEC * sr), 2)), bright * 0.5 + dark])
    impulse = _highpass(impulse, 220.0, sr)

    source = a[start:cut] * (np.linspace(0, 1, cut - start) ** REVERB_SEND_CURVE)[:, None]
    wet = signal.fftconvolve(_highpass(source, 180.0, sr), impulse, axes=0)[:length]
    out = np.zeros((length, 2))
    out[:len(wet)] = wet
    at = cut - start
    out *= effect["level"] * _rms(a[cut - int(2 * sr):cut]) / _rms(out[at:at + int(0.4 * sr)])
    return _fade_end(auto_pan(out, sr, effect["pan_path"], at), sr)


def auto_pan(x: np.ndarray, sr: int, path: list[list[float]], at: int) -> np.ndarray:
    """Move x along `path`, [seconds from `at`, side] points with side from -1
    (left) to 1 (right), smoothly. Centered before `at`; power changes by 2-3 dB at most."""
    t = (np.arange(len(x)) - at) / sr
    times, sides = np.array(path).T
    k = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2)
    f = np.clip((t - times[k]) / (times[k + 1] - times[k]), 0, 1)
    side = sides[k] + (sides[k + 1] - sides[k]) * f * f * (3 - 2 * f)
    mono = x.mean(axis=1, keepdims=True) * np.sqrt(2)
    amount = np.abs(side)[:, None]
    body = x * np.sqrt(1 - amount) + mono * np.sqrt(amount)
    gain = np.stack([np.cos((side + 1) * np.pi / 4), np.sin((side + 1) * np.pi / 4)], axis=1) * np.sqrt(2)
    return body * gain


def _fade_end(x: np.ndarray, sr: int) -> np.ndarray:
    n = min(int(0.6 * sr), len(x))
    x[len(x) - n:] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, n)))[:, None]
    return x


def sweep(x: np.ndarray, sr: int, position: np.ndarray, kind: str) -> np.ndarray:
    """Moving filter: position 0 is the untouched sound, 1 the strongest filter
    (highpass: bass gone up to 6 kHz; lowpass: only the bottom left)."""
    cutoffs = SWEEP_CUTOFFS_HZ if kind == "high" else SWEEP_CUTOFFS_HZ[::-1]
    steps = len(cutoffs)
    place = np.clip(position, 0, 1) * steps
    out = x * np.clip(1 - place, 0, 1)[:, None]
    for i, hz in enumerate(cutoffs, start=1):
        weight = np.clip(1 - np.abs(place - i), 0, 1)
        if weight.any():
            sos = signal.butter(2, hz, kind, fs=sr, output="sos")
            out += signal.sosfiltfilt(sos, x, axis=0) * weight[:, None]
    return out


def end_with_effect(a: np.ndarray, sr: int, effect: dict, start_sec: float, stop_sec: float) -> np.ndarray:
    """A up to stop_sec with its effect: after cut_sec only the effect is left."""
    total = int(round(stop_sec * sr))
    start, cut = int(round(start_sec * sr)), int(round(effect["cut_sec"] * sr))
    kind, drastic = effect["kind"], effect["drastic"]
    out = np.zeros((total, 2))
    cut = min(cut, len(a), total)
    out[:cut] = a[:cut]

    if kind == "filter":
        n = cut - start
        out[start:cut] = sweep(a[start:cut], sr, np.linspace(0, 1, n) ** 0.8, "high")
        out[start:cut] = widen(out[start:cut], sr, np.linspace(0, effect["width"], n))
        return out

    n = cut - start
    out[start:cut] = widen(a[start:cut], sr, np.linspace(0, 1, n) ** 2 * effect["width"])
    edge = min(int((REVERB_DRY_FADE_SEC if kind == "reverb" else EDGE_SEC) * sr), n)
    out[cut - edge:cut] *= np.linspace(1, 0, edge)[:, None]
    room = total - cut
    if kind == "echo":
        source = a[cut - int(round(effect["source_sec"] * sr)):cut]
        out[cut:] += echo_tail(source, sr, effect["delay_sec"], effect["feedback"], effect["repeats"], room, drastic,
                               _rms(a[start:cut]), effect["pans"]) * effect["level"]
    else:
        out[start:] += reverb_send(a, sr, start, cut, effect, total - start)
    return out
