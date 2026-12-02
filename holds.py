"""Holds: the outgoing song A kept going under C past where its own music stops,
as its pad stretched, or its kick, bassline or snare looped on the beat (see
a.hold in the plans of strategies.py)."""

import numpy as np
import pyrubberband as pyrb
from scipy import ndimage, signal

from dsp import LOW_CUTOFF_HZ, RATE_EPSILON, fit_length, lr_lowpass, pad_or_trim

HOLD_JOIN_SEC = 0.01
PAD_JOIN_SEC = 0.15
HIT_PRE_SEC = 0.02
KICK_CUTOFF_HZ = 150.0
KICK_HOLD_SEC = 0.22
KICK_RELEASE_SEC = 0.06
SNARE_CUTOFF_HZ = 150.0
SNARE_HOLD_SEC = 0.16
SNARE_RELEASE_SEC = 0.10


def held_a(a_audio: np.ndarray, sr: int, hold: dict) -> np.ndarray:
    """A with the part from the hold's start on replaced by the held sound."""
    if hold["kind"] == "snare":
        start = int(round(hold["from_sec"] * sr)) - int(round(hold["lead_sec"] * sr))
        return np.concatenate([a_audio[:start], _snare_hold(a_audio, sr, hold)])

    start = int(round(hold["from_sec"] * sr))
    need = int(round(hold["duration_sec"] * sr))
    if hold["kind"] == "pad":
        source = a_audio[start:int(round(hold["to_sec"] * sr))]
        rate = len(source) / need
        held = source if abs(rate - 1.0) < RATE_EPSILON else pyrb.time_stretch(source, sr, rate)
        held = fit_length(held, need)
    else:
        held = _groove_loop(a_audio, sr, hold)
    join = min(int((PAD_JOIN_SEC if hold["kind"] == "pad" else HOLD_JOIN_SEC) * sr), need, len(a_audio) - start)
    fade = np.linspace(0.0, 1.0, join)[:, None]
    held = held.copy()
    held[:join] = a_audio[start:start + join] * (1 - fade) + held[:join] * fade
    return np.concatenate([a_audio[:start], held])


def _hit_gate(n: int, sr: int, period: float, hold_sec: float, release_sec: float) -> np.ndarray:
    """Open around the start of every period, closed between."""
    since = np.mod(np.arange(n) / sr, period)
    length = min(HIT_PRE_SEC + hold_sec, period * 0.6)
    attack = np.clip(since / (HIT_PRE_SEC / 2), 0.0, 1.0)
    release = np.clip((length + release_sec - since) / release_sec, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * np.minimum(attack, release))


def _groove_loop(a_audio: np.ndarray, sr: int, hold: dict) -> np.ndarray:
    """A's kick (gated) or bassline from its last bars, repeated on the beat."""
    beat, beats = hold["beat_sec"], hold["loop_beats"]
    start = int(round(hold["loop_start_sec"] * sr))
    bar = beats * beat * sr
    need = int(round(hold["duration_sec"] * sr))
    join = int(HOLD_JOIN_SEC * sr)
    cutoff = KICK_CUTOFF_HZ if hold["kind"] == "kick" else LOW_CUTOFF_HZ
    n = int(np.ceil(bar)) + join
    pad = sr // 2
    low = lr_lowpass(a_audio[max(0, start - pad):start + n + pad], cutoff, sr)[min(start, pad):]
    piece = pad_or_trim(low, n)
    if hold["kind"] == "kick":
        piece = piece * _hit_gate(n, sr, beat, KICK_HOLD_SEC, KICK_RELEASE_SEC)[:, None]
    fade = np.linspace(0.0, 1.0, join)[:, None]
    out = np.zeros((need + n, 2))
    for i in range(int(np.ceil(need / bar))):
        at = int(round(i * bar))
        chunk = piece.copy()
        chunk[-join:] *= 1 - fade
        if i:
            chunk[:join] *= fade
        out[at:at + n] += chunk
    return out[:need]


def _percussive(x: np.ndarray, sr: int) -> np.ndarray:
    """The drum hits of x without its sustained notes (median-filter separation)."""
    out = np.zeros_like(x)
    sos = signal.butter(2, SNARE_CUTOFF_HZ, "high", fs=sr, output="sos")
    for ch in range(x.shape[1]):
        _, _, spec = signal.stft(signal.sosfiltfilt(sos, x[:, ch]), sr, nperseg=1024, noverlap=768)
        mag = np.abs(spec)
        sustained = ndimage.median_filter(mag, (1, 31)) ** 2
        hits = ndimage.median_filter(mag, (31, 1)) ** 2
        _, y = signal.istft(spec * hits / (hits + sustained + 1e-12), sr, nperseg=1024, noverlap=768)
        out[:, ch] = pad_or_trim(y[:, None], len(x))[:, 0]
    return out


def _snare_only(a_audio: np.ndarray, sr: int, start: int, n: int, beat: float) -> np.ndarray:
    """A's snares alone: its hits, open on every second beat from `start`."""
    pad = min(start, sr // 2)
    x = pad_or_trim(a_audio[start - pad:start + n + sr // 2], pad + n + sr // 2)
    hits = _percussive(x, sr)[pad:pad + n]
    return hits * _hit_gate(n, sr, 2 * beat, SNARE_HOLD_SEC, SNARE_RELEASE_SEC)[:, None]


def _snare_hold(a_audio: np.ndarray, sr: int, hold: dict) -> np.ndarray:
    """A from its lead on: thinning out to the snare, then the snare looped and
    faded away. Returns everything from hold from_sec - lead_sec."""
    beat = hold["beat_sec"]
    lead = int(round(hold["lead_sec"] * sr))
    need = int(round(hold["duration_sec"] * sr))
    at = int(round(hold["from_sec"] * sr))
    full = a_audio[at - lead:at]
    snare = _snare_only(a_audio, sr, at - lead, lead, beat)
    gone = (np.sin(np.linspace(0, np.pi / 2, lead)) ** 2)[:, None]
    first = full * (1 - gone) + snare * gone

    bar = hold["loop_beats"] * beat * sr
    n = int(np.ceil(bar))
    piece = _snare_only(a_audio, sr, int(round(hold["loop_start_sec"] * sr)), n, beat)
    loop = np.zeros((need + n, 2))
    for i in range(int(np.ceil(need / bar))):
        start = int(round(i * bar))
        loop[start:start + n] += piece
    loop = loop[:need]
    fade = min(int(round(hold["fade_sec"] * sr)), need)
    loop[need - fade:] *= np.linspace(1, 0, fade)[:, None]
    return np.concatenate([first, loop])
