"""Effects that end the outgoing song where it cannot be blended well: echo, reverb,
filter sweep, and the drops into C: tape stop, beat roll and noise riser. Every effect starts from the untouched signal."""

import numpy as np
from scipy import signal

from dsp import highpass, lowpass, pad_or_trim, rms

EDGE_SEC = 0.008
WIDE_CROSSOVER_HZ = 250.0
SWEEP_CUTOFFS_HZ = np.geomspace(60.0, 6000.0, 9)
RING_FROM_HZ, RING_FULL_HZ = 250.0, 900.0
# A filter that takes a song away comes in gently: its progress to this power.
SWEEP_EASE = 1.4
REVERB_PREDELAY_SEC = 0.02
REVERB_SEED = 7
REVERB_SEND_CURVE = 2.0
# A big reverb is fed the whole way, so there is much more of A in it.
BIG_REVERB_SEND_CURVE = 1.0
REVERB_DRY_FADE_SEC = 0.25
# A tape stop fades out over this last share of its brake.
BRAKE_FADE_SHARE = 0.35
# Beat roll: each repeat fades in and out this fast; A is highpassed up to this
# far (see sweep) and turned up this much by the end.
ROLL_EDGE_SEC = 0.003
ROLL_SWEEP = 0.75
ROLL_GAIN = 1.15
# Noise riser: the same noise every time; A is highpassed up to this far under
# it; after the peak it falls away over this many beats.
RISER_SEED = 11
RISER_A_SWEEP = 0.7
RISER_TAIL_BEATS = 2
RISER_PEAK_SEC = 0.25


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
    """`source` (at least near `loudness`) repeated every delay_sec, each time
    quieter, thinner and darker, at its own place in `pans` (-1 left to 1 right);
    a drastic one also gets slightly saturated."""
    out = np.zeros((length, 2))
    sound = _edges(highpass(source, 120.0, sr), sr)
    level = max(rms(sound), 0.6 * loudness)
    for n in range(repeats):
        at = int(round(n * delay_sec * sr))
        if at >= length:
            break
        sound = lowpass(highpass(sound, 160.0 if drastic else 220.0, sr), 9000.0 if drastic else 7000.0, sr)
        if drastic:
            drive = 0.35 / max(float(np.abs(sound).max()), 1e-6) * (1 + 0.15 * n)
            sound = np.tanh(sound * drive) / drive
        sound *= level * feedback ** n / rms(sound)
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
    dark = lowpass(noise, 1800.0, sr) * 2.0 * np.exp(-6.9 * t / decay)[:, None]
    impulse = np.concatenate([np.zeros((int(REVERB_PREDELAY_SEC * sr), 2)), bright * 0.5 + dark])
    impulse = highpass(impulse, 220.0, sr)

    source = a[start:cut] * (np.linspace(0, 1, cut - start) ** (BIG_REVERB_SEND_CURVE if effect.get("drastic") else REVERB_SEND_CURVE))[:, None]
    wet = signal.fftconvolve(highpass(source, 180.0, sr), impulse, axes=0)[:length]
    out = np.zeros((length, 2))
    out[:len(wet)] = wet
    at = cut - start
    out *= effect["level"] * rms(a[cut - int(2 * sr):cut]) / rms(out[at:at + int(0.4 * sr)])
    return _fade_end(pan_along(out, sr, effect["pan_path"], at), sr)


def pan_along(x: np.ndarray, sr: int, path: list[list[float]], at: int) -> np.ndarray:
    """Move x along `path`, [seconds from `at`, side] points with side from -1
    (left) to 1 (right), smoothly. Centered before `at`; power changes by 2-3 dB
    at most."""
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


def tape_stop(a: np.ndarray, sr: int, at: int, brake_sec: float) -> np.ndarray:
    """A from sample `at`, slowing down evenly from its own speed to a halt over
    brake_sec, pitch falling with it, like a turntable switched off."""
    n = int(round(brake_sec * sr))
    t = np.arange(n) / sr
    pos = at + sr * (t - t * t / (2 * brake_sec))
    src = np.arange(len(a))
    out = np.stack([np.interp(pos, src, a[:, ch]) for ch in range(a.shape[1])], axis=1)
    fade = int(n * BRAKE_FADE_SHARE)
    out[n - fade:] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, fade)))[:, None]
    return out


BACKSPIN_SPEED = 4.0  # how fast the record is thrown back, times its own speed


def backspin(a: np.ndarray, sr: int, at: int, spin_sec: float) -> np.ndarray:
    """A from sample `at` back the way it came, thrown fast and coming to rest, as a
    hand spins a record back."""
    n = int(round(spin_sec * sr))
    u = np.arange(n) / n
    pos = at - sr * spin_sec * BACKSPIN_SPEED * (1 - (1 - u) ** 3) / 3
    src = np.arange(len(a))
    out = np.stack([np.interp(pos, src, a[:, ch]) for ch in range(a.shape[1])], axis=1)
    edge = min(int(EDGE_SEC * sr), n)
    out[:edge] *= np.linspace(0, 1, edge)[:, None]
    fade = int(n * BRAKE_FADE_SHARE)
    out[n - fade:] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, fade)))[:, None]
    return out


def beat_roll(a: np.ndarray, sr: int, at: int, effect: dict) -> np.ndarray:
    """A from sample `at` for the length of the roll: per [beats, times] of its
    pattern, the first `beats` beats from `at` played `times` times, so the
    repeats get shorter and faster; thinning out and a little louder to the end."""
    beat = effect["beat_sec"]
    n = int(round(sum(beats * times for beats, times in effect["pattern"]) * beat * sr))
    out = np.zeros((n, 2))
    edge = int(ROLL_EDGE_SEC * sr)
    pos, first = 0.0, True
    for beats, times in effect["pattern"]:
        size = int(round(beats * beat * sr))
        piece = pad_or_trim(a[at:at + size], size).copy()
        piece[size - edge:] *= np.linspace(1, 0, edge)[:, None]
        for _ in range(times):
            chunk = piece.copy()
            if not first:
                chunk[:edge] *= np.linspace(0, 1, edge)[:, None]
            first = False
            start = int(round(pos * sr))
            chunk = chunk[:max(0, n - start)]
            out[start:start + len(chunk)] += chunk
            pos += beats * beat
    shape = np.linspace(0, 1, n) ** 1.5
    return sweep(out, sr, shape * ROLL_SWEEP, "high") * (1 + (ROLL_GAIN - 1) * shape)[:, None]


def chop(a: np.ndarray, sr: int, at: int, effect: dict) -> np.ndarray:
    """For run_sec: the sound at `at` cut into the pattern's ever shorter pieces,
    each played higher than the last (an octave up by the end) under rising
    noise."""
    beat = effect["beat_sec"]
    out = np.zeros((int(round(effect["run_sec"] * sr)), 2))
    beats_in_all = sum(beats * times for beats, times in effect["pattern"])
    edge = int(ROLL_EDGE_SEC * sr)
    pos = 0.0
    for beats, times in effect["pattern"]:
        size = int(round(beats * beat * sr))
        for _ in range(times):
            read = at + np.arange(size) * (1 + (2 ** effect.get("octaves", 1) - 1) * pos / beats_in_all)
            piece = np.stack([np.interp(read, np.arange(len(a)), a[:, ch]) for ch in range(2)], axis=1)
            piece[:edge] *= np.linspace(0, 1, edge)[:, None]
            piece[size - edge:] *= np.linspace(1, 0, edge)[:, None]
            start = int(round(pos * beat * sr))
            out[start:start + size] += piece[:max(0, len(out) - start)]
            pos += beats
    n = min(int(round(beats_in_all * beat * sr)), len(out))
    out[:n] = sweep(out[:n], sr, np.linspace(0, 1, n) ** 1.5 * ROLL_SWEEP, "high")
    noise = riser(a, sr, at, {"rise_sec": n / sr, "beat_sec": beat, "level": effect["level"]})[:n]
    noise[n - edge:] *= np.linspace(1, 0, edge)[:, None]
    out[:n] += noise
    return out


def riser(a: np.ndarray, sr: int, at: int, effect: dict) -> np.ndarray:
    """Noise from sample `at`: rising from dark and quiet to bright over
    rise_sec, peaking at `level` against A there, then falling away dark over
    RISER_TAIL_BEATS. Kept out of the bass."""
    n = int(round(effect["rise_sec"] * sr))
    tail = int(round(RISER_TAIL_BEATS * effect["beat_sec"] * sr))
    noise = np.random.default_rng(RISER_SEED).standard_normal((n + tail, 2))
    t = np.linspace(0, 1, n)
    rise = sweep(noise[:n], sr, 1 - 0.95 * t ** 0.7, "low") * (t ** 2.5)[:, None]
    f = np.linspace(0, 1, tail)
    fall = sweep(noise[n:], sr, 0.05 + 0.85 * f, "low") * np.exp(-5 * f)[:, None]
    out = highpass(np.concatenate([rise, fall]), 300.0, sr)
    peak = int(RISER_PEAK_SEC * sr)
    return out * effect["level"] * rms(a[at:at + n]) / rms(out[n - peak:n])


def sweep(x: np.ndarray, sr: int, position: np.ndarray, kind: str, resonance: float = 0.0) -> np.ndarray:
    """Moving filter: position 0 is the untouched sound, 1 the strongest filter
    (highpass: bass gone up to 6 kHz; lowpass: only the bottom left). With
    resonance the filter rings at its cutoff, this much on top: nothing at the
    low cutoffs, where a ring is a boom that switches on, and all of it higher up."""
    cutoffs = SWEEP_CUTOFFS_HZ if kind == "high" else SWEEP_CUTOFFS_HZ[::-1]
    steps = len(cutoffs)
    place = np.clip(position, 0, 1) * steps
    out = x * np.clip(1 - place, 0, 1)[:, None]
    for i, hz in enumerate(cutoffs, start=1):
        weight = np.clip(1 - np.abs(place - i), 0, 1)
        if weight.any():
            sos = signal.butter(2, hz, kind, fs=sr, output="sos")
            filtered = signal.sosfiltfilt(sos, x, axis=0)
            ring = resonance * np.clip(np.log(hz / RING_FROM_HZ) / np.log(RING_FULL_HZ / RING_FROM_HZ), 0.0, 1.0)
            if ring:
                peak = signal.iirpeak(hz, 3.0, fs=sr)
                filtered += ring * signal.lfilter(*peak, x, axis=0)
            out += filtered * weight[:, None]
    return out


# The filter sweep ending rings at its cutoff, this much on top.
FILTER_RESONANCE = 2.5


# The filter sweep ending also throws what is above PAN_FROM_HZ from side to side, once there
# and back every PAN_BEATS; the kick and bass stay in the middle. It grows from nothing to
# PAN_DEPTH at PAN_FULL_AT of the way to the cut, before A's mids have faded.
PAN_FROM_HZ = 250.0
PAN_BEATS, PAN_DEPTH = 2.0, 0.8
PAN_FULL_AT = 0.6


def auto_pan(x: np.ndarray, sr: int, beat: float, beats: float, depth: float) -> np.ndarray:
    """x with its mids and highs swinging left and right in time, starting from the middle.
    Only the difference of the sides is added to: in mono it is as before, bar the level
    taken off at the far ends of the swing so that it gets no louder."""
    low = signal.sosfiltfilt(signal.butter(4, PAN_FROM_HZ, "low", fs=sr, output="sos"), x, axis=0)
    high = x - low
    n = len(x)
    swing = np.clip(np.linspace(0, 1 / PAN_FULL_AT, n), 0, 1) * depth * np.sin(2 * np.pi * np.arange(n) / sr / (beats * beat))
    moved = high.mean(axis=1) * swing
    out = high + np.stack([moved, -moved], axis=1)
    return low + out * ((1 + swing ** 2) ** -0.25)[:, None]


def end_with_effect(a: np.ndarray, sr: int, effect: dict, start_sec: float, stop_sec: float) -> np.ndarray:
    """A up to stop_sec with its effect: after cut_sec only the effect is left."""
    total = int(round(stop_sec * sr))
    start, cut = int(round(start_sec * sr)), int(round(effect["cut_sec"] * sr))
    kind, drastic = effect["kind"], effect["drastic"]
    out = np.zeros((total, 2))
    cut = min(cut, len(a), total)
    out[:cut] = a[:cut]

    if kind == "tape_stop":
        brake = tape_stop(a, sr, cut, effect["brake_sec"])[:total - cut]
        out[cut:cut + len(brake)] = brake
        return out

    if kind == "cut":
        edge = min(int(EDGE_SEC * sr), cut)
        out[cut - edge:cut] *= np.linspace(1, 0, edge)[:, None]
        return out

    if kind == "backspin":
        spin = backspin(a, sr, cut, effect["spin_sec"])[:total - cut]
        out[cut:cut + len(spin)] = spin
        return out

    if kind == "beat_roll":
        roll = beat_roll(a, sr, cut, effect)[:total - cut]
        out[cut:cut + len(roll)] = roll
        return out

    if kind == "chop":
        chopped = chop(a, sr, cut, effect)[:total - cut]
        out[cut:cut + len(chopped)] = chopped
        return out

    if kind == "riser":
        hit = min(cut + int(round(effect["rise_sec"] * sr)), len(a), total)
        n = hit - cut
        out[cut:hit] = sweep(a[cut:hit], sr, np.linspace(0, 1, n) ** 1.5 * RISER_A_SWEEP, "high")
        edge = min(int(EDGE_SEC * sr), n)
        out[hit - edge:hit] *= np.linspace(1, 0, edge)[:, None]
        noise = riser(a, sr, cut, effect)[:total - cut]
        out[cut:cut + len(noise)] += noise
        return out

    if kind == "filter":
        n = cut - start
        out[start:cut] = sweep(a[start:cut], sr, np.linspace(0, 1, n) ** SWEEP_EASE, "high",
                               effect.get("ring", FILTER_RESONANCE))
        out[start:cut] = widen(out[start:cut], sr, np.linspace(0, effect["width"], n))
        out[start:cut] = auto_pan(out[start:cut], sr, effect["beat_sec"], effect.get("pan_beats", PAN_BEATS),
                                  effect.get("pan_depth", PAN_DEPTH))
        return out

    n = cut - start
    out[start:cut] = widen(a[start:cut], sr, np.linspace(0, 1, n) ** 2 * effect["width"])
    edge = min(int((REVERB_DRY_FADE_SEC if kind == "reverb" else EDGE_SEC) * sr), n)
    out[cut - edge:cut] *= np.linspace(1, 0, edge)[:, None]
    room = total - cut
    if kind == "echo":
        source = a[cut - int(round(effect["source_sec"] * sr)):cut]
        out[cut:] += echo_tail(source, sr, effect["delay_sec"], effect["feedback"], effect["repeats"], room, drastic,
                               rms(a[start:cut]), effect["pans"]) * effect["level"]
    else:
        out[start:] += reverb_send(a, sr, start, cut, effect, total - start)
    return out
