"""Mix plan for A (outgoing, tail map) -> C (incoming, head map) from spectra
spectral maps: beat-aligned entry/exit points, tempo rate, gain match and
per-band-group crossfade automation placed where the two maps clash least."""

import zlib

import numpy as np

from strategies import (BASS_LOOP_BEATS, Strategy, drumminess, fade_start, find_groove, find_snare, pad_at_end,
                        pad_at_start)

SCORE_BANDS = ("sub", "bass")
BAND_GROUPS = {"low": ("sub", "bass"), "mid": ("low_mid", "mid"), "high": ("high_mid", "presence", "air")}
OVERLAP_BEATS = (8, 16, 32, 64)
C_ENTRY_BEATS = 8
BEATS_PER_BAR = 4
MAX_TEMPO_SHIFT = 0.08
# In a transition C must not be heard slowing down after the mix, so it may be
# sped up to match A only this little; slowed down to match, it speeds up after.
MAX_TRANSITION_SPEEDUP = 0.02
# Beats are only matched if C's own come within this many beats of its entry.
MAX_LATE_BEATS = 8
RATE_RETURN_BEATS = 32
# Audio of C left after its tempo curve: a transition clip ends on C's own samples.
C_END_MARGIN_SEC = 0.5
MIN_GRID_STRENGTH = 0.3
GRID_SOURCES = ("beats", "kicks")
SILENCE_DB = 30.0
CONTEXT_SEC = 2.0
MAX_GAIN_DB = 6.0
MUTE_DB = -60.0
CUT_WEIGHT = 0.3
ALTERNATIVES = 3

# Holds: the outgoing song is kept going (groove loop or stretched pad) under C.
HOLD_LEAD_BEATS = 8
HOLD_BEATS = 16
HOLD_BEATS_CHOICES = (12, 16, 20)
KICK_LOOP_BEATS = 4
SNARE_LOOP_BEATS = 4
HOLD_PRE_SEC = 0.02
SWAP_GROOVE_BEATS = 8
PAD_OVERLAP_SEC = (13.0, 18.0)
PAD_MIN_OVERLAP_SEC = (10.0, 14.0)
PAD_CLASH_OVERLAP_SEC = (8.0, 11.0)
PAD_MAX_STRETCH = 2.0
PAD_LEAD_SEC = 1.0  # original pad before the stretched part, so the clip starts on A's own samples
PAD_END_MARGIN_SEC = 0.5
# A straight grid is trusted this many beats past the groove it was fitted on.
GROOVE_TRUST_BEATS = 16

# Effects: A ends in one where the songs cannot be blended well.
BAD_SCORE = 0.45
EFFECT_LEAD_BEATS = 4
EFFECT_BPM_RANGE = (80.0, 160.0)
SOFT_DRUMS = 6.5
BIG_ROOM_SEC = 4.0
BIG_ONE_IN = 4
FILTER_BEATS = [8, 16, 16, 24]
FILTER_BASS_SWAP = (0.35, 0.5)
# How much each mix may differ: (low, high) is any value between, [..] one of the
# list. Whole beats only where the beat is involved; pitch is never varied.
ECHO = {"feedback": (0.70, 0.80), "delay_beats": [0.75, 1.0, 1.0], "enter_beats": [3, 4, 5],
        "tail_beats": [6, 8, 10], "level": (0.85, 1.15), "pan_depth": (0.4, 0.7)}
BIG_ECHO = {"feedback": (0.84, 0.89), "delay_beats": [0.5, 0.75, 1.0], "enter_beats": [4, 6, 8],
            "tail_beats": [12, 16, 20], "level": (0.9, 1.25), "pan_depth": (0.65, 1.0)}
REVERB = {"decay_sec": (6.5, 10.0), "level": (0.35, 0.5), "enter_sec": (0.8, 1.8), "tail_sec": (4.5, 6.5),
          "pan_depth": (0.3, 0.55)}
BIG_REVERB = {"decay_sec": (16.0, 26.0), "level": (0.45, 0.6), "enter_sec": (1.5, 3.0), "tail_sec": (9.0, 14.0),
              "pan_depth": (0.55, 0.9)}
WIDTH = (0.4, 0.8)
BIG_WIDTH = (0.8, 1.1)
PAN_STEP_BEATS = [1, 2, 2, 4]
PAN_SWAP_CHANCE = 0.8


class Track:
    def __init__(self, m: dict):
        self.times = np.asarray(m["times"], dtype=float)
        self.hop = float(m["hop_sec"])
        self.bands = [b["name"] for b in m["bands"]]
        self.power = 10 ** (np.array([m["levels_db"][n] for n in self.bands], dtype=float) / 10)
        self.rms_db = np.asarray(m["rms_db"], dtype=float)
        self.beats = np.asarray(m["beats"], dtype=float)
        self.low_onsets = np.asarray(m.get("low_onsets", []), dtype=float)
        self.bpm = float(m["bpm"])
        self.duration = float(m.get("file_duration_sec", self.times[-1]))
        self.key = m["key"]
        self.scale = m["scale"]

    def index(self, t):
        i = np.round((np.asarray(t, dtype=float) - self.times[0]) / self.hop).astype(int)
        return np.clip(i, 0, len(self.times) - 1)

    def mean_rms_db(self, t0: float, t1: float) -> float:
        i0, i1 = self.index(t0), self.index(t1)
        p = 10 ** (self.rms_db[i0:max(i1, i0 + 1)] / 10)
        return float(10 * np.log10(p.mean() + 1e-12))

    def group_power(self, group: str, t) -> np.ndarray:
        rows = [self.bands.index(n) for n in BAND_GROUPS[group]]
        return self.power[rows][:, self.index(t)].sum(axis=0)


def tempo_rate(bpm_a: float, bpm_c: float, max_speedup: float = MAX_TEMPO_SHIFT) -> tuple[float, bool]:
    if bpm_a <= 0 or bpm_c <= 0:
        return 1.0, False
    rate = min((bpm_a / bpm_c * f for f in (0.5, 1.0, 2.0)), key=lambda r: abs(r - 1))
    if abs(rate - 1) > MAX_TEMPO_SHIFT or rate - 1 > max_speedup:
        return 1.0, False
    return rate, True


PITCH_CLASSES = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6,
                 "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}


def camelot(key: str, scale: str) -> str:
    pc = PITCH_CLASSES[key]
    if scale == "minor":
        return f"{(7 * (pc + 3) + 7) % 12 + 1}A"
    return f"{(7 * pc + 7) % 12 + 1}B"


def keys_compatible(a: str, c: str) -> bool:
    na, la, nc, lc = int(a[:-1]), a[-1], int(c[:-1]), c[-1]
    if na == nc:
        return True
    return la == lc and (na - nc) % 12 in (1, 11)


def _phase(anchors: np.ndarray, period: float) -> tuple[float, float]:
    """Circular mean of anchor times modulo the beat period: (phase_sec, strength 0..1)."""
    z = np.exp(2j * np.pi * (anchors % period) / period).mean()
    return float((np.angle(z) % (2 * np.pi)) / (2 * np.pi) * period), float(abs(z))


def _beat_grid(track: Track, grid: str) -> tuple[np.ndarray, dict]:
    """Regular grid at the track's BPM, phased on detected beats; with
    grid="kicks", on low-band onsets (kick hits) when they are periodic
    enough, falling back to detected beats."""
    period = 60 / track.bpm
    t0, t1 = track.times[0], track.times[-1]
    source, phase, strength = "none", t0, 0.0
    if grid == "kicks" and len(track.low_onsets):
        phase, strength = _phase(track.low_onsets, period)
        source = "low_onsets"
    if strength < MIN_GRID_STRENGTH and len(track.beats):
        phase, strength = _phase(track.beats, period)
        source = "beats"
    first = phase + np.ceil((t0 - phase) / period) * period
    return np.arange(first, t1, period), {"source": source, "strength": round(strength, 3)}


def _content_bounds(track: Track) -> tuple[float, float]:
    loud = np.nonzero(track.rms_db > track.rms_db.max() - SILENCE_DB)[0]
    return float(track.times[loud[0]]), float(track.times[loud[-1]])


def _score(a: Track, c: Track, a_in: float, c_in: float, length: float, rate: float, a_end: float) -> dict:
    k = np.arange(int(length / a.hop)) * a.hop
    rows = [a.bands.index(n) for n in SCORE_BANDS]
    pa = a.power[rows][:, a.index(a_in + k)]
    pc = c.power[rows][:, c.index(c_in + k * rate)]

    a_ctx = a.mean_rms_db(a_in - CONTEXT_SEC, a_in)
    c_out = c_in + length * rate
    c_ctx = c.mean_rms_db(c_out, c_out + CONTEXT_SEC)
    gain_db = float(np.clip(a_ctx - c_ctx, -MAX_GAIN_DB, MAX_GAIN_DB))
    pc = pc * 10 ** (gain_db / 10)

    masking = float(2 * np.minimum(pa, pc).sum() / ((pa + pc).sum() + 1e-12))
    continuity = abs(a_ctx - c_ctx - gain_db) / 12
    cut = CUT_WEIGHT * max(0.0, a_end - (a_in + length)) / max(a_end - a.times[0], 1e-6)
    return {
        "total": float(masking + continuity + cut),
        "masking": masking,
        "continuity": continuity,
        "cut": float(cut),
        "c_gain_db": gain_db,
    }


def _clash_center(a: Track, c: Track, group: str, a_in: float, c_in: float, rate: float,
                  beat: float, n_beats: int) -> float:
    """Bar boundary inside the overlap where the group's combined energy of A and
    C (over one bar around it) is lowest."""
    bars = [j * beat for j in range(BEATS_PER_BAR, n_beats, BEATS_PER_BAR)] or [n_beats * beat / 2]
    window = np.arange(-BEATS_PER_BAR / 2, BEATS_PER_BAR / 2, a.hop / beat) * beat

    def energy(t: float) -> float:
        return float((a.group_power(group, a_in + t + window)
                      + c.group_power(group, c_in + (t + window) * rate)).mean())

    return min(bars, key=energy)


def _keyframe(t: float, a_db: float, c_db: float, a_in: float, c_in: float, rate: float) -> dict:
    return {
        "t": round(float(t), 3),
        "a_time": round(a_in + t, 3),
        "c_time": round(c_in + t * rate, 3),
        "a_db": round(float(max(a_db, MUTE_DB)), 1),
        "c_db": round(float(max(c_db, MUTE_DB)), 1),
    }


def _automation(a: Track, c: Track, a_in: float, c_in: float, rate: float, beat: float, n_beats: int) -> dict:
    length = n_beats * beat
    kf = lambda t, ad, cd: _keyframe(t, ad, cd, a_in, c_in, rate)
    result = {}

    swap = _clash_center(a, c, "low", a_in, c_in, rate, beat, n_beats)
    ramp = beat / 8
    result["low"] = [
        kf(0, 0, MUTE_DB),
        kf(swap - ramp, 0, MUTE_DB),
        kf(swap + ramp, MUTE_DB, 0),
        kf(length, MUTE_DB, 0),
    ]

    for group in ("mid", "high"):
        center = _clash_center(a, c, group, a_in, c_in, rate, beat, n_beats)
        half = min(BEATS_PER_BAR * beat, center, length - center)
        frames = [kf(0, 0, MUTE_DB)]
        for f in np.linspace(0, 1, 5):
            gain_a = 20 * np.log10(max(np.cos(f * np.pi / 2), 1e-6))
            gain_c = 20 * np.log10(max(np.sin(f * np.pi / 2), 1e-6))
            frames.append(kf(center - half + 2 * half * f, gain_a, gain_c))
        frames.append(kf(length, MUTE_DB, 0))
        result[group] = [f for i, f in enumerate(frames) if i == 0 or f["t"] > frames[i - 1]["t"]]

    return result


def _tempo(c: Track, c_in: float, rate: float, length: float) -> list[dict]:
    """C playback rate on C's own timeline: held during the overlap, then ramped
    linearly back to 1.0 over RATE_RETURN_BEATS of C, or less if C's audio ends
    sooner (C may be only an excerpt of the song)."""
    c_out = c_in + length * rate
    frames = [
        {"c_time": round(c_in, 3), "rate": round(rate, 4)},
        {"c_time": round(c_out, 3), "rate": round(rate, 4)},
    ]
    if rate != 1.0:
        back = min(c_out + RATE_RETURN_BEATS * 60 / c.bpm, c.duration - C_END_MARGIN_SEC)
        frames.append({"c_time": round(max(back, c_out), 3), "rate": 1.0})
    return frames


def _fade_frames(start: float, end: float, length: float, side: str) -> list[tuple[float, float]]:
    """(t, dB) of one side's equal-power fade between start and end."""
    curve = np.cos if side == "a" else np.sin
    frames = [(start + (end - start) * f, 20 * np.log10(max(curve(f * np.pi / 2), 1e-6)))
              for f in np.linspace(0, 1, 9)]
    frames = [(0.0, frames[0][1])] + frames + [(length, frames[-1][1])]
    return [p for i, p in enumerate(frames) if i == 0 or p[0] > frames[i - 1][0] + 1e-6]


def _two_fades(kf, a_fade: tuple[float, float], c_fade: tuple[float, float], length: float) -> list[dict]:
    a_pts, c_pts = _fade_frames(*a_fade, length, "a"), _fade_frames(*c_fade, length, "c")
    times = sorted({round(t, 4) for t, _ in a_pts + c_pts})
    a_db = np.interp(times, *zip(*a_pts))
    c_db = np.interp(times, *zip(*c_pts))
    return [kf(t, ad, cd) for t, ad, cd in zip(times, a_db, c_db)]


def _gain_db(a: Track, c: Track, a_in: float, c_out: float) -> float:
    diff = a.mean_rms_db(a_in - CONTEXT_SEC, a_in) - c.mean_rms_db(c_out, c_out + CONTEXT_SEC)
    return float(np.clip(diff, -MAX_GAIN_DB, MAX_GAIN_DB))


def _hold_plan(strategy: Strategy, a: Track, c: Track, a_in: float, c_in: float, rate: float, matched: bool,
               length: float, beats: int, special: dict, automation: dict,
               grid_a: dict, grid_c: dict, delay: float = 0.0) -> dict:
    cam_a, cam_c = camelot(a.key, a.scale), camelot(c.key, c.scale)
    return {
        "strategy": strategy.value,
        "strategy_name": strategy.label,
        "a": {
            "mix_start_sec": round(a_in, 3),
            "stop_sec": round(a_in + length, 3),
            "bpm": a.bpm,
            "key": f"{a.key} {a.scale}",
            "camelot": cam_a,
            "grid": grid_a,
            **special,
        },
        "c": {
            "start_from_sec": round(c_in, 3),
            "delay_sec": round(delay, 3),
            "playback_rate": round(rate, 4),
            "gain_db": round(_gain_db(a, c, a_in, c_in + (length - delay) * rate), 1) + 0.0,
            "bpm": c.bpm,
            "key": f"{c.key} {c.scale}",
            "camelot": cam_c,
            "grid": grid_c,
        },
        "overlap_beats": beats,
        "overlap_sec": round(length, 3),
        "tempo_matched": matched,
        "key_compatible": keys_compatible(cam_a, cam_c),
        "score": None,
        "tempo": _tempo(c, c_in, rate, length),
        "automation": automation,
        "alternatives": [],
    }


def _variation(a: Track, c: Track) -> np.random.Generator:
    """Different for every pair of songs, the same each time for one pair."""
    text = f"{a.bpm}{a.key}{a.scale}{c.bpm}{c.key}{c.scale}{a.rms_db.sum():.1f}{c.rms_db.sum():.1f}"
    return np.random.default_rng(zlib.crc32(text.encode()))


def _vary(rng: np.random.Generator, setting):
    if isinstance(setting, list):
        return setting[int(rng.integers(len(setting)))]
    return float(rng.uniform(*setting))


def _pan_sides(rng: np.random.Generator, count: int, depth: float) -> list[float]:
    """Places from -depth to depth: the center first, then mostly, not always,
    changing sides, starting on either."""
    side, out = (1 if rng.random() < 0.5 else -1), [0.0]
    while len(out) < count:
        out.append(round(float(side * depth * rng.uniform(0.45, 1.0)), 2))
        if rng.random() < PAN_SWAP_CHANCE:
            side = -side
    return out


def _pan_path(rng: np.random.Generator, beat: float, seconds: float, depth: float) -> list[list[float]]:
    """A wandering way between the sides that turns on beats: [seconds, side]."""
    times = [0.0]
    while times[-1] < seconds:
        times.append(round(times[-1] + beat * _vary(rng, PAN_STEP_BEATS), 3))
    return [list(p) for p in zip(times, _pan_sides(rng, len(times), depth))]


def _pad_plan(a: Track, c: Track) -> dict | None:
    """A ends on a pad: let it ring, stretched if it is short, while C comes in
    slowly; if C starts on a pad too, the two pads are blended."""
    pad_a = pad_at_end(a)
    if pad_a is None:
        return None
    pad_c = pad_at_start(c)
    strategy = Strategy.PAD_BLEND if pad_c else Strategy.PAD_HOLD
    rng = _variation(a, c)
    limit = _vary(rng, PAD_OVERLAP_SEC if pad_c else PAD_MIN_OVERLAP_SEC)
    if pad_c:
        limit = min(limit, pad_c[1] - pad_c[0])
    if not keys_compatible(camelot(a.key, a.scale), camelot(c.key, c.scale)):
        limit = min(limit, _vary(rng, PAD_CLASH_OVERLAP_SEC))

    pad_end = min(pad_a[1], float(a.times[-1])) - PAD_END_MARGIN_SEC
    have = pad_end - pad_a[0]
    length = min(limit, have * PAD_MAX_STRETCH)
    source = min(have, length)
    a_in = pad_end - source
    c_in = max(0.0, pad_c[0] if pad_c else _content_bounds(c)[0])
    if c_in + length > c.times[-1]:
        return None

    kf = lambda t, ad, cd: _keyframe(t, ad, cd, a_in, c_in, 1.0)
    # A carries on at full level first, C has the last part for itself.
    bands = {
        "low": _two_fades(kf, (length * 0.35, length * 0.75), (length * 0.35, length * 0.75), length),
        "mid": _two_fades(kf, (length * 0.25, length), (0, length * 0.8), length),
        "high": _two_fades(kf, (length * 0.15, length * 0.9), (0, length * 0.7), length),
    }
    hold = {"kind": "pad", "from_sec": round(a_in + PAD_LEAD_SEC, 3), "to_sec": round(pad_end, 3),
            "duration_sec": round(length - PAD_LEAD_SEC, 3)}
    none = {"source": "none", "strength": 0.0}
    return _hold_plan(strategy, a, c, a_in, c_in, 1.0, False, length,
                      int(round(length * a.bpm / 60)), {"hold": hold}, bands, none, none)


def _beats_start(c: Track, c_in: float) -> float:
    """Where C's drums begin, at or after c_in; its end if they do not."""
    for t in np.arange(c_in, c.times[-1] - 2, 0.5):
        if drumminess(c, t, t + 2) > SOFT_DRUMS:
            return float(t)
    return float(c.times[-1])


def _beats_late(c: Track, c_in: float) -> bool:
    return _beats_start(c, c_in) - c_in > MAX_LATE_BEATS * 60 / c.bpm


def _groove_plan(a: Track, c: Track, attack_a: dict, attack_c: dict, hold_beats: int) -> dict | None:
    """The beats fit: after A's groove ends only its kick (or bassline) is kept
    going as a loop, C comes in above it, and then C's low end takes over."""
    ga, gc = find_groove(a, True, attack_a), find_groove(c, False, attack_c)
    if ga is None or gc is None or ga.kind is None or gc.kind is None:
        return None
    rate, matched = tempo_rate(ga.bpm, gc.bpm, MAX_TRANSITION_SPEEDUP)
    if not matched or abs(rate - ga.bpm / gc.bpm) > 1e-9:
        return None
    loop_beats = KICK_LOOP_BEATS if ga.kind == "kick" else BASS_LOOP_BEATS
    if ga.beats < max(loop_beats, HOLD_LEAD_BEATS) + 1:
        return None

    beat = ga.period
    beats = HOLD_LEAD_BEATS + hold_beats
    length = beats * beat
    hold_at = ga.at(ga.beats - 1)
    a_in = hold_at - HOLD_LEAD_BEATS * beat
    if a_in < a.times[0] + CONTEXT_SEC:
        return None

    # C's groove has to be running by the time its low end comes in.
    c_start = _content_bounds(c)[0]
    first = int(np.ceil((max(c_start, 0.0) - c.hop - gc.start) / gc.period))
    swap_beat = beats - BEATS_PER_BAR
    k = max(first, -swap_beat)
    if k + swap_beat < 0:
        return None
    c_in = gc.at(k)
    while c_in < 0:
        k += 1
        c_in = gc.at(k)
    if k + swap_beat + SWAP_GROOVE_BEATS > gc.beats + GROOVE_TRUST_BEATS or _beats_late(c, c_in):
        return None
    c_out = c_in + length * rate
    if c_out > c.times[-1] or c_out > c.duration - C_END_MARGIN_SEC:
        return None

    kf = lambda t, ad, cd: _keyframe(t, ad, cd, a_in, c_in, rate)
    swap, ramp = swap_beat * beat, beat / 8
    lead = HOLD_LEAD_BEATS * beat
    bands = {
        "low": [kf(0, 0, MUTE_DB), kf(swap - ramp, 0, MUTE_DB), kf(swap + ramp, MUTE_DB, 0), kf(length, MUTE_DB, 0)],
        "mid": _two_fades(kf, (0, lead), (lead * 0.25, lead * 1.5), length),
        "high": _two_fades(kf, (0, lead), (0, lead * 1.25), length),
    }
    hold = {
        "kind": ga.kind,
        "from_sec": round(hold_at - HOLD_PRE_SEC, 4),
        "to_sec": round(hold_at - HOLD_PRE_SEC, 4),
        "loop_start_sec": round(hold_at - loop_beats * beat - HOLD_PRE_SEC, 4),
        "loop_beats": loop_beats,
        "beat_sec": round(beat, 6),
        "duration_sec": round(length - lead + HOLD_PRE_SEC, 4),
    }
    strategy = Strategy.KICK_HOLD if ga.kind == "kick" else Strategy.BASS_HOLD
    info = lambda g: {"source": "groove", "residual_ms": round(g.residual * 1000, 1)}
    return _hold_plan(strategy, a, c, a_in, c_in, rate, matched, length, beats, {"hold": hold}, bands,
                      info(ga), info(gc))


def _snare_plan(a: Track, c: Track, attack_a: dict, attack_c: dict, hold_beats: int) -> dict | None:
    """Both songs have a clear snare: A thins out to its snare alone, which carries
    on as a loop while C, snare on snare, takes over from below."""
    ga, gc = find_snare(a, True, attack_a), find_snare(c, False, attack_c)
    if ga is None or gc is None:
        return None
    rate, matched = tempo_rate(ga.bpm, gc.bpm, MAX_TRANSITION_SPEEDUP)
    if not matched or abs(rate - ga.bpm / gc.bpm) > 1e-9:
        return None
    beat = ga.period
    last = (ga.beats - 1) // 2 * 2
    hold_at = ga.at(last)
    a_in = hold_at - HOLD_LEAD_BEATS * beat
    if a_in < a.times[0] + CONTEXT_SEC:
        return None

    beats = HOLD_LEAD_BEATS + hold_beats
    length, lead = beats * beat, HOLD_LEAD_BEATS * beat
    k = 2 * int(np.ceil((_content_bounds(c)[0] - c.hop - gc.start) / gc.period / 2))
    k = max(k, 2 * int(np.ceil(-gc.start / gc.period / 2)), -HOLD_LEAD_BEATS)
    if k + HOLD_LEAD_BEATS + SWAP_GROOVE_BEATS > gc.beats + GROOVE_TRUST_BEATS:
        return None
    c_in = gc.at(k)
    c_out = c_in + length * rate
    if c_in < 0 or _beats_late(c, c_in) or c_out > c.times[-1] or c_out > c.duration - C_END_MARGIN_SEC:
        return None

    kf = lambda t, ad, cd: _keyframe(t, ad, cd, a_in, c_in, rate)
    ramp = beat / 8
    bands = {
        "low": [kf(0, 0, MUTE_DB), kf(lead - ramp, 0, MUTE_DB), kf(lead + ramp, MUTE_DB, 0), kf(length, MUTE_DB, 0)],
        "mid": _two_fades(kf, (length * 0.999, length), (lead * 0.25, lead * 1.25), length),
        "high": _two_fades(kf, (length * 0.999, length), (lead * 0.25, lead * 1.25), length),
    }
    hold = {
        "kind": "snare",
        "lead_sec": round(lead, 4),
        "from_sec": round(hold_at - HOLD_PRE_SEC, 4),
        "to_sec": round(hold_at - HOLD_PRE_SEC, 4),
        "loop_start_sec": round(hold_at - SNARE_LOOP_BEATS * beat - HOLD_PRE_SEC, 4),
        "loop_beats": SNARE_LOOP_BEATS,
        "beat_sec": round(beat, 6),
        "duration_sec": round(length - lead + HOLD_PRE_SEC, 4),
        "fade_sec": round((hold_beats / 2) * beat, 4),
    }
    info = lambda g: {"source": "snare", "residual_ms": round(g.residual * 1000, 1)}
    return _hold_plan(Strategy.SNARE_HOLD, a, c, a_in, c_in, rate, matched, length, beats, {"hold": hold}, bands,
                      info(ga), info(gc))


def _effect_beat(bpm: float) -> float:
    low, high = EFFECT_BPM_RANGE
    while bpm < low:
        bpm *= 2
    while bpm > high:
        bpm /= 2
    return 60 / bpm


def _effect_plan(a: Track, c: Track) -> dict | None:
    """The songs do not blend: A ends in an effect and C starts as it begins by
    itself, on A's beat. Soft endings ring out in a reverb, rhythmic ones echo,
    the rest is swept away by a filter. With room in C, or now and then, the
    effect is a drastic one."""
    if a.bpm <= 0 or not len(a.beats):
        return None
    beat = _effect_beat(a.bpm)
    limit = min(fade_start(a), float(a.times[-1]))
    before = a.beats[a.beats <= limit]
    if not len(before):
        return None
    cut = float(before[-1])
    c_in = max(0.0, _content_bounds(c)[0] - HOLD_PRE_SEC)
    intro_end = _beats_start(c, c_in)
    rng = _variation(a, c)
    drastic = bool(intro_end - c_in >= BIG_ROOM_SEC or rng.integers(BIG_ONE_IN) == 0)

    soft = drumminess(a, max(a.times[0], cut - 8), cut) < SOFT_DRUMS
    steady = float(np.std(np.diff(a.beats[-16:]))) < 0.03 * 60 / a.bpm if len(a.beats) >= 8 else False
    if not soft and not steady:
        return _filter_plan(a, c, cut, c_in, beat, rng)

    # C's first beat falls on A's beat.
    first = float(c.beats[0]) if len(c.beats) else c_in
    lead = EFFECT_LEAD_BEATS * beat
    a_in = cut - lead
    if a_in < a.times[0] + CONTEXT_SEC:
        return None
    if soft:
        size = {k: _vary(rng, v) for k, v in (BIG_REVERB if drastic else REVERB).items()}
        strategy = Strategy.BIG_REVERB_OUT if drastic else Strategy.REVERB_OUT
        effect = {"kind": "reverb", "decay_sec": round(size["decay_sec"], 2), "level": round(size["level"], 3),
                  "pan_path": _pan_path(rng, beat, size["tail_sec"], size["pan_depth"])}
        enter, tail = size["enter_sec"], size["tail_sec"]
    else:
        size = {k: _vary(rng, v) for k, v in (BIG_ECHO if drastic else ECHO).items()}
        strategy = Strategy.BIG_ECHO_OUT if drastic else Strategy.ECHO_OUT
        repeats = int(np.ceil(size["tail_beats"] / size["delay_beats"]))
        effect = {"kind": "echo", "repeats": repeats, "pans": _pan_sides(rng, repeats, size["pan_depth"]),
                  "feedback": round(size["feedback"], 3), "level": round(size["level"], 3),
                  "delay_sec": round(size["delay_beats"] * beat, 4), "source_sec": round(beat, 4)}
        enter, tail = size["enter_beats"] * beat, size["tail_beats"] * beat
    effect |= {"cut_sec": round(cut, 4), "drastic": drastic,
               "width": round(_vary(rng, BIG_WIDTH if drastic else WIDTH), 3)}
    enter -= (first - c_in + enter) % beat if first - c_in < 8 else 0.0
    delay = lead + max(enter, 0.0)
    length = lead + tail
    if c_in + length - delay + C_END_MARGIN_SEC > c.duration:
        return None

    kf = lambda t, ad, cd: _keyframe(t, ad, cd, a_in, c_in, 1.0)
    flat = [kf(0, 0, 0), kf(length, 0, 0)]
    none = {"source": "none", "strength": 0.0}
    return _hold_plan(strategy, a, c, a_in, c_in, 1.0, False, length, int(round(length / beat)),
                      {"effect": effect}, {band: list(flat) for band in BAND_GROUPS}, none, none, delay)


def _filter_plan(a: Track, c: Track, cut: float, c_in: float, beat: float,
                 rng: np.random.Generator) -> dict | None:
    beats = _vary(rng, FILTER_BEATS)
    length = beats * beat
    a_in = cut - length
    if a_in < a.times[0] + CONTEXT_SEC or c_in + length + C_END_MARGIN_SEC > c.duration:
        return None
    kf = lambda t, ad, cd: _keyframe(t, ad, cd, a_in, c_in, 1.0)
    swap = length * _vary(rng, FILTER_BASS_SWAP)
    bands = {
        "low": [kf(0, 0, MUTE_DB), kf(swap - beat / 2, 0, MUTE_DB), kf(swap + beat / 2, MUTE_DB, 0),
                kf(length, MUTE_DB, 0)],
        "mid": _two_fades(kf, (length * 0.5, length), (0, beat * 2), length),
        "high": _two_fades(kf, (length * 0.6, length), (0, beat * 2), length),
    }
    none = {"source": "none", "strength": 0.0}
    effect = {"kind": "filter", "cut_sec": round(cut, 4), "open_sec": round(length * 0.7, 3), "drastic": False,
              "width": round(_vary(rng, WIDTH), 3)}
    return _hold_plan(Strategy.FILTER_SWEEP, a, c, a_in, c_in, 1.0, False, length, beats,
                      {"effect": effect}, bands, none, none)


def plan_transition(map_a: dict, map_c: dict, attack_a: dict, attack_c: dict, grid: str = "beats") -> dict:
    """The plan for a transition clip: a special strategy where the songs allow
    one, else plan_mix. A held A plays past its own audio (see a.hold)."""
    a, c = Track(map_a), Track(map_c)
    hold_beats = _vary(_variation(a, c), list(HOLD_BEATS_CHOICES))
    plan = (_pad_plan(a, c) or _groove_plan(a, c, attack_a, attack_c, hold_beats)
            or _groove_plan(a, c, attack_a, attack_c, HOLD_BEATS)
            or _snare_plan(a, c, attack_a, attack_c, hold_beats)
            or _snare_plan(a, c, attack_a, attack_c, HOLD_BEATS))
    if plan:
        return plan
    try:
        plan = plan_mix(map_a, map_c, grid, MAX_TRANSITION_SPEEDUP)
    except ValueError:
        plan = None
    if (plan and plan["tempo_matched"] and plan["score"]["total"] < BAD_SCORE
            and not _beats_late(c, plan["c"]["start_from_sec"])):
        return plan
    special = _effect_plan(a, c)
    if special or plan:
        return special or plan
    raise ValueError("segments too short for any beat-aligned overlap")


def plan_mix(map_a: dict, map_c: dict, grid: str = "beats", max_speedup: float = MAX_TEMPO_SHIFT) -> dict:
    if grid not in GRID_SOURCES:
        raise ValueError(f"grid must be one of {GRID_SOURCES}, got {grid!r}")
    a, c = Track(map_a), Track(map_c)
    rate, tempo_matched = tempo_rate(a.bpm, c.bpm, max_speedup)
    beat = 60 / a.bpm
    _, a_end = _content_bounds(a)
    c_start, _ = _content_bounds(c)

    (a_grid, a_grid_info), (c_grid, c_grid_info) = _beat_grid(a, grid), _beat_grid(c, grid)
    a_beats = a_grid[a_grid <= a_end]
    c_entries = c_grid[c_grid >= c_start - c.hop][:C_ENTRY_BEATS]
    if not len(c_entries):
        c_entries = np.array([c_start])

    candidates = []
    for n_beats in OVERLAP_BEATS:
        length = n_beats * beat
        for c_in in c_entries:
            c_out = c_in + length * rate
            if c_out > c.times[-1] or (rate != 1.0 and c_out > c.duration - C_END_MARGIN_SEC):
                continue
            for a_in in a_beats:
                if a_in + length > a_end + a.hop:
                    continue
                score = _score(a, c, float(a_in), float(c_in), length, rate, a_end)
                candidates.append((score, float(a_in), float(c_in), n_beats))
    if not candidates:
        raise ValueError("segments too short for any beat-aligned overlap")

    candidates.sort(key=lambda x: x[0]["total"])
    score, a_in, c_in, n_beats = candidates[0]
    length = n_beats * beat
    cam_a, cam_c = camelot(a.key, a.scale), camelot(c.key, c.scale)

    strategy = Strategy.BEAT_MATCH if tempo_matched else Strategy.CROSSFADE
    return {
        "strategy": strategy.value,
        "strategy_name": strategy.label,
        "a": {
            "mix_start_sec": round(a_in, 3),
            "stop_sec": round(a_in + length, 3),
            "bpm": a.bpm,
            "key": f"{a.key} {a.scale}",
            "camelot": cam_a,
            "grid": a_grid_info,
        },
        "c": {
            "start_from_sec": round(c_in, 3),
            "playback_rate": round(rate, 4),
            "gain_db": round(score["c_gain_db"], 1) + 0.0,
            "bpm": c.bpm,
            "key": f"{c.key} {c.scale}",
            "camelot": cam_c,
            "grid": c_grid_info,
        },
        "overlap_beats": n_beats,
        "overlap_sec": round(length, 3),
        "tempo_matched": tempo_matched,
        "key_compatible": keys_compatible(cam_a, cam_c),
        "score": {k: round(v, 4) for k, v in score.items() if k != "c_gain_db"},
        "tempo": _tempo(c, c_in, rate, length),
        "automation": _automation(a, c, a_in, c_in, rate, beat, n_beats),
        "alternatives": [
            {
                "a_mix_start_sec": round(ai, 3),
                "c_start_from_sec": round(ci, 3),
                "overlap_beats": nb,
                "score": round(s["total"], 4),
            }
            for s, ai, ci, nb in candidates[1:1 + ALTERNATIVES]
        ],
    }
