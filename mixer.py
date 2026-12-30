"""Mix plans for A (outgoing, tail map) -> C (incoming, head map) from spectral
maps. Track reads a map (and the vocal segments of its edge, if known); plan_mix
makes the classic beat-aligned crossfade, on bar lines where the bars are known,
with per-band automation placed where the two maps clash least and the voices of
the two songs do not meet; build_plan and the helpers around it make the plan
dict that render.py plays, for plan_mix and for the special strategies in
strategies.py."""

from enum import StrEnum
from functools import cached_property

import numpy as np

SCORE_BANDS = ("sub", "bass")
BAND_GROUPS = {"low": ("sub", "bass"), "mid": ("low_mid", "mid"), "high": ("high_mid", "presence", "air")}
OVERLAP_BEATS = (8, 16, 32, 64)
C_ENTRY_BEATS = 8
BEATS_PER_BAR = 4
MAX_TEMPO_SHIFT = 0.08
RATE_RETURN_BEATS = 32
# Audio of C left after its tempo curve: a transition clip ends on C's own samples.
C_END_MARGIN_SEC = 0.5
MIN_GRID_STRENGTH = 0.3
GRID_SOURCES = ("beats", "kicks")
SILENCE_DB = 30.0
CONTEXT_SEC = 2.0
# C's gain matches how loud the songs sound (K-weighted, gated like BS.1770)
# over this long a stretch before A's mix start and after C's mix end.
LOUDNESS_SEC = 6.0
LOUDNESS_BLOCK_SEC = 0.4
LOUDNESS_GATE_DB = 10.0
K_WEIGHT_DB = {"sub": -4.0, "bass": -0.5, "low_mid": 0.0, "mid": 0.0, "high_mid": 3.0, "presence": 4.0, "air": 4.0}
# Bars: a map's downbeat is trusted from this sureness on (see analysis._downbeat).
BAR_MIN_CONFIDENCE = 0.15
BAR_PENALTY = 0.15
# Vocals: sampled this finely; a swap where both songs sing costs this much.
VOCAL_STEP_SEC = 0.25
VOCAL_WEIGHT = 0.2
VOCAL_CENTER_WEIGHT = 3.0
VOCAL_CLASH_SHARE = 0.25
# Half the length of a mid/high swap: a bar, or a beat where keys or voices clash.
SWAP_HALF_BEATS = 4
QUICK_SWAP_HALF_BEATS = 1
MAX_GAIN_DB = 6.0
MUTE_DB = -60.0
# Songs are mixed to the beat only where their hits come within this of each
# other; a shift that matches them hardly better than none does not count.
MAX_BEAT_LAG_SEC = 0.025
LAG_AS_GOOD = 0.95
CUT_WEIGHT = 0.3
ALTERNATIVES = 3
FLUX_LAG_FRAMES = 2
FLUX_FLOOR_DB = 75.0  # deep, so drums that fade out still count as drums


def beat_lag(a: "Track", c: "Track") -> float:
    """Seconds by which C's hits would come after A's with their grids on top of
    each other: the shift of C's beat profile that matches A's best. 0 where the
    profiles are not known."""
    if a.profile is None or c.profile is None or a.bpm <= 0:
        return 0.0
    x, y = a.profile - a.profile.mean(), c.profile - c.profile.mean()
    n = len(x)
    match = [float(x @ np.roll(y, -k)) for k in range(n)]
    k = int(np.argmax(match))
    # No better than not shifting at all, to speak of: not shifted.
    if match[0] >= LAG_AS_GOOD * match[k]:
        return 0.0
    return ((k + n // 2) % n - n // 2) / n * 60 / a.bpm


class Strategy(StrEnum):
    """How a transition is mixed. The values are part of the API."""
    CROSSFADE = "crossfade"
    DJ_BLEND = "dj_blend"
    BEAT_MATCH = "beat_match"
    KICK_HOLD = "kick_hold"
    BASS_HOLD = "bass_hold"
    SNARE_HOLD = "snare_hold"
    PAD_HOLD = "pad_hold"
    PAD_BLEND = "pad_blend"
    ECHO_OUT = "echo_out"
    BIG_ECHO_OUT = "big_echo_out"
    REVERB_OUT = "reverb_out"
    BIG_REVERB_OUT = "big_reverb_out"
    FILTER_SWEEP = "filter_sweep"
    TAPE_STOP = "tape_stop"
    BEAT_ROLL = "beat_roll"
    NOISE_RISER = "noise_riser"
    STEM_BLEND = "stem_blend"
    EXTENDED_STEM_BLEND = "extended_stem_blend"
    TEMPO_RAMP = "tempo_ramp"
    MASHUP = "mashup"  # A's voice alone over C's beat, then C drops in whole
    CHOP_DROP = "chop_drop"  # A chopped ever faster and higher, then C
    KICK_SWAP = "kick_swap"  # A's kick stays under C, then C's takes over (swap.py)
    BASS_SWAP = "bass_swap"  # the same with a simple bassline
    CUT = "cut"  # A stops on the bar line and C is there
    BACKSPIN = "backspin"  # A is spun back like a record, then C
    # The same mixes with one more, more radical layer (plus.py).
    BEAT_MATCH_PLUS = "beat_match_plus"
    STEM_BLEND_PLUS = "stem_blend_plus"
    EXTENDED_STEM_BLEND_PLUS = "extended_stem_blend_plus"
    TEMPO_RAMP_PLUS = "tempo_ramp_plus"
    KICK_HOLD_PLUS = "kick_hold_plus"
    BASS_HOLD_PLUS = "bass_hold_plus"
    SNARE_HOLD_PLUS = "snare_hold_plus"
    PAD_HOLD_PLUS = "pad_hold_plus"
    PAD_BLEND_PLUS = "pad_blend_plus"
    ECHO_OUT_PLUS = "echo_out_plus"
    BIG_ECHO_OUT_PLUS = "big_echo_out_plus"
    REVERB_OUT_PLUS = "reverb_out_plus"
    BIG_REVERB_OUT_PLUS = "big_reverb_out_plus"
    FILTER_SWEEP_PLUS = "filter_sweep_plus"
    TAPE_STOP_PLUS = "tape_stop_plus"
    BEAT_ROLL_PLUS = "beat_roll_plus"
    NOISE_RISER_PLUS = "noise_riser_plus"
    MASHUP_PLUS = "mashup_plus"
    CHOP_DROP_PLUS = "chop_drop_plus"
    KICK_SWAP_PLUS = "kick_swap_plus"
    BASS_SWAP_PLUS = "bass_swap_plus"

    @property
    def label(self) -> str:
        return self.value.replace("_", " ").title()


# Live shows may be limited to a list of mix types: the strategies, and the two
# ways the DJ's speech is mixed that are not one.
DJ_BRIDGE = "dj_bridge"  # the voice alone between the songs
DJ_OVER_MUSIC = "dj_over_music"  # the music stays clearly audible under the voice; only used when listed
MIX_TYPES = (*(s.value for s in Strategy), DJ_BRIDGE, DJ_OVER_MUSIC)

# The mixes that do not need the two songs' beats to be known for sure.
OFF_BEAT = (Strategy.CROSSFADE, Strategy.DJ_BLEND, Strategy.PAD_HOLD, Strategy.PAD_BLEND, Strategy.REVERB_OUT,
            Strategy.BIG_REVERB_OUT, Strategy.FILTER_SWEEP, Strategy.TAPE_STOP, Strategy.NOISE_RISER,
            Strategy.BACKSPIN)
OFF_BEAT_TYPES = frozenset((*OFF_BEAT, *(f"{s}_plus" for s in OFF_BEAT), DJ_BRIDGE, DJ_OVER_MUSIC))


class NoFit(ValueError):
    """This kind of mix cannot be made of these songs."""


def allows(allowed: frozenset[str] | None, name: str) -> bool:
    """Whether a list of mix types (None: no list) lets `name` be used."""
    return allowed is None or name in allowed


def plus_name(name: str) -> str:
    return f"{name}_plus"


def allows_either(allowed: frozenset[str] | None, name: str) -> bool:
    """Whether the list lets mix `name` or its plus version be planned."""
    return allows(allowed, name) or allows(allowed, plus_name(name))


def mix_list(names: list[str] | None) -> frozenset[str] | None:
    """A list of allowed mix types, None where it is empty. It must hold a music
    mix and a DJ mix that can be made of any two songs."""
    if not names:
        return None
    unknown = sorted(set(names) - set(MIX_TYPES))
    if unknown:
        raise ValueError(f"unknown mix types: {', '.join(unknown)}")
    if Strategy.CROSSFADE not in names:
        raise ValueError("allowed_mixes must include crossfade")
    if DJ_OVER_MUSIC not in names and DJ_BRIDGE not in names:
        raise ValueError(f"allowed_mixes must include {DJ_OVER_MUSIC} or {DJ_BRIDGE}")
    return frozenset(names)


class Track:
    """One edge of a song (analysis.spectral_map): band levels, loudness, beats."""

    def __init__(self, m: dict, vocals: list[dict] | None = None):
        self.times = np.asarray(m["times"], dtype=float)
        self.hop = float(m["hop_sec"])
        self.bands = [b["name"] for b in m["bands"]]
        self.power = 10 ** (np.array([m["levels_db"][n] for n in self.bands], dtype=float) / 10)
        self.rms_db = np.asarray(m["rms_db"], dtype=float)
        self.beats = np.asarray(m["beats"], dtype=float)
        self.low_onsets = np.asarray(m.get("low_onsets", []), dtype=float)
        self.bpm = float(m["bpm"])
        # Whether the beats sit on the song's hits (analysis.fit_grid). Without
        # that, nothing is mixed to the beat.
        self.trusted = bool(m.get("grid_trusted", True))
        # The same, kept where the pair's beats are later not mixed on each other.
        self.own_beat = self.trusted
        profile = m.get("beat_profile")
        self.profile = None if profile is None else np.asarray(profile, dtype=float)
        self.duration = float(m.get("file_duration_sec", self.times[-1]))
        self.key = m["key"]
        self.scale = m["scale"]
        self.k_weight = 10 ** (np.array([K_WEIGHT_DB.get(n, 0.0) for n in self.bands]) / 10)
        downbeat = m.get("downbeat_sec")
        sure = m.get("downbeat_confidence") or 0.0
        self.downbeat = float(downbeat) if downbeat is not None and sure >= BAR_MIN_CONFIDENCE else None
        # None: not known; []: known to have no vocals.
        self.vocals = None if vocals is None else [(float(v["start"]), float(v["end"])) for v in vocals]

    def index(self, t):
        i = np.round((np.asarray(t, dtype=float) - self.times[0]) / self.hop).astype(int)
        return np.clip(i, 0, len(self.times) - 1)

    def mean_rms_db(self, t0: float, t1: float) -> float:
        i0, i1 = self.index(t0), self.index(t1)
        p = 10 ** (self.rms_db[i0:max(i1, i0 + 1)] / 10)
        return float(10 * np.log10(p.mean() + 1e-12))

    def loudness_db(self, t0: float, t1: float) -> float:
        """How loud the stretch sounds: K-weighted band power, without the blocks
        more than LOUDNESS_GATE_DB below its mean (pauses, breaks)."""
        i0, i1 = int(self.index(t0)), int(self.index(t1))
        p = (self.power[:, i0:max(i1, i0 + 1)] * self.k_weight[:, None]).sum(axis=0)
        block = max(1, int(round(LOUDNESS_BLOCK_SEC / self.hop)))
        blocks = p[:len(p) // block * block].reshape(-1, block).mean(axis=1) if len(p) >= block else p[None].mean(1)
        kept = blocks[blocks >= blocks.mean() * 10 ** (-LOUDNESS_GATE_DB / 10)]
        return float(10 * np.log10(kept.mean() + 1e-12))

    def bar_beat(self, t: float) -> int | None:
        """Which beat of its bar (0 = the downbeat) is at t, None if bars are not known."""
        if self.downbeat is None or self.bpm <= 0:
            return None
        return int(round((t - self.downbeat) * self.bpm / 60)) % BEATS_PER_BAR

    def voiced(self, t) -> np.ndarray:
        """Whether there is a voice at each of the times (False where not known)."""
        t = np.asarray(t, dtype=float)
        out = np.zeros(t.shape, dtype=bool)
        for start, end in self.vocals or []:
            out |= (t >= start) & (t < end)
        return out

    def group_power(self, group: str, t) -> np.ndarray:
        rows = [self.bands.index(n) for n in BAND_GROUPS[group]]
        return self.power[rows][:, self.index(t)].sum(axis=0)

    @cached_property
    def flux(self) -> np.ndarray:
        """Per frame, how fast the bands rise (dB over two frames, mean of bands):
        high on drum hits, near zero on pads, regardless of loudness."""
        level = 10 * np.log10(self.power + 1e-12)
        level = np.maximum(level, level.max() - FLUX_FLOOR_DB)
        rise = np.zeros_like(level)
        rise[:, FLUX_LAG_FRAMES:] = np.maximum(0, level[:, FLUX_LAG_FRAMES:] - level[:, :-FLUX_LAG_FRAMES])
        return rise.mean(axis=0)


def tempo_rate(bpm_a: float, bpm_c: float, max_speedup: float = MAX_TEMPO_SHIFT) -> tuple[float, bool]:
    """(rate, matched): the playback rate of C that matches A's tempo (allowing
    half and double time), or 1.0 when that would change C too much."""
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


def gain_db(a: Track, c: Track, a_in: float, c_out: float) -> float:
    """C's gain so that it sounds as loud after the overlap as A before it."""
    diff = a.loudness_db(a_in - LOUDNESS_SEC, a_in) - c.loudness_db(c_out, c_out + LOUDNESS_SEC)
    return float(np.clip(diff, -MAX_GAIN_DB, MAX_GAIN_DB))


def keys_clash(a: Track, c: Track) -> bool:
    return not keys_compatible(camelot(a.key, a.scale), camelot(c.key, c.scale))


def vocal_share(a: Track, c: Track, a_from: float, c_from: float, rate: float, t0: float, t1: float) -> float:
    """Share of [t0, t1) of a mix (A from a_from, C from c_from at rate) in which
    both songs sing; 0 where the vocals of either are not known."""
    if not a.vocals or not c.vocals or t1 <= t0:
        return 0.0
    t = np.arange(t0, t1, VOCAL_STEP_SEC)
    return float((a.voiced(a_from + t) & c.voiced(c_from + t * rate)).mean())


def off_bar(track: Track, t: float) -> bool:
    """t is known not to be on a downbeat."""
    return track.bar_beat(t) not in (None, 0)


def keyframer(a_in: float, c_in: float, rate: float):
    """kf(t, a_db, c_db): an automation point t seconds into the overlap."""
    def kf(t: float, a_db: float, c_db: float) -> dict:
        return {
            "t": round(float(t), 3),
            "a_time": round(a_in + t, 3),
            "c_time": round(c_in + t * rate, 3),
            "a_db": round(float(max(a_db, MUTE_DB)), 1),
            "c_db": round(float(max(c_db, MUTE_DB)), 1),
        }
    return kf


def swap_points(at: float, ramp: float, incoming_db: float = MUTE_DB):
    """Time, outgoing dB and incoming dB for a bass or drum handoff."""
    # Interpolating directly from 0 to -60 dB mutes both kicks at the handoff.
    # Cross in amplitude so coherent bass doesn't peak at the midpoint either.
    initial = 0 if incoming_db <= MUTE_DB else 10 ** (incoming_db / 20)
    for f in np.linspace(0, 1, 17):
        incoming = initial + (1 - initial) * f
        yield at + (2 * f - 1) * ramp, 20 * np.log10(max(1 - f, 1e-6)), 20 * np.log10(max(incoming, 1e-6))


def bass_swap(kf, at: float, ramp: float, length: float) -> list[dict]:
    """A's band at full level until `at`, then C's, switched over 2 * ramp."""
    swap = [kf(*point) for point in swap_points(at, ramp)]
    return [kf(0, 0, MUTE_DB), *swap, kf(length, MUTE_DB, 0)]


def _fade_frames(start: float, end: float, length: float, side: str) -> list[tuple[float, float]]:
    """(t, dB) of one side's equal-power fade between start and end."""
    curve = np.cos if side == "a" else np.sin
    frames = [(start + (end - start) * f, 20 * np.log10(max(curve(f * np.pi / 2), 1e-6)))
              for f in np.linspace(0, 1, 9)]
    frames = [(0.0, frames[0][1])] + frames + [(length, frames[-1][1])]
    return [p for i, p in enumerate(frames) if i == 0 or p[0] > frames[i - 1][0] + 1e-6]


def two_fades(kf, a_fade: tuple[float, float], c_fade: tuple[float, float], length: float) -> list[dict]:
    """A band where A fades out over a_fade (start, end) and C in over c_fade."""
    a_pts, c_pts = _fade_frames(*a_fade, length, "a"), _fade_frames(*c_fade, length, "c")
    times = sorted({round(t, 4) for t, _ in a_pts + c_pts})
    a_db = np.interp(times, *zip(*a_pts))
    c_db = np.interp(times, *zip(*c_pts))
    return [kf(t, ad, cd) for t, ad, cd in zip(times, a_db, c_db)]


def tempo_curve(c: Track, c_in: float, rate: float, length: float) -> list[dict]:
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


def build_plan(strategy: Strategy, a: Track, c: Track, a_in: float, c_in: float, rate: float, length: float,
               beats: int, automation: dict, *, matched: bool, gain: float, grid_a: dict, grid_c: dict,
               a_extra: dict | None = None, delay: float | None = None, score: dict | None = None,
               alternatives: list | None = None) -> dict:
    """The plan render.py plays. A plays from a_in for `length` seconds (a_extra
    may hold or end it, see holds.py and effects.py); C starts at c_in of its own
    file, `delay` seconds after A's mix start, at `rate`."""
    cam_a, cam_c = camelot(a.key, a.scale), camelot(c.key, c.scale)
    c_part = {"start_from_sec": round(c_in, 3)}
    if delay is not None:
        c_part["delay_sec"] = round(delay, 3)
    c_part |= {
        "playback_rate": round(rate, 4),
        "gain_db": round(gain, 1) + 0.0,
        "bpm": c.bpm,
        "key": f"{c.key} {c.scale}",
        "camelot": cam_c,
        "grid": grid_c,
    }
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
            **(a_extra or {}),
        },
        "c": c_part,
        "overlap_beats": beats,
        "overlap_sec": round(length, 3),
        "tempo_matched": matched,
        "key_compatible": keys_compatible(cam_a, cam_c),
        "on_bars": {"a": _bar_info(a, a_in), "c": _bar_info(c, c_in)},
        "vocals_known": a.vocals is not None and c.vocals is not None,
        "score": score,
        "tempo": tempo_curve(c, c_in, rate, length),
        "automation": automation,
        "alternatives": alternatives or [],
    }


def _bar_info(track: Track, t: float) -> bool | None:
    """Whether a side starts on a downbeat; None where its bars are not known."""
    beat = track.bar_beat(t)
    return None if beat is None else beat == 0


def _swap_clash(a: Track, c: Track, a_in: float, c_in: float, rate: float, center: float, half: float) -> float:
    return vocal_share(a, c, a_in, c_in, rate, max(0.0, center - half), center + half)


def _vocal_clash(a: Track, c: Track, a_in: float, c_in: float, rate: float, length: float) -> float:
    """Share of singing together in the cleanest two bars around a bar line of
    the overlap, where the mids and highs could be swapped."""
    if not a.vocals or not c.vocals:
        return 0.0
    t = np.arange(0.0, length, VOCAL_STEP_SEC)
    both = a.voiced(a_in + t) & c.voiced(c_in + t * rate)
    if not both.any():
        return 0.0
    bar = BEATS_PER_BAR * 60 / a.bpm
    centers = np.arange(bar, length - 1e-6, bar) if length > bar else [length / 2]
    shares = []
    for m in centers:
        half = min(bar, m, length - m)
        inside = (t >= m - half) & (t < m + half)
        shares.append(float(both[inside].mean()) if inside.any() else 0.0)
    return min(shares)


def _score(a: Track, c: Track, a_in: float, c_in: float, length: float, rate: float, a_end: float) -> dict:
    k = np.arange(int(length / a.hop)) * a.hop
    rows = [a.bands.index(n) for n in SCORE_BANDS]
    pa = a.power[rows][:, a.index(a_in + k)]
    pc = c.power[rows][:, c.index(c_in + k * rate)]

    a_ctx = a.loudness_db(a_in - LOUDNESS_SEC, a_in)
    c_out = c_in + length * rate
    c_ctx = c.loudness_db(c_out, c_out + LOUDNESS_SEC)
    gain = float(np.clip(a_ctx - c_ctx, -MAX_GAIN_DB, MAX_GAIN_DB))
    pc = pc * 10 ** (gain / 10)

    masking = float(2 * np.minimum(pa, pc).sum() / ((pa + pc).sum() + 1e-12))
    continuity = abs(a_ctx - c_ctx - gain) / 12
    cut = CUT_WEIGHT * max(0.0, a_end - (a_in + length)) / max(a_end - a.times[0], 1e-6)
    bars = BAR_PENALTY * (off_bar(a, a_in) + off_bar(c, c_in))
    vocals = VOCAL_WEIGHT * _vocal_clash(a, c, a_in, c_in, rate, length)
    return {
        "total": float(masking + continuity + cut + bars + vocals),
        "masking": masking,
        "continuity": continuity,
        "cut": float(cut),
        "bars": float(bars),
        "vocals": float(vocals),
        "c_gain_db": gain,
    }


def _clash_center(a: Track, c: Track, group: str, a_in: float, c_in: float, rate: float,
                  beat: float, n_beats: int) -> float:
    """Bar boundary inside the overlap where the group's combined energy of A and
    C (over one bar around it) is lowest; for the mids and highs, also where the
    two songs do not sing at once."""
    bars = [j * beat for j in range(BEATS_PER_BAR, n_beats, BEATS_PER_BAR)] or [n_beats * beat / 2]
    window = np.arange(-BEATS_PER_BAR / 2, BEATS_PER_BAR / 2, a.hop / beat) * beat
    length = n_beats * beat

    def cost(t: float) -> float:
        energy = float((a.group_power(group, a_in + t + window)
                        + c.group_power(group, c_in + (t + window) * rate)).mean())
        if group == "low":
            return energy
        half = min(SWAP_HALF_BEATS * beat, t, length - t)
        return energy * (1 + VOCAL_CENTER_WEIGHT * _swap_clash(a, c, a_in, c_in, rate, t, half))

    return min(bars, key=cost)


def _automation(a: Track, c: Track, a_in: float, c_in: float, rate: float, beat: float, n_beats: int) -> dict:
    length = n_beats * beat
    kf = keyframer(a_in, c_in, rate)
    result = {"low": bass_swap(kf, _clash_center(a, c, "low", a_in, c_in, rate, beat, n_beats), beat / 8, length)}
    for group in ("mid", "high"):
        center = _clash_center(a, c, group, a_in, c_in, rate, beat, n_beats)
        half = min(SWAP_HALF_BEATS * beat, center, length - center)
        # Clashing keys or voices are swapped quickly, so they are heard together only briefly.
        if keys_clash(a, c) or _swap_clash(a, c, a_in, c_in, rate, center, half) > VOCAL_CLASH_SHARE:
            half = min(half, QUICK_SWAP_HALF_BEATS * beat)
        frames = [kf(0, 0, MUTE_DB)]
        for f in np.linspace(0, 1, 5):
            gain_a = 20 * np.log10(max(np.cos(f * np.pi / 2), 1e-6))
            gain_c = 20 * np.log10(max(np.sin(f * np.pi / 2), 1e-6))
            frames.append(kf(center - half + 2 * half * f, gain_a, gain_c))
        frames.append(kf(length, MUTE_DB, 0))
        result[group] = [f for i, f in enumerate(frames) if i == 0 or f["t"] > frames[i - 1]["t"]]
    return result


def plan_mix(map_a: dict, map_c: dict, grid: str = "beats", max_speedup: float = MAX_TEMPO_SHIFT,
             vocals_a: list[dict] | None = None, vocals_c: list[dict] | None = None, *,
             dj_seconds: float | None = None, min_beats: int = 0) -> dict:
    """The classic mix: the beat-aligned overlap (8 to 64 beats) where the low ends
    of A and C clash least, both starting on a downbeat where their bars are
    known, C's tempo matched to A's where it is close enough. vocals_a and
    vocals_c (analysis.vocal_segments) keep the voices from meeting. For an
    on-air DJ, reserve space for the actual speech and prefer instrumental bars."""
    if grid not in GRID_SOURCES:
        raise ValueError(f"grid must be one of {GRID_SOURCES}, got {grid!r}")
    a, c = Track(map_a, vocals_a), Track(map_c, vocals_c)
    if a.bpm <= 0 or c.bpm <= 0:
        raise NoFit("no tempo found in the outgoing or incoming track")
    rate, tempo_matched = tempo_rate(a.bpm, c.bpm, max_speedup)
    if not (a.trusted and c.trusted):
        rate, tempo_matched = 1.0, False
    beat = 60 / a.bpm
    _, a_end = _content_bounds(a)
    c_start, _ = _content_bounds(c)

    (a_grid, a_grid_info), (c_grid, c_grid_info) = _beat_grid(a, grid), _beat_grid(c, grid)
    a_beats = a_grid[a_grid <= a_end]
    c_entries = c_grid[c_grid >= c_start - c.hop][:C_ENTRY_BEATS]
    if not len(c_entries):
        c_entries = np.array([c_start])

    candidates = []
    # Finish the last word one bar before the end. Leave enough room to duck
    # before the first syllable and bring the music back before the splice.
    bar = BEATS_PER_BAR * beat
    release = max(bar, 1.75)
    for n_beats in ([n for n in OVERLAP_BEATS if n >= min_beats] if dj_seconds is None else range(8, 33, BEATS_PER_BAR)):
        length = n_beats * beat
        if dj_seconds is not None:
            at = length - release - dj_seconds
            if at < 0.75 or at > 0.75 + 2 * bar:
                continue
            spoken = at + np.arange(0, dj_seconds, VOCAL_STEP_SEC)
        for c_in in c_entries:
            c_out = c_in + length * rate
            if c_out > c.times[-1] or (rate != 1.0 and c_out > c.duration - C_END_MARGIN_SEC):
                continue
            for a_in in a_beats:
                if a_in + length > a_end + a.hop:
                    continue
                score = _score(a, c, float(a_in), float(c_in), length, rate, a_end)
                if dj_seconds is not None:
                    singing = a.voiced(a_in + spoken) | c.voiced(c_in + spoken * rate)
                    score["dj_vocal_overlap"] = float(singing.mean())
                    score["total"] += 2 * score["dj_vocal_overlap"] + 0.05 * at / bar
                candidates.append((score, float(a_in), float(c_in), n_beats))
    if not candidates:
        raise NoFit("segments too short for any beat-aligned overlap")

    candidates.sort(key=lambda x: x[0]["total"])
    score, a_in, c_in, n_beats = candidates[0]
    length = n_beats * beat
    automation = _automation(a, c, a_in, c_in, rate, beat, n_beats)
    strategy = Strategy.BEAT_MATCH if tempo_matched else Strategy.CROSSFADE
    if dj_seconds is not None:
        strategy = Strategy.DJ_BLEND
        # Hand over the low end on the final bar as the DJ finishes.
        automation["low"] = bass_swap(keyframer(a_in, c_in, rate), length - bar, beat / 8, length)
    plan = build_plan(
        strategy, a, c, a_in, c_in, rate, length, n_beats, automation,
        matched=tempo_matched, gain=score["c_gain_db"], grid_a=a_grid_info, grid_c=c_grid_info,
        score={k: round(v, 4) for k, v in score.items() if k != "c_gain_db"},
        alternatives=[
            {
                "a_mix_start_sec": round(ai, 3),
                "c_start_from_sec": round(ci, 3),
                "overlap_beats": nb,
                "score": round(s["total"], 4),
            }
            for s, ai, ci, nb in candidates[1:1 + ALTERNATIVES]
        ],
    )
    if dj_seconds is not None:
        plan["dj_start_sec"] = round(length - release - dj_seconds, 3)
        plan["dj_duration_sec"] = dj_seconds
    return plan
