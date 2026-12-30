"""Kick swap and bass swap: A's kick (or a simple, repeating bassline) stays on
under C's voice and melodies, then C's own takes over on a bar line. Where the
tempos differ, A alone first glides to C's, over more beats the further it has
to go; C always plays at its own speed. Only with both songs' stems.

The beats are taken from the hits in the stems themselves, so the two grids
meet where the songs' hits are."""

import numpy as np
import pyrubberband as pyrb
from scipy import ndimage, signal

from dsp import lr_lowpass, pad_or_trim, ramp_time
from mixer import (BEATS_PER_BAR, C_END_MARGIN_SEC, MUTE_DB, PITCH_CLASSES, Strategy, Track, _content_bounds,
                   allows_either, build_plan, camelot, gain_db, keys_clash,
                   keys_compatible)

SR = 44100
KICK_HZ = 150.0

# The glide: at most this much of A's tempo per beat, so it can be followed, over
# MIN_GLIDE_BEATS to MAX_GLIDE_BEATS. Tempos further apart than that allows are
# not mixed this way.
GLIDE_PER_BEAT = 0.0025
MIN_GLIDE_BEATS = 8
MAX_GLIDE_BEATS = 96
NO_GLIDE = 0.002  # tempos this close need none
MAX_APART = GLIDE_PER_BEAT * MAX_GLIDE_BEATS
# A is heard at least this long before the glide starts.
MIN_A_BEFORE_SEC = 30.0

# A steady run of hits: at least this many, each this near a beat, at most one
# beat in a row missing, and their fitted grid this close to them.
MIN_HITS = 12
HIT_NEAR_SEC = 0.04
FIT_SEC = 0.012
# A ends on the run and C starts with it: this many beats from the song's edge. A's
# may stop earlier, its outro then being left out; C's start is not skipped further.
A_EDGE_BEATS = 32
C_EDGE_BEATS = 17
# C's voice and melodies ride on A's part for this many beats.
OVER_BEATS = (16, 8)
SAMPLE_BEATS = 4
# A is fading where a bar is this much below its recent ones; looked for this far back.
FADING_DB = 3.0
FADE_BACK_BARS = 8

# A bassline simple enough to carry over: on its note (or two) in this share of
# the beats, sounding in this share, and each bar like the next.
BASS_ONE_NOTE = 0.75
BASS_TWO_NOTES = 0.9
BASS_SOUNDS = 0.75
BASS_BARS_ALIKE = 0.7
BASS_HEARD_DB = 12.0  # at most this far below the song, A's and C's alike
ACTIVE_DB = 25.0
SCALES = {"major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10)}
# A bassline is only carried over where both songs' keys were heard at least this surely.
BASS_KEY_STRENGTH = 0.55

JOIN_SEC = 0.02
PRE_SEC = 0.01
# Each held kick is played whole, its click too, up to here; A's other drums, stretched and
# so a few ms off it, are silent meanwhile and fade in over CLICK_FADE_SEC.
CLICK_SEC = 0.06
CLICK_FADE_SEC = 0.03


def near_enough(bpm_a: float, bpm_c: float) -> bool:
    return bpm_a > 0 and bpm_c > 0 and abs(bpm_c / bpm_a - 1) <= MAX_APART


def glide_beats(to: float) -> int | None:
    """Beats of A over which its tempo moves to `to` times itself."""
    apart = abs(to - 1)
    if apart <= NO_GLIDE:
        return 0
    beats = max(MIN_GLIDE_BEATS, BEATS_PER_BAR * int(np.ceil(apart / GLIDE_PER_BEAT / BEATS_PER_BAR - 1e-9)))
    return beats if beats <= MAX_GLIDE_BEATS else None


def hits(x: np.ndarray) -> np.ndarray:
    """Seconds where the hits of x (samples, 2) start."""
    step = SR // 1000
    n = len(x) // step
    if n < 100:
        return np.zeros(0)
    power = (x[:n * step].mean(axis=1) ** 2).reshape(n, step).mean(axis=1)
    env = np.sqrt(np.maximum(ndimage.uniform_filter1d(power, 8), 0.0))  # its running sum can dip below 0
    top = np.percentile(env, 99)
    if top < 1e-4:
        return np.zeros(0)
    peaks, _ = signal.find_peaks(env, height=0.2 * top, prominence=0.15 * top, distance=220)
    out = []
    back = 150  # a long kick is loudest well after it starts
    for p in peaks:
        lo = max(0, p - back)
        i = lo + int(env[lo:p + 1].argmin())  # the quietest point before the hit
        level = env[i] + 0.25 * (env[p] - env[i])
        j = p
        while j > i and env[j] > level:
            j -= 1
        out.append(j * step / SR)  # a step is just under 1 ms
    return np.asarray(out)


def attack_shift(x: np.ndarray, found: np.ndarray) -> float:
    """Seconds (usually a little before) from the low-end hits `found` in x to
    where the whole sound of the hit, its click too, starts."""
    step = SR // 1000
    n = len(x) // step
    env = np.sqrt((x[:n * step].mean(axis=1) ** 2).reshape(n, step).mean(axis=1))
    env = ndimage.maximum_filter1d(env, 3)
    shifts = []
    for t in found:
        i = int(t * SR / step)
        if i < 110 or i + 30 > n:
            continue
        floor = np.percentile(env[i - 110:i - 50], 50)
        top = env[i - 50:i + 30].max()
        above = np.flatnonzero(env[i - 50:i + 30] > floor + 0.3 * (top - floor))
        if top > 1.4 * floor and len(above):
            shifts.append((above[0] - 50) * step / SR)
    return float(np.median(shifts)) if len(shifts) >= len(found) / 2 else 0.0


def runs(times: np.ndarray, bpm: float) -> list[tuple[float, float, int]]:
    """The steady runs of hits about a beat of bpm apart: (first beat, period,
    beats) of the grid fitted to each, in the order they come."""
    period = 60 / bpm
    out, i = [], 0
    while i < len(times):
        k, t, have = [0], [times[i]], period
        j = i + 1
        while j < len(times):
            gap = times[j] - t[-1]
            beats = int(round(gap / have))
            if beats > 2:
                break
            if beats >= 1 and abs(gap - beats * have) <= HIT_NEAR_SEC:
                k.append(k[-1] + beats)
                t.append(times[j])
                if len(k) >= 8:
                    have = float(np.polyfit(k, t, 1)[0])
            j += 1
        if len(k) >= MIN_HITS and len(k) >= 0.7 * (k[-1] + 1):
            step, first = np.polyfit(k, t, 1)
            if np.median(np.abs(first + step * np.asarray(k) - t)) <= FIT_SEC and abs(step / period - 1) <= 0.03:
                out.append((float(first), float(step), k[-1] + 1))
                i = int(np.searchsorted(times, t[-1])) + 1
                continue
        i += 1
    return out


def _low(x: np.ndarray) -> np.ndarray:
    return lr_lowpass(x, KICK_HZ, SR)


def _level_db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(x ** 2) + 1e-12))


def _sounds(stems, names: tuple[str, ...], start: float, beat: float, beats: int) -> np.ndarray:
    """Per beat from `start` of the file, whether any of the stems `names` plays."""
    n = int(round(beat * SR))
    song = sum(stems.at(name, start, beats * n) for name in stems.parts)
    floor = _level_db(song) - ACTIVE_DB
    x = sum(stems.at(name, start, beats * n) for name in names)
    return np.array([_level_db(x[i * n:(i + 1) * n]) > floor for i in range(beats)])


def _bass_heard(stems, start: float, seconds: float) -> bool:
    n = int(seconds * SR)
    song = sum(stems.at(name, start, n) for name in stems.parts)
    return _level_db(stems.at("bass", start, n)) > _level_db(song) - BASS_HEARD_DB


def simple_bass(stems, start: float, beat: float, beats: int) -> set[int] | None:
    """The pitch classes of the bassline in `beats` from `start`, where it is one
    note or two, always there and repeating by the bar; else None."""
    n = int(round(beat * SR))
    x = stems.at("bass", start, beats * n).mean(axis=1)
    on = _sounds(stems, ("bass",), start, beat, beats)
    if on.mean() < BASS_SOUNDS:
        return None
    if not _bass_heard(stems, start, beat * beats):
        return None
    notes = []
    size = 1 << 17
    for i in np.flatnonzero(on):
        piece = x[i * n:(i + 1) * n]
        spectrum = np.abs(np.fft.rfft(piece * np.hanning(len(piece)), size))
        freqs = np.fft.rfftfreq(size, 1 / SR)
        band = (freqs >= 30) & (freqs <= 250)
        f = freqs[band][int(spectrum[band].argmax())]
        notes.append(int(round(12 * np.log2(f / 440) + 69)) % 12)
    values, counts = np.unique(notes, return_counts=True)
    order = np.argsort(counts)[::-1]
    share = counts[order] / len(notes)
    if share[0] >= BASS_ONE_NOTE:
        kept = {int(values[order[0]])}
    elif share[:2].sum() >= BASS_TWO_NOTES:
        kept = {int(v) for v in values[order[:2]]}
    else:
        return None
    hop = n // 8
    env = np.sqrt((x[:beats * 8 * hop].reshape(-1, hop) ** 2).mean(axis=1))
    bars = env[:len(env) // (8 * BEATS_PER_BAR) * 8 * BEATS_PER_BAR].reshape(-1, 8 * BEATS_PER_BAR)
    # A held note has no rhythm to compare: its level alone says it repeats.
    if env.std() < 0.15 * env.mean():
        return kept
    if len(bars) < 2 or any(np.std(b) < 1e-6 for b in bars):
        return None
    alike = [float(np.corrcoef(p, q)[0, 1]) for p, q in zip(bars, bars[1:])]
    return kept if np.median(alike) >= BASS_BARS_ALIKE else None


def _fits_key(notes: set[int], a: Track, c: Track) -> bool:
    """The two keys mix on the Camelot wheel (the same, the relative one or a
    neighbour), and A's bass notes are notes of C's scale."""
    if not keys_compatible(camelot(a.key, a.scale), camelot(c.key, c.scale)) or c.scale not in SCALES:
        return False
    return all((note - PITCH_CLASSES[c.key]) % 12 in SCALES[c.scale] for note in notes)


def _grids(stems, start: float, length: float, bpm: float, part: str) -> list[tuple[float, float, int]]:
    """The runs of the hits of a stem's kick, or bassline, in file seconds."""
    x = stems.at("drums" if part == "kick" else "bass", start, int(length * SR))
    found = hits(_low(x))
    out = []
    for first, step, beats in runs(found, bpm):
        if part == "kick":  # one shift for a run: both songs' grids are timed the same way
            first += attack_shift(x, found[(found > first - 0.05) & (found < first + (beats - 1) * step + 0.05)])
        out.append((start + first, step, beats))
    return out


def _on_downbeat(track: Track, first: float, step: float, k: int, offset: float, by: int) -> int:
    """Beat k of a grid, moved (by -1 or 1) to the downbeat where bars are known."""
    for j in range(k, k + by * BEATS_PER_BAR, by):
        if track.bar_beat(first + j * step - offset) in (None, 0):
            return j
    return k


def _before_fade(stems, first: float, step: float, k: int) -> int:
    """Beat k of A's grid, moved back by whole bars while A is already fading
    there, so that the glide lands and C comes in on a song still at its level."""
    def level(j: int) -> float:
        n = int(BEATS_PER_BAR * step * SR)
        return _level_db(sum(stems.at(name, first + j * step, n) for name in stems.parts))

    earlier = [j for j in range(k, k - FADE_BACK_BARS * BEATS_PER_BAR - 1, -BEATS_PER_BAR)
               if j >= SAMPLE_BEATS and first + j * step >= stems.start_sec]
    if not earlier:
        return k
    full = max(level(j) for j in earlier)
    return next(j for j in earlier if level(j) >= full - FADING_DB)


def plan(a: Track, c: Track, stems_a, stems_c, offset_a: float, allowed, note,
         key_strength: float = 0.0, why: list[str] | None = None) -> dict | None:
    """A kick swap where A ends on a kick and C starts with one, else a bass swap
    where A ends on a simple bassline; None where neither fits. key_strength is
    how surely the less sure of the two keys was heard."""
    for part, strategy in (("kick", Strategy.KICK_SWAP), ("bass", Strategy.BASS_SWAP)):
        if part == "bass" and key_strength < BASS_KEY_STRENGTH:
            continue
        if allows_either(allowed, strategy):
            made = _plan(part, strategy, a, c, stems_a, stems_c, offset_a, note, why)
            if made:
                return made
    return None


def _plan(part: str, strategy: Strategy, a: Track, c: Track, stems_a, stems_c, offset_a: float, note,
          why: list[str] | None = None) -> dict | None:
    def no(reason: str) -> None:
        if why is not None:
            why.append(f"{part} swap: {reason}")

    if not near_enough(a.bpm, c.bpm):
        return no("tempos too far apart")
    # A's last run of hits, reaching the end of the song: its kick's, or, for a
    # bassline without one, the bass notes'.
    end_a = min(_content_bounds(a)[1] + offset_a, stems_a.end_sec)
    hit_by = ("kick",) if part == "kick" else ("kick", "bass")
    for a_part in hit_by:
        found = _grids(stems_a, stems_a.start_sec, stems_a.end_sec - stems_a.start_sec, a.bpm, a_part)
        if found and end_a - (found[-1][0] + (found[-1][2] - 1) * found[-1][1]) <= A_EDGE_BEATS * found[-1][1]:
            break
    else:
        return no(f"A has no steady {part} near its end")
    first_a, pa, beats_a = found[-1]
    last = beats_a - 1
    # C's first run, from its start.
    c_start = max(_content_bounds(c)[0], 0.0)
    for c_part in hit_by:
        found = [g for g in _grids(stems_c, 0.0, stems_c.end_sec, c.bpm, c_part) if g[0] - c_start <= C_EDGE_BEATS * g[1]]
        if found:
            break
    if not found:
        return no(f"C has no steady {part} at its start")
    first_c, pc, beats_c = found[0]

    to = pa / pc
    ramp_beats = glide_beats(to)
    if ramp_beats is None:
        return no("tempos too far apart")
    # A lands on a downbeat with some of the run still to come, the part's last bars behind it.
    k_a = _on_downbeat(a, first_a, pa, last - BEATS_PER_BAR, offset_a, -1)
    if k_a < SAMPLE_BEATS:
        k_a = _on_downbeat(a, first_a, pa, last, offset_a, -1)
    k_a = _before_fade(stems_a, first_a, pa, k_a)
    land = first_a + k_a * pa
    s = land - max(ramp_beats, BEATS_PER_BAR) * pa
    if k_a < SAMPLE_BEATS or land - SAMPLE_BEATS * pa < stems_a.start_sec or s < MIN_A_BEFORE_SEC:
        return no("no room in A")
    k_c = _on_downbeat(c, first_c, pc, 0, 0.0, 1)
    while first_c + k_c * pc < 0:
        k_c += BEATS_PER_BAR
    c_in = first_c + k_c * pc
    over = next((n for n in OVER_BEATS if k_c + n + BEATS_PER_BAR <= beats_c
                 and c_in + (n + BEATS_PER_BAR) * pc <= min(stems_c.end_sec, c.duration - C_END_MARGIN_SEC)), None)
    if over is None:
        return no("C's run is too short")
    if part == "bass":
        notes = simple_bass(stems_a, land - 2 * BEATS_PER_BAR * pa, pa, 2 * BEATS_PER_BAR)
        if (not notes or not _fits_key(notes, a, c)
                or not _bass_heard(stems_c, c_in + over * pc, 2 * BEATS_PER_BAR * pc)):
            return no("bassline not simple enough, or keys clash")

    ramp = {"from_sec": round(s - offset_a, 4), "length_sec": round(land - s, 4), "rate": round(to, 6), "fine": True}
    arrive = float(ramp_time(land, s, land - s, to)) if ramp_beats else land
    delay, length = arrive - s, arrive - s + over * pc

    def beat(found_at: np.ndarray, default: int) -> int:
        return int(np.argmax(found_at)) if found_at.any() else default

    melody = beat(_sounds(stems_c, ("other", "vocals"), c_in, pc, over), over)
    voice = beat(_sounds(stems_c, ("vocals",), c_in, pc, over), over)
    swap = {"part": part, "beat_sec": round(pc, 6), "beats": over,
            "gains": _gains(part, over, melody, voice, keys_clash(a, c))}

    a_in, a_land = s - offset_a, land - offset_a
    a_part = {"ramp": ramp} if ramp_beats else {}
    made = build_plan(strategy, a, c, a_in, c_in, 1.0, length, max(ramp_beats, BEATS_PER_BAR) + over,
                      _bands(a_in, c_in, delay, length, pc), matched=True,
                      gain=gain_db(a, c, a_land, c_in + over * pc),
                      grid_a={"source": "stems"}, grid_c={"source": "stems"}, a_extra=a_part, delay=delay)
    made["a"]["bpm"] = round(60 / pa, 3)
    made["overlap_beats"] = over
    made["swap"] = swap
    glide = (f"A glides from {60 / pa:.0f} to {60 / pc:.0f} BPM over {ramp_beats} beats, then " if ramp_beats
             else "")
    note(f"{glide}A's {'kick' if part == 'kick' else 'bassline'} carries C's start for {over} beats")
    return made


def _gains(part: str, over: int, melody: int, voice: int, clash: bool) -> dict:
    """Per side and stem, the gain (0..1) at beats from A's landing: [[beat, gain]].
    melody and voice are the beats where C's melodies and voice first sound."""
    def on(at: float, ramp: float = 0.0) -> list:
        return [[0, 0.0], [at, 0.0], [at + max(ramp, 0.02), 1.0]]

    def off(at: float, ramp: float = 0.0) -> list:
        return [[0, 1.0], [at, 1.0], [at + max(ramp, 0.02), 0.0]]

    end = over - 0.02
    # A's melodies hold until C's are there, so nothing is left empty.
    if clash:
        other_off = max(0, min(melody, over) - 4)
        a_other, c_other = off(other_off, max(min(melody, over) - other_off, 1)), on(max(min(melody, over), 1) - 0.02)
    else:
        a_other, c_other = off(min(melody, over - 4), 4), on(0)
    voice_gone = max(min(voice, over - 4), 2)
    a_side = {"vocals": off(voice_gone - 2, 2), "other": a_other}
    c_side = {"vocals": on(voice_gone - 0.02) if voice < 2 else on(0), "other": c_other}
    if part == "kick":
        half = over / 2
        a_side |= {"tops": off(0, half), "bass": off(0, 2) if clash else off(end), "kick": off(0)}
        c_side |= {"tops": on(0, half), "bass": on(end), "kick": on(end)}
    else:
        a_side |= {"tops": off(0), "kick": off(0), "bass": off(0)}
        c_side |= {"tops": on(0), "kick": on(0), "bass": on(end)}
    return {"a": a_side, "c": c_side}


def _bands(a_in: float, c_in: float, delay: float, length: float, beat: float) -> dict:
    """The band automation, for where the stems are not there to render with."""
    swap = length - BEATS_PER_BAR * beat

    def band(points: list[tuple[float, float, float]]) -> list[dict]:
        return [{"t": round(t, 3), "a_time": round(a_in + t, 3), "c_time": round(c_in + max(t - delay, 0.0), 3),
                 "a_db": a_db, "c_db": c_db} for t, a_db, c_db in points]

    fade = [(0, 0.0, MUTE_DB), (delay, 0.0, MUTE_DB), (swap, -6.0, -3.0), (length, MUTE_DB, 0.0)]
    low = [(0, 0.0, MUTE_DB), (swap, 0.0, MUTE_DB), (swap + beat / 4, MUTE_DB, 0.0), (length, MUTE_DB, 0.0)]
    return {"low": band(low), "mid": band(fade), "high": band(fade)}


def _curve(points: list, beat: float, t: np.ndarray) -> np.ndarray:
    """Equal-power gain at t seconds from A's landing."""
    gain = np.interp(t, [p[0] * beat for p in points], [p[1] for p in points])
    return np.sin(gain * np.pi / 2)[:, None]


def _parts(stems, start: float, n: int) -> dict[str, np.ndarray]:
    drums = stems.at("drums", start, n)
    kick = _low(drums)
    return {"vocals": stems.at("vocals", start, n), "other": stems.at("other", start, n),
            "bass": stems.at("bass", start, n), "kick": kick, "tops": drums - kick}


def land_sec(plan: dict) -> float:
    """Where in A's file it arrives at C's tempo and C comes in."""
    ramp = plan["a"].get("ramp")
    return ramp["from_sec"] + ramp["length_sec"] if ramp else plan["a"]["mix_start_sec"] + plan["c"]["delay_sec"]


def covers(plan: dict, stems_a, stems_c) -> bool:
    pc, over = plan["swap"]["beat_sec"], plan["swap"]["beats"]
    to = plan["a"].get("ramp", {}).get("rate", 1.0)
    return (stems_a.covers(land_sec(plan) - SAMPLE_BEATS * pc * to, land_sec(plan))
            and stems_c.covers(plan["c"]["start_from_sec"], plan["c"]["start_from_sec"] + over * pc))


def a_source(a_audio: np.ndarray, plan: dict, stems) -> np.ndarray:
    """A's file with its stems' gains from the landing on, before the glide. The
    part that carries on is left out: held() plays it."""
    swap = plan["swap"]
    to = plan["a"].get("ramp", {}).get("rate", 1.0)
    beat, over, land = swap["beat_sec"], swap["beats"], land_sec(plan)
    start = land - 0.2
    i = int(round(start * SR))
    n = int(round((0.2 + (over + 2) * beat * to) * SR))
    # Silence after A's end where the mix runs past it; fit_length would stretch the whole song.
    out = pad_or_trim(a_audio, i + n) if i + n > len(a_audio) else a_audio.copy()
    t = (np.arange(n) / SR - 0.2) / to  # seconds of the mix from the landing
    parts = _parts(stems, start, n)
    gains = swap["gains"]["a"]
    held = swap["part"]
    mixed = np.zeros((n, 2))
    for name, x in parts.items():
        gain = _curve(gains[name], beat, t)
        if name == held:  # up to the landing, then it is held() that plays it
            gain = (t < -PRE_SEC).astype(float)[:, None]
        elif name == "tops" and held == "kick":
            since = np.mod(t + PRE_SEC, beat) - PRE_SEC  # from the beat, on the mix's clock
            between = np.clip((since - CLICK_SEC) / CLICK_FADE_SEC, 0.0, 1.0)
            gain = gain * np.where(t < -PRE_SEC, 1.0, between)[:, None]
        mixed += x * gain
    join = int(JOIN_SEC * SR)
    fade = np.linspace(0.0, 1.0, join)[:, None]
    mixed[:join] = out[i:i + join] * (1 - fade) + mixed[:join] * fade
    out[i:i + n] = mixed
    out[i + n:] = 0.0
    return out


def held(plan: dict, stems) -> np.ndarray:
    """A's kick or bassline, looped at C's tempo from the landing to the swap."""
    swap = plan["swap"]
    to = plan["a"].get("ramp", {}).get("rate", 1.0)
    beat, over, land = swap["beat_sec"], swap["beats"], land_sec(plan)
    pa = beat * to
    total = int(round(over * beat * SR))
    out = np.zeros((total + SR, 2))
    pre = int(round(PRE_SEC * SR))
    if swap["part"] == "kick":
        # Its own hits, as they are, on C's beats: no stretching.
        size = int(round(min(0.45, 0.92 * min(pa, beat)) * SR))
        fade = min(int(0.04 * SR), size // 4)
        shape = np.ones((size, 1))
        shape[:pre // 2] = np.linspace(0, 1, pre // 2)[:, None]
        shape[-fade:] = np.linspace(1, 0, fade)[:, None]
        samples = []
        for k in range(SAMPLE_BEATS, 0, -1):
            drums = stems.at("drums", land - k * pa - PRE_SEC - 0.2, int(0.2 * SR) + size)
            low = _low(drums)
            samples.append((low[int(0.2 * SR):] * shape, (drums - low)[int(0.2 * SR):] * shape))
        since = np.arange(size) / SR - PRE_SEC
        click = np.clip(1 - (since - CLICK_SEC) / CLICK_FADE_SEC, 0.0, 1.0)
        for j in range(over):
            low, high = samples[j % SAMPLE_BEATS]
            at = int(round(j * beat * SR)) - pre
            piece = low + high * click[:, None]
            skip = max(0, -at)
            out[at + skip:at + size] += piece[skip:]
    else:
        bar = SAMPLE_BEATS * beat * SR
        join = int(JOIN_SEC * SR)
        # The bars and, for the join with their next round, a little past them: at the song's own
        # speed, or the loop would drift and its note with it.
        size = int(np.ceil(bar)) + join
        source = stems.at("bass", land - SAMPLE_BEATS * pa, int(np.ceil(size * to)))
        piece = source if abs(to - 1) < 1e-4 else pyrb.time_stretch(source, SR, to)
        piece = pad_or_trim(piece, size)
        piece[:join] *= np.linspace(0, 1, join)[:, None]
        piece[-join:] *= np.linspace(1, 0, join)[:, None]
        for j in range(int(np.ceil(total / bar))):
            at = int(round(j * bar))
            room = min(len(piece), len(out) - at)
            out[at:at + room] += piece[:room]
    out = out[:total]
    tail = min(int(PRE_SEC * SR), total)
    out[-tail:] *= np.linspace(1, 0, tail)[:, None]
    return out


def mix_c(c_out: np.ndarray, plan: dict, stems) -> None:
    """C's stems on their gains up to the swap, in place; then C itself."""
    swap = plan["swap"]
    beat, over = swap["beat_sec"], swap["beats"]
    n = min(int(round((over * beat + 0.2) * SR)), len(c_out))
    t = np.arange(n) / SR
    parts = _parts(stems, plan["c"]["start_from_sec"], n)
    gains = swap["gains"]["c"]
    mixed = sum(x * _curve(gains[name], beat, t) for name, x in parts.items())
    join = min(int(JOIN_SEC * SR), n)
    fade = np.linspace(0.0, 1.0, join)[:, None]
    mixed[-join:] = mixed[-join:] * (1 - fade) + c_out[n - join:n] * fade
    c_out[:n] = mixed
