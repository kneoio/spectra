"""The special strategies for transition clips (see mixer.Strategy) and the choice
between them: plan_transition. Each planner returns a plan, or None when the two
songs do not allow its strategy.

Order of preference: a pad A ends on, A's kick or bassline, a snare in both
songs, the classic beat match (mixer.plan_mix) when it is good, and else an
effect that ends A (echo, reverb, filter sweep)."""

import zlib

import numpy as np

from detect import BASS_LOOP_BEATS, drumminess, fade_start, find_groove, find_snare, pad_at_end, pad_at_start
from mixer import (BAND_GROUPS, BEATS_PER_BAR, C_END_MARGIN_SEC, CONTEXT_SEC, Strategy, Track,
                   _content_bounds, bass_swap, build_plan, camelot, gain_db, keyframer, keys_compatible,
                   plan_mix, tempo_rate, two_fades)

# In a transition C must not be heard slowing down after the mix, so it may be
# sped up to match A only this little; slowed down to match, it speeds up after.
MAX_TRANSITION_SPEEDUP = 0.02
# Beats are only matched if C's own come within this many beats of its entry.
MAX_LATE_BEATS = 8
SOFT_DRUMS = 6.5
BAD_SCORE = 0.45

# Holds: the outgoing song is kept going (groove loop or stretched pad) under C.
HOLD_LEAD_BEATS = 8
HOLD_BEATS = 16
HOLD_BEATS_CHOICES = (12, 16, 20)
KICK_LOOP_BEATS = 4
SNARE_LOOP_BEATS = 4
HOLD_PRE_SEC = 0.02
SWAP_GROOVE_BEATS = 8
# A straight grid is trusted this many beats past the groove it was fitted on.
GROOVE_TRUST_BEATS = 16
PAD_OVERLAP_SEC = (13.0, 18.0)
PAD_MIN_OVERLAP_SEC = (10.0, 14.0)
PAD_CLASH_OVERLAP_SEC = (8.0, 11.0)
PAD_MAX_STRETCH = 2.0
PAD_LEAD_SEC = 1.0  # original pad before the stretched part, so the clip starts on A's own samples
PAD_END_MARGIN_SEC = 0.5

# Effects: A ends in one where the songs cannot be blended well.
EFFECT_LEAD_BEATS = 4
EFFECT_BPM_RANGE = (80.0, 160.0)
BIG_ROOM_SEC = 4.0
BIG_ONE_IN = 4
FILTER_BEATS = [8, 16, 16, 24]
FILTER_BASS_SWAP = (0.35, 0.5)
# How much each mix may differ: (low, high) is any value between, [..] one of the
# list. Whole beats only where the beat is involved; pitch is never varied. The
# order of the keys is the order of the random draws, so keep it.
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

NO_GRID = {"source": "none", "strength": 0.0}


def plan_transition(map_a: dict, map_c: dict, attack_a: dict, attack_c: dict, grid: str = "beats") -> dict:
    """The plan for a transition clip: a special strategy where the songs allow
    one, else plan_mix. A held A plays past its own audio (see a.hold)."""
    a, c = Track(map_a), Track(map_c)
    hold_beats = _vary(_variation(a, c), list(HOLD_BEATS_CHOICES))
    plan = _pad_plan(a, c)
    for planner in (_groove_plan, _snare_plan):
        for beats in (hold_beats, HOLD_BEATS):
            plan = plan or planner(a, c, attack_a, attack_c, beats)
    if plan:
        return plan
    try:
        plan = plan_mix(map_a, map_c, grid, MAX_TRANSITION_SPEEDUP)
    except ValueError:
        plan = None
    if (plan and plan["tempo_matched"] and plan["score"]["total"] < BAD_SCORE
            and not _beats_late(c, plan["c"]["start_from_sec"])):
        return plan
    plan = _effect_plan(a, c) or plan
    if plan is None:
        raise ValueError("segments too short for any beat-aligned overlap")
    return plan


def _special_plan(strategy: Strategy, a: Track, c: Track, a_in: float, c_in: float, length: float, beats: int,
                  a_extra: dict, automation: dict, *, rate: float = 1.0, matched: bool = False,
                  grid_a: dict | None = None, grid_c: dict | None = None, delay: float = 0.0) -> dict:
    return build_plan(strategy, a, c, a_in, c_in, rate, length, beats, automation, matched=matched,
                      gain=gain_db(a, c, a_in, c_in + (length - delay) * rate),
                      grid_a=grid_a or dict(NO_GRID), grid_c=grid_c or dict(NO_GRID), a_extra=a_extra, delay=delay)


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


def _beats_start(c: Track, c_in: float) -> float:
    """Where C's drums begin, at or after c_in; its end if they do not."""
    for t in np.arange(c_in, c.times[-1] - 2, 0.5):
        if drumminess(c, t, t + 2) > SOFT_DRUMS:
            return float(t)
    return float(c.times[-1])


def _beats_late(c: Track, c_in: float) -> bool:
    return _beats_start(c, c_in) - c_in > MAX_LATE_BEATS * 60 / c.bpm


def _matched_rate(ga, gc) -> float | None:
    """C's rate for its beats to land on A's, if allowed (no half or double time)."""
    rate, matched = tempo_rate(ga.bpm, gc.bpm, MAX_TRANSITION_SPEEDUP)
    if not matched or abs(rate - ga.bpm / gc.bpm) > 1e-9:
        return None
    return rate


def _groove_info(g, source: str) -> dict:
    return {"source": source, "residual_ms": round(g.residual * 1000, 1)}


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
    a_in = pad_end - min(have, length)
    c_in = max(0.0, pad_c[0] if pad_c else _content_bounds(c)[0])
    if c_in + length > c.times[-1]:
        return None

    kf = keyframer(a_in, c_in, 1.0)
    # A carries on at full level first, C has the last part for itself.
    bands = {
        "low": two_fades(kf, (length * 0.35, length * 0.75), (length * 0.35, length * 0.75), length),
        "mid": two_fades(kf, (length * 0.25, length), (0, length * 0.8), length),
        "high": two_fades(kf, (length * 0.15, length * 0.9), (0, length * 0.7), length),
    }
    hold = {"kind": "pad", "from_sec": round(a_in + PAD_LEAD_SEC, 3), "to_sec": round(pad_end, 3),
            "duration_sec": round(length - PAD_LEAD_SEC, 3)}
    return _special_plan(strategy, a, c, a_in, c_in, length, int(round(length * a.bpm / 60)), {"hold": hold}, bands)


def _groove_plan(a: Track, c: Track, attack_a: dict, attack_c: dict, hold_beats: int) -> dict | None:
    """The beats fit: after A's groove ends only its kick (or bassline) is kept
    going as a loop, C comes in above it, and then C's low end takes over."""
    ga, gc = find_groove(a, True, attack_a), find_groove(c, False, attack_c)
    if ga is None or gc is None or ga.kind is None or gc.kind is None:
        return None
    rate = _matched_rate(ga, gc)
    loop_beats = KICK_LOOP_BEATS if ga.kind == "kick" else BASS_LOOP_BEATS
    if rate is None or ga.beats < max(loop_beats, HOLD_LEAD_BEATS) + 1:
        return None

    beat = ga.period
    beats = HOLD_LEAD_BEATS + hold_beats
    length, lead = beats * beat, HOLD_LEAD_BEATS * beat
    hold_at = ga.at(ga.beats - 1)
    a_in = hold_at - lead
    if a_in < a.times[0] + CONTEXT_SEC:
        return None

    # C's groove has to be running by the time its low end comes in.
    first = int(np.ceil((max(_content_bounds(c)[0], 0.0) - c.hop - gc.start) / gc.period))
    swap_beat = beats - BEATS_PER_BAR
    k = max(first, -swap_beat)
    c_in = gc.at(k)
    while c_in < 0:
        k += 1
        c_in = gc.at(k)
    if k + swap_beat + SWAP_GROOVE_BEATS > gc.beats + GROOVE_TRUST_BEATS or _beats_late(c, c_in):
        return None
    c_out = c_in + length * rate
    if c_out > c.times[-1] or c_out > c.duration - C_END_MARGIN_SEC:
        return None

    kf = keyframer(a_in, c_in, rate)
    bands = {
        "low": bass_swap(kf, swap_beat * beat, beat / 8, length),
        "mid": two_fades(kf, (0, lead), (lead * 0.25, lead * 1.5), length),
        "high": two_fades(kf, (0, lead), (0, lead * 1.25), length),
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
    return _special_plan(strategy, a, c, a_in, c_in, length, beats, {"hold": hold}, bands, rate=rate, matched=True,
                         grid_a=_groove_info(ga, "groove"), grid_c=_groove_info(gc, "groove"))


def _snare_plan(a: Track, c: Track, attack_a: dict, attack_c: dict, hold_beats: int) -> dict | None:
    """Both songs have a clear snare: A thins out to its snare alone, which carries
    on as a loop while C, snare on snare, takes over from below."""
    ga, gc = find_snare(a, True, attack_a), find_snare(c, False, attack_c)
    rate = None if ga is None or gc is None else _matched_rate(ga, gc)
    if rate is None:
        return None
    beat = ga.period
    hold_at = ga.at((ga.beats - 1) // 2 * 2)
    a_in = hold_at - HOLD_LEAD_BEATS * beat
    if a_in < a.times[0] + CONTEXT_SEC:
        return None

    beats = HOLD_LEAD_BEATS + hold_beats
    length, lead = beats * beat, HOLD_LEAD_BEATS * beat
    # C enters on one of its snares, so they land on A's.
    k = 2 * int(np.ceil((_content_bounds(c)[0] - c.hop - gc.start) / gc.period / 2))
    k = max(k, 2 * int(np.ceil(-gc.start / gc.period / 2)), -HOLD_LEAD_BEATS)
    if k + HOLD_LEAD_BEATS + SWAP_GROOVE_BEATS > gc.beats + GROOVE_TRUST_BEATS:
        return None
    c_in = gc.at(k)
    c_out = c_in + length * rate
    if c_in < 0 or _beats_late(c, c_in) or c_out > c.times[-1] or c_out > c.duration - C_END_MARGIN_SEC:
        return None

    kf = keyframer(a_in, c_in, rate)
    bands = {
        "low": bass_swap(kf, lead, beat / 8, length),
        "mid": two_fades(kf, (length * 0.999, length), (lead * 0.25, lead * 1.25), length),
        "high": two_fades(kf, (length * 0.999, length), (lead * 0.25, lead * 1.25), length),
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
    return _special_plan(Strategy.SNARE_HOLD, a, c, a_in, c_in, length, beats, {"hold": hold}, bands, rate=rate,
                         matched=True, grid_a=_groove_info(ga, "snare"), grid_c=_groove_info(gc, "snare"))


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
    before = a.beats[a.beats <= min(fade_start(a), float(a.times[-1]))]
    if not len(before):
        return None
    cut = float(before[-1])
    c_in = max(0.0, _content_bounds(c)[0] - HOLD_PRE_SEC)
    rng = _variation(a, c)
    drastic = bool(_beats_start(c, c_in) - c_in >= BIG_ROOM_SEC or rng.integers(BIG_ONE_IN) == 0)

    soft = drumminess(a, max(a.times[0], cut - 8), cut) < SOFT_DRUMS
    steady = float(np.std(np.diff(a.beats[-16:]))) < 0.03 * 60 / a.bpm if len(a.beats) >= 8 else False
    if not soft and not steady:
        return _filter_plan(a, c, cut, c_in, beat, rng)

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
    # C's first beat falls on A's beat.
    first = float(c.beats[0]) if len(c.beats) else c_in
    enter -= (first - c_in + enter) % beat if first - c_in < 8 else 0.0
    delay = lead + max(enter, 0.0)
    length = lead + tail
    if c_in + length - delay + C_END_MARGIN_SEC > c.duration:
        return None

    kf = keyframer(a_in, c_in, 1.0)
    flat = [kf(0, 0, 0), kf(length, 0, 0)]
    return _special_plan(strategy, a, c, a_in, c_in, length, int(round(length / beat)), {"effect": effect},
                         {band: list(flat) for band in BAND_GROUPS}, delay=delay)


def _filter_plan(a: Track, c: Track, cut: float, c_in: float, beat: float,
                 rng: np.random.Generator) -> dict | None:
    """A thins out under a rising highpass while C, under an opening lowpass,
    takes over the low end partway."""
    beats = _vary(rng, FILTER_BEATS)
    length = beats * beat
    a_in = cut - length
    if a_in < a.times[0] + CONTEXT_SEC or c_in + length + C_END_MARGIN_SEC > c.duration:
        return None
    kf = keyframer(a_in, c_in, 1.0)
    bands = {
        "low": bass_swap(kf, length * _vary(rng, FILTER_BASS_SWAP), beat / 2, length),
        "mid": two_fades(kf, (length * 0.5, length), (0, beat * 2), length),
        "high": two_fades(kf, (length * 0.6, length), (0, beat * 2), length),
    }
    effect = {"kind": "filter", "cut_sec": round(cut, 4), "open_sec": round(length * 0.7, 3), "drastic": False,
              "width": round(_vary(rng, WIDTH), 3)}
    return _special_plan(Strategy.FILTER_SWEEP, a, c, a_in, c_in, length, beats, {"effect": effect}, bands)
