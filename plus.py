"""The "plus" versions of the mixes: the same plan with one more, more radical
layer. choose() turns a plan into its plus version and apply() plays the layer
on the finished A and C of render.mix_audio. A plan of one has strategy
"<base>_plus" and "plus": {"layers", "drop_sec", "beat_sec"}, times in seconds
from A's mix start.

Every layer starts from the untouched sound at A's mix start and has ended
before the clip goes back to C's own file, so the clip still joins both songs."""

import numpy as np

from effects import beat_roll, chop, riser, sweep
from mixer import BEATS_PER_BAR, Strategy, Track, allows, plus_name

# The drop is on C's first bar line once the plan has let C's bass in this far.
BASS_IN_DB = -3.0
# C has its bass in a bar whose low band is at most this far below its loudest bar.
BASS_THERE_DB = 10.0
# C is highpassed this far (see effects.sweep) until the drop, where its low end slams in.
C_HELD_BACK = 0.85
# Both songs cut out for this many beats right before the drop, so it hits.
GAP_BEATS = 1.0
DROP_JOIN_SEC = 0.01
# How far A's sweep goes, and how much it rings at its cutoff.
SWEEP_TO = 0.95
TAIL_SWEEP_TO = 0.95
RESONANCE = 5.0
RISER_LEVEL = 1.3
RISER_BEATS = 16
# The sweep of a blend or hold without plus: A's low end goes once C's bass is in.
BASE_SWEEP_TO = 0.75
BASE_RESONANCE = 3.0
# A plus ring-out is this much louder, and its reverb or echoes last longer.
BIGGER_LEVEL = 1.4
BIGGER_DECAY = 1.3
# Break: the last bar before C drops in, both songs together, chopped ever faster
# and two octaves up; the beat left over is silent.
BREAK = [[0.5, 2], [0.25, 4], [0.125, 8]]
BREAK_BEATS = 4
BREAK_RISER_LEVEL = 1.2
# The plus chop drop: more, shorter and higher pieces, and a longer stop.
CHOP_PLUS = [[1, 1], [0.5, 4], [0.25, 4], [0.125, 8], [0.0625, 16]]
ROLL = [[1, 1], [0.5, 2], [0.25, 4], [0.125, 8]]  # one bar
# Stutter: over the last bar, eighths for two beats, then sixteenths.
STUTTER = ((2, 0.5), (2, 0.25))
STUTTER_OPEN = 0.55
EDGE_SEC = 0.005

BLENDS = ("beat_match", "stem_blend", "extended_stem_blend", "tempo_ramp")
DROPS = ("tape_stop", "beat_roll", "noise_riser", "chop_drop")
HOLDS = ("kick_hold", "bass_hold", "snare_hold", "pad_hold", "pad_blend")
LAYERS = {
    **{s: ("sweep", "drop") for s in BLENDS},
    "stem_blend": ("sweep", "drop"),
    **{s: ("sweep", "drop", "riser") for s in HOLDS},
    **{s: ("bigger", "drop", "riser") for s in ("echo_out", "big_echo_out", "reverb_out", "big_reverb_out")},
    "filter_sweep": ("sweep", "stutter", "drop"),
    "tape_stop": ("sweep", "stutter", "riser"),
    "beat_roll": ("riser", "tail_sweep"),
    "noise_riser": ("roll",),
    "mashup": ("sweep", "drop"),
    "chop_drop": ("bigger",),
}


def wants_plus(allowed: frozenset[str] | None, base: str, draw: float) -> bool:
    """Whether a `base` mix becomes its plus version: half the time where both
    are allowed, always where only the plus one is."""
    if base not in LAYERS or not allows(allowed, plus_name(base)):
        return False
    return not allows(allowed, base) or draw < 0.5


def _bass_in(plan: dict) -> float:
    """Seconds after A's mix start when the plan has C's low end fully in."""
    stems = plan.get("stem_automation")
    points = stems["c"]["bass"] if stems else plan["automation"]["low"]
    key = "db" if stems else "c_db"
    return next((float(p["t"]) for p in points if p[key] >= BASS_IN_DB), float("inf"))


def _drop(plan: dict, c: Track, length: float, beat: float) -> float | None:
    """Where the drop can hit, seconds after A's mix start: on a bar line of C
    (a beat where its bars are not known), at or after the plan lets C's bass
    in, at least a bar into the mix and before A stops, and only where C's own
    bass is playing: a drop into an intro without it is a hole. None: nowhere."""
    delay = float(plan["c"].get("delay_sec", 0.0))
    c_in, rate = plan["c"]["start_from_sec"], plan["c"]["playback_rate"]
    if c.downbeat is None:
        lines = c.beats
    else:
        bar = BEATS_PER_BAR * 60 / c.bpm
        lines = c.downbeat + np.arange(np.floor((c_in - c.downbeat) / bar), length * rate / bar + 1) * bar
    earliest = max(_bass_in(plan), delay + BEATS_PER_BAR * beat) - beat / 4
    times = delay + (np.asarray(lines, dtype=float) - c_in) / rate
    low = c.group_power("low", c.times)
    bar_sec = BEATS_PER_BAR * 60 / c.bpm

    def level(t: float) -> float:
        part = low[(c.times >= t) & (c.times < t + bar_sec)]
        return 10 * np.log10(part.mean() + 1e-12) if len(part) else -np.inf

    loudest = max(level(float(t)) for t in np.arange(c.times[0], c.times[-1], bar_sec))
    there = loudest - BASS_THERE_DB
    return next((float(t) for line, t in zip(lines, times)
                 if earliest <= t <= length - beat and level(float(line)) >= there), None)


def choose(plan: dict, c_track: Track) -> dict:
    """The plan as its plus version; c_track is C's head."""
    base = plan["strategy"]
    a, c = plan["a"], plan["c"]
    length = a["stop_sec"] - a["mix_start_sec"]
    if a.get("ramp"):
        beat = 60 / (a["bpm"] * a["ramp"]["rate"])
    else:
        beat = length / max(plan["overlap_beats"], 1)
    # A stem blend that already drops C in gets a chopped-up last bar and a bigger echo.
    own_drop = plan.get("stem_drop_sec")
    layers = ["break"] if own_drop is not None else list(LAYERS[base])
    if own_drop is not None:
        throw = plan["stem_throw"]
        plan = plan | {"stem_throw": throw | {"level": round(throw["level"] * BIGGER_LEVEL, 3)}}
    drop = own_drop if own_drop is not None else _drop(plan, c_track, length, beat) if "drop" in layers else None
    if drop is None and "drop" in layers:
        layers.remove("drop")
    # A drop (tape stop, beat roll, riser) ends A before the plan's stop, which is beats into C.
    effect = a.get("effect") or {}
    end = length
    if base in DROPS:
        run = (effect["run_sec"] if base == "chop_drop" else effect["brake_sec"] if base == "tape_stop" else effect["rise_sec"] if base == "noise_riser"
               else sum(beats * times for beats, times in effect["pattern"]) * effect["beat_sec"])
        end = effect["cut_sec"] + run - a["mix_start_sec"]
    name = plus_name(base)
    if "bigger" in layers:
        ring = effect | {"level": round(effect["level"] * BIGGER_LEVEL, 3)}
        if ring["kind"] == "reverb":
            ring["decay_sec"] = round(ring["decay_sec"] * BIGGER_DECAY, 2)
        elif ring["kind"] == "chop":
            ring |= {"octaves": 2, "pattern": CHOP_PLUS}
        else:
            ring["feedback"] = round(min(ring["feedback"] + 0.03, 0.95), 3)
        if drop is not None:
            ring.pop("open_sec", None)  # C is held back until the drop instead
        plan = plan | {"a": a | {"effect": ring}}
    return plan | {"strategy": name, "strategy_name": Strategy(name).label,
                   "plus": {"layers": layers, "drop_sec": round(float(end if drop is None else drop), 4),
                            "end_sec": round(float(min(end, length)), 4), "beat_sec": round(float(beat), 6)}}


def shape(plan: dict) -> dict:
    """A blend or hold without plus, with a filter on A once C's bass is in."""
    if plan["strategy"] not in BLENDS + HOLDS or "stem_drop_sec" in plan:
        return plan
    a = plan["a"]
    length = a["stop_sec"] - a["mix_start_sec"]
    beat = 60 / (a["bpm"] * a["ramp"]["rate"]) if a.get("ramp") else length / max(plan["overlap_beats"], 1)
    begin = max(0.0, min(_bass_in(plan), length - BEATS_PER_BAR * beat))
    return plan | {"plus": {"layers": ["swap_sweep"], "drop_sec": round(float(begin), 4),
                            "end_sec": round(float(length), 4), "beat_sec": round(float(beat), 6)}}


def apply(a: np.ndarray, c: np.ndarray, sr: int, plan: dict) -> tuple[np.ndarray, np.ndarray]:
    """A (the whole of it, up to stop_sec) and C's output with the plan's plus layer."""
    plus = plan.get("plus")
    if not plus:
        return a, c
    layers, beat = plus["layers"], plus["beat_sec"]
    start = int(round(plan["a"]["mix_start_sec"] * sr))
    stop = len(a)
    drop = min(start + int(round(plus["drop_sec"] * sr)), stop)
    end = min(start + int(round(plus["end_sec"] * sr)), stop)
    a = a.copy()

    if "roll" in layers:
        n = min(int(round(BEATS_PER_BAR * beat * sr)), end - start)
        roll = beat_roll(a, sr, end - n, {"beat_sec": n / sr / BEATS_PER_BAR, "pattern": ROLL})[:n]
        noise = plan["a"]["effect"]
        cut = int(round(noise["cut_sec"] * sr))
        a[end - n:end] = roll + riser(a, sr, cut, noise)[end - n - cut:end - cut]
    if "swap_sweep" in layers and stop > drop:
        position = np.linspace(0, 1, stop - drop) * BASE_SWEEP_TO
        a[drop:] = sweep(a[drop:], sr, position, "high", BASE_RESONANCE)
    if "break" in layers:
        c = _break(a, c, sr, plan, start, drop, beat)
    if "sweep" in layers and drop > start:
        # Rising to the drop, then held there while A fades on its own curves.
        position = np.full(stop - start, SWEEP_TO)
        position[:drop - start] = np.linspace(0, 1, drop - start) ** 0.8 * SWEEP_TO
        a[start:] = sweep(a[start:], sr, position, "high", RESONANCE)
    if "tail_sweep" in layers:
        position = np.linspace(0, 1, stop - start) * TAIL_SWEEP_TO
        a[start:] = sweep(a[start:], sr, position, "high", RESONANCE)
    if "stutter" in layers:
        _stutter(a[:end], sr, start, beat)
    if "riser" in layers:
        # Up to the drop of a blend or hold, else to where A ends.
        peak = drop
        rise = min(int(round(RISER_BEATS * beat * sr)), peak - start)
        if rise > sr // 2:
            noise = riser(a, sr, peak - rise, {"rise_sec": rise / sr, "beat_sec": beat, "level": RISER_LEVEL})
            noise = noise[:stop - (peak - rise)]
            _fade_out(noise, sr)
            a[peak - rise:peak - rise + len(noise)] += noise

    if "drop" in layers:
        # C's output starts delay_sec after A's mix start.
        at = drop - start - int(round(plan["c"].get("delay_sec", 0.0) * sr))
        join = int(DROP_JOIN_SEC * sr)
        if join < at <= len(c) - join:
            held = sweep(c[:at + join], sr, np.full(at + join, C_HELD_BACK), "high", RESONANCE)
            fade = np.linspace(0, 1, 2 * join)[:, None]
            c = c.copy()
            c[:at - join] = held[:at - join]
            c[at - join:at + join] = held[at - join:] * (1 - fade) + c[at - join:at + join] * fade
        n = int(round(GAP_BEATS * beat * sr))
        _cut(a, sr, drop - n, drop)
        if at - n > join:
            c = c.copy()
            _cut(c, sr, at - n, at)
    return a, c


def _break(a: np.ndarray, c: np.ndarray, sr: int, plan: dict, start: int, drop: int, beat: float) -> np.ndarray:
    """Put A and C's last bar before the drop, chopped up, into a; returns C without it."""
    n = min(int(round(BREAK_BEATS * beat * sr)), drop - start)
    at = drop - n - start - int(round(plan["c"].get("delay_sec", 0.0) * sr))  # in C's output
    both = a[drop - n:drop].copy()
    lo, hi = max(at, 0), min(at + n, len(c))
    both[lo - at:hi - at] += c[lo:hi]
    a[drop - n:drop] = chop(both, sr, 0, {"run_sec": n / sr, "beat_sec": n / sr / BREAK_BEATS, "pattern": BREAK,
                                          "octaves": 2, "level": BREAK_RISER_LEVEL})[:n]
    c = c.copy()
    _cut(c, sr, lo, hi)
    return c


def _cut(x: np.ndarray, sr: int, start: int, end: int) -> None:
    """Silence x from start to end, with short edges inside it."""
    start, end = max(start, 0), min(end, len(x))
    edge = min(int(EDGE_SEC * sr), (end - start) // 2)
    if edge <= 0:
        return
    gain = np.zeros(end - start)
    gain[:edge] = np.linspace(1, 0, edge)
    gain[-edge:] = np.linspace(0, 1, edge)
    x[start:end] *= gain[:, None]


def _stutter(a: np.ndarray, sr: int, start: int, beat: float) -> None:
    """Chop A's last bar into ever shorter pieces, on the beat."""
    gain = np.ones(len(a))
    pos = len(a) - int(round(sum(beats for beats, _ in STUTTER) * beat * sr))
    if pos < start:
        return
    edge = int(EDGE_SEC * sr)
    for beats, step in STUTTER:
        for _ in range(int(beats / step)):
            size = int(round(step * beat * sr))
            open_ = int(size * STUTTER_OPEN)
            gate = np.zeros(size)
            gate[:open_] = 1
            gate[:edge] *= np.linspace(0, 1, edge)
            gate[open_ - edge:open_] *= np.linspace(1, 0, edge)
            end = min(pos + size, len(a))
            gain[pos:end] = gate[:end - pos]
            pos = end
    a[:] *= gain[:, None]


def _fade_out(x: np.ndarray, sr: int) -> None:
    n = min(int(0.02 * sr), len(x))
    x[len(x) - n:] *= np.linspace(1, 0, n)[:, None]
