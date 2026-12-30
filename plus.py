"""The "plus" versions of the mixes: the same plan with one more, more radical
layer. choose() turns a plan into its plus version and apply() plays the layer
on the finished A and C of render.mix_audio. A plan of one has strategy
"<base>_plus" and "plus": {"layers", "drop_sec", "end_sec", "beat_sec"}, times in seconds
from A's mix start.

Every layer starts from the untouched sound at A's mix start and has ended
before the clip goes back to C's own file, so the clip still joins both songs."""

import numpy as np

from effects import SWEEP_EASE, beat_roll, riser, sweep
from mixer import BEATS_PER_BAR, Strategy, Track, allows, plus_name

# A's low end goes once C's bass is in: the first time the plan has it this far.
BASS_IN_DB = -3.0
# How far A's sweep goes, and how much it rings at its cutoff.
SWEEP_TO = 0.95
TAIL_SWEEP_TO = 0.95
RESONANCE = 5.0
# The sweep is at its strongest this far to the drop, so it is heard before A is gone.
SWEEP_FULL_AT = 0.75
# Filter Sweep Plus swings from side to side twice as fast, and all the way.
PAN_PLUS_BEATS, PAN_PLUS_DEPTH = 1.0, 1.0
RISER_LEVEL = 0.7
RISER_BEATS = 16
# The sweep of a blend or hold without plus: A's low end goes once C's bass is in.
BASE_SWEEP_TO = 0.75
BASE_RESONANCE = 3.0
# A plus ring-out lasts longer; it is not louder (see render.hold_level).
BIGGER_LEVEL = 1.0
BIGGER_DECAY = 1.3
# The plus chop drop: more, shorter and higher pieces.
CHOP_PLUS = [[1, 2], [0.5, 4], [0.25, 8], [0.125, 8], [0.0625, 16]]
ROLL = [[1, 1], [0.5, 2], [0.25, 4], [0.125, 8]]  # one bar
# Stutter: over the last bar, eighths for two beats, then sixteenths.
STUTTER = ((2, 0.5), (2, 0.25))
STUTTER_OPEN = 0.55
EDGE_SEC = 0.005

BLENDS = ("beat_match", "stem_blend", "extended_stem_blend", "tempo_ramp")
DROPS = ("tape_stop", "beat_roll", "noise_riser", "chop_drop", "cut", "backspin")
HOLDS = ("kick_hold", "bass_hold", "snare_hold", "pad_hold", "pad_blend")
LAYERS = {
    **{s: ("sweep_out",) for s in BLENDS + HOLDS},
    **{s: ("bigger", "riser") for s in ("echo_out", "big_echo_out", "reverb_out", "big_reverb_out")},
    "filter_sweep": ("sweep", "stutter"),
    "tape_stop": ("sweep", "stutter", "riser"),
    "beat_roll": ("riser", "tail_sweep"),
    "noise_riser": ("roll",),
    "mashup": ("riser",),
    "kick_swap": ("riser",),
    "bass_swap": ("riser",),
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


def choose(plan: dict) -> dict:
    """The plan as its plus version."""
    base = plan["strategy"]
    a, c = plan["a"], plan["c"]
    length = a["stop_sec"] - a["mix_start_sec"]
    if plan.get("swap"):
        beat = plan["swap"]["beat_sec"]
    elif a.get("ramp"):
        beat = 60 / (a["bpm"] * a["ramp"]["rate"])
    else:
        beat = length / max(plan["overlap_beats"], 1)
    # A blend that drops C in by itself gets noise rising to the drop and a bigger echo.
    own_drop = plan.get("stem_drop_sec")
    layers = ["riser"] if own_drop is not None else list(LAYERS[base])
    if own_drop is not None:
        throw = plan["stem_throw"]
        plan = plan | {"stem_throw": throw | {"level": round(throw["level"] * BIGGER_LEVEL, 3)}}
    # A drop (tape stop, beat roll, riser) ends A before the plan's stop, which is beats into C.
    effect = a.get("effect") or {}
    end = length
    if base in DROPS:
        run = (effect["run_sec"] if base == "chop_drop" else effect["brake_sec"] if base == "tape_stop" else effect["rise_sec"] if base == "noise_riser"
               else sum(beats * times for beats, times in effect["pattern"]) * effect["beat_sec"])
        end = effect["cut_sec"] + run - a["mix_start_sec"]
    peak = end
    if own_drop is not None:
        peak = own_drop
    elif "sweep_out" in layers:
        peak = _sweep_from(plan, length, beat)
    name = plus_name(base)
    if "bigger" in layers:
        ring = effect | {"level": round(effect["level"] * BIGGER_LEVEL, 3)}
        if ring["kind"] == "reverb":
            ring["decay_sec"] = round(ring["decay_sec"] * BIGGER_DECAY, 2)
        elif ring["kind"] == "chop":
            ring |= {"octaves": 2, "pattern": CHOP_PLUS}
        else:
            ring["feedback"] = round(min(ring["feedback"] + 0.03, 0.95), 3)
        plan = plan | {"a": a | {"effect": ring}}
    if base == "filter_sweep":  # the plus sweep does the ringing: two of them on top of each other boomed
        plan = plan | {"a": plan["a"] | {"effect": plan["a"]["effect"] | {"ring": 0.0, "pan_beats": PAN_PLUS_BEATS, "pan_depth": PAN_PLUS_DEPTH}}}
    return plan | {"strategy": name, "strategy_name": Strategy(name).label,
                   "plus": {"layers": layers, "drop_sec": round(float(peak), 4),
                            "end_sec": round(float(min(end, length)), 4), "beat_sec": round(float(beat), 6)}}


def _sweep_from(plan: dict, length: float, beat: float) -> float:
    """Where A's low end may go: once C's bass is in, and at the latest for the last bar."""
    return max(0.0, min(_bass_in(plan), length - BEATS_PER_BAR * beat))


def shape(plan: dict) -> dict:
    """A blend or hold without plus, with a filter on A once C's bass is in."""
    if plan["strategy"] not in BLENDS + HOLDS or "stem_drop_sec" in plan:
        return plan
    a = plan["a"]
    length = a["stop_sec"] - a["mix_start_sec"]
    beat = 60 / (a["bpm"] * a["ramp"]["rate"]) if a.get("ramp") else length / max(plan["overlap_beats"], 1)
    begin = _sweep_from(plan, length, beat)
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
    for layer, to, ring in (("swap_sweep", BASE_SWEEP_TO, BASE_RESONANCE), ("sweep_out", SWEEP_TO, RESONANCE)):
        if layer in layers and stop > drop:
            position = np.linspace(0, 1, stop - drop) * to
            a[drop:] = sweep(a[drop:], sr, position, "high", ring)
    if "sweep" in layers and drop > start:
        # Rising to the drop, then held there while A fades on its own curves.
        position = np.full(stop - start, SWEEP_TO)
        position[:drop - start] = np.clip(np.linspace(0, 1 / SWEEP_FULL_AT, drop - start), 0, 1) ** SWEEP_EASE * SWEEP_TO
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

    return a, c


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
