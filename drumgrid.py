"""The beat of a song whose whole mix does not show it for certain, read from its
drum stem: the same grid fitting, with the same demands (analysis.fit_grid), on the
drums alone, and the steady run of its kicks (swap.py) has to agree."""
import numpy as np
from scipy import signal

from analysis import SPECTRAL_MAP_SR, beat_profile, fit_grid, track_beats
from mixer import MAX_BEAT_LAG_SEC
from render import RENDER_SR as SR
import swap

# The kicks' own tempo may differ this much from the fitted one.
TEMPO_APART = 0.005
# Over the drums' segment the kicks must be heard at least this many seconds.
QUIET_DB = -50.0


def _drums(m: dict, stems) -> np.ndarray | None:
    """Mono drums over the map's segment, at the analysis's sample rate."""
    offset = float(m.get("segment_offset_sec", 0.0))
    seconds = float(m["times"][-1]) + float(m["hop_sec"])
    seconds = min(seconds, stems.end_sec - offset)
    if offset < stems.start_sec - 0.05 or seconds <= 0:
        return None
    x = stems.at("drums", offset, int(seconds * SR)).mean(axis=1)
    if 10 * np.log10(np.mean(x ** 2) + 1e-12) < QUIET_DB:
        return None
    if SR != SPECTRAL_MAP_SR:
        x = signal.resample_poly(x, SPECTRAL_MAP_SR, SR)
    return x.astype(np.float32)


def _from_drums(m: dict, stems, drums: np.ndarray, edge: str) -> dict | None:
    """The map with the grid of its drums, or None where that is not certain either."""
    bpm, beats = track_beats(drums)
    bpm, beats, _, trusted = fit_grid(drums, SPECTRAL_MAP_SR, bpm, beats)
    if not trusted:
        return None
    period, offset = 60 / bpm, float(m.get("segment_offset_sec", 0.0))
    found = swap._grids(stems, offset, len(drums) / SPECTRAL_MAP_SR, bpm, "kick")
    if not found:
        return None
    # The run that the mix is made on: A's last, C's first.
    first, step, count = found[-1] if edge == "tail" else found[0]
    if abs(step / period - 1) > TEMPO_APART:
        return None
    k = np.arange(count)
    off = (first + k * step - offset - beats[0] + period / 2) % period - period / 2
    if np.median(np.abs(off)) > MAX_BEAT_LAG_SEC:
        return None
    return m | {"bpm": round(float(bpm), 2), "beats": [round(float(b), 4) for b in beats], "grid_trusted": True,
                "beat_profile": beat_profile(drums, SPECTRAL_MAP_SR, bpm, beats), "downbeat_sec": None,
                "downbeat_confidence": 0.0}


def patched(map_a: dict, map_c: dict, stems_a, stems_c) -> tuple[dict, dict] | None:
    """Both maps with certain grids, those that had none taking theirs from the
    drums; None where that cannot be done. Their attacks (beat_profile, compared
    before mixing to the beat) are then both of the drums alone."""
    drums_a, drums_c = _drums(map_a, stems_a), _drums(map_c, stems_c)
    if drums_a is None or drums_c is None:
        return None
    out = []
    for m, stems, drums, edge in ((map_a, stems_a, drums_a, "tail"), (map_c, stems_c, drums_c, "head")):
        if m.get("grid_trusted", True):
            m = m | {"beat_profile": beat_profile(drums, SPECTRAL_MAP_SR, m["bpm"], np.asarray(m["beats"]))}
        else:
            m = _from_drums(m, stems, drums, edge)
        if m is None:
            return None
        out.append(m)
    return out[0], out[1]
