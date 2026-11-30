"""Named mixing strategies, and the detection of what they need at the edge of a
song: a steady groove (kick or bassline) or a pad (sound without drums)."""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

PERC_LAG_FRAMES = 2
PERC_FLOOR_DB = 75.0  # deep, so drums that fade out still count as drums
PERC_PERCENTILE = 95
PERC_WINDOW_SEC = 1.0
PAD_MAX_FLUX_DB = 4.2
PAD_OUTLIER_FLUX_DB = 6.0
PAD_MIN_SEC = 4.0
PAD_MAX_PERIODICITY = 0.35
PAD_SILENCE_DB = 30.0

GROOVE_BEATS = 24
GROOVE_FADE_DB = 6.0
GROOVE_MIN_BEATS = 12
GROOVE_LOCAL_BEATS = 8
GROOVE_LOCAL_COVERAGE = 0.6
HIT_WINDOW_SEC = 0.06
KICK_MIN_COVERAGE = 0.7
MAX_RESIDUAL_SEC = 0.015
KICK_MODULATION_DB = 12.0
MIN_PRONOUNCED = 0.45
BASS_LOOP_BEATS = 8
FOLD_BINS = 64
FOLD_PERIODS = np.linspace(0.996, 1.004, 33)
MIN_PEAK = 1.9
MAX_SECOND_PEAK = 0.85
PEAK_BINS = 8
# A snare hits every second beat, so its attacks are laid over two beats.
SNARE_FOLD_BINS = 128
SNARE_MIN_PEAK = 2.5
SNARE_MAX_SECOND_PEAK = 0.6
SNARE_MAX_DRIFT_SEC = 0.012
LOW_BANDS = ("sub", "bass")


class Strategy(StrEnum):
    """How a transition is mixed. The values are part of the API."""
    CROSSFADE = "crossfade"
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

    @property
    def label(self) -> str:
        return self.value.replace("_", " ").title()


@dataclass
class Groove:
    """A straight line through the beats: beat k is at start + k * period."""
    start: float
    period: float
    beats: int
    kind: str | None  # kick, bass, or None when neither is pronounced
    residual: float

    def at(self, k: float) -> float:
        return self.start + k * self.period

    @property
    def bpm(self) -> float:
        return 60 / self.period


def _flux(track) -> np.ndarray:
    """Per frame, how fast the bands rise (dB over two frames, mean of bands):
    high on drum hits, near zero on pads, regardless of loudness."""
    level = 10 * np.log10(track.power + 1e-12)
    level = np.maximum(level, level.max() - PERC_FLOOR_DB)
    rise = np.zeros_like(level)
    rise[:, PERC_LAG_FRAMES:] = np.maximum(0, level[:, PERC_LAG_FRAMES:] - level[:, :-PERC_LAG_FRAMES])
    return rise.mean(axis=0)


def _windows(track) -> tuple[int, np.ndarray, np.ndarray]:
    n = max(1, int(round(PERC_WINDOW_SEC / track.hop)))
    count = len(track.times) // n
    flux = _flux(track)[:count * n].reshape(count, n)
    power = (10 ** (track.rms_db[:count * n] / 10)).reshape(count, n)
    loud = 10 * np.log10(power.mean(axis=1) + 1e-12)
    hit = np.percentile(flux, PERC_PERCENTILE, axis=1)
    sound = loud > loud.max() - PAD_SILENCE_DB
    calm = hit < PAD_MAX_FLUX_DB
    # One slightly busier second between two calm ones is still the same pad.
    calm[1:-1] |= (hit[1:-1] < PAD_OUTLIER_FLUX_DB) & calm[:-2] & calm[2:]
    return n, calm & sound, sound


def pad_at_end(track) -> tuple[float, float] | None:
    """(start, end) of the pad the track ends with, if it is long enough."""
    n, pad, sound = _windows(track)
    if not sound.any():
        return None
    last = int(np.nonzero(sound)[0][-1])
    first = last
    while first >= 0 and pad[first]:
        first -= 1
    return _long_enough(track, (first + 1) * n, (last + 1) * n)


def pad_at_start(track) -> tuple[float, float] | None:
    """(start, end) of the pad the track starts with, if it is long enough."""
    n, pad, sound = _windows(track)
    if not sound.any():
        return None
    first = int(np.nonzero(sound)[0][0])
    end = first if pad[first] else first + 1  # the first second may hold the attack of the pad
    while end < len(pad) and pad[end]:
        end += 1
    return _long_enough(track, first * n, end * n)


def _long_enough(track, i0: int, i1: int) -> tuple[float, float] | None:
    t0, t1 = track.times[0] + i0 * track.hop, track.times[0] + i1 * track.hop
    if t1 - t0 < PAD_MIN_SEC or _periodicity(track, i0, i1) > PAD_MAX_PERIODICITY:
        return None
    return float(t0), float(t1)


def _periodicity(track, i0: int, i1: int) -> float:
    """How strongly the flux repeats on the beat (0..1): high even for dense or
    quiet drums, low for a pad."""
    flux = _flux(track)[i0:i1]
    flux = flux - flux.mean()
    if track.bpm <= 0:
        return 0.0
    beat = 60 / track.bpm / track.hop
    lags = [int(round(beat * m)) + d for m in (0.5, 1, 2) for d in (-1, 0, 1)]
    energy = float((flux ** 2).sum()) + 1e-9
    return max((float((flux[:-n] * flux[n:]).sum()) / energy for n in lags if len(flux) > 2 * n), default=0.0)


def fade_start(track) -> float:
    """Where the track last is near its full level (before a fade-out)."""
    n = max(1, int(round(PERC_WINDOW_SEC / track.hop)))
    power = np.convolve(10 ** (track.rms_db / 10), np.ones(n) / n, mode="same")
    level = 10 * np.log10(power + 1e-12)
    return float(track.times[np.nonzero(level >= np.percentile(level, 90) - GROOVE_FADE_DB)[0][-1]])


def drumminess(track, t0: float, t1: float) -> float:
    """Median of the per-second drum hits (see _flux) between two times."""
    n = max(1, int(round(PERC_WINDOW_SEC / track.hop)))
    flux = _flux(track)[int(track.index(t0)):int(track.index(t1))]
    count = max(1, len(flux) // n)
    return float(np.median([np.percentile(w, PERC_PERCENTILE) for w in np.array_split(flux, count)]))


def _hits(track, beats: np.ndarray) -> np.ndarray:
    """For each beat the nearest kick onset, NaN where there is none."""
    if not len(track.low_onsets):
        return np.full(len(beats), np.nan)
    nearest = track.low_onsets[np.abs(track.low_onsets[None, :] - beats[:, None]).argmin(axis=1)]
    return np.where(np.abs(nearest - beats) <= HIT_WINDOW_SEC, nearest, np.nan)


def _local_coverage(hit: np.ndarray, forward: bool) -> np.ndarray:
    n = len(hit)
    spans = [(i, min(n, i + GROOVE_LOCAL_BEATS)) if forward else (max(0, i + 1 - GROOVE_LOCAL_BEATS), i + 1)
             for i in range(n)]
    return np.array([hit[a:b].sum() / GROOVE_LOCAL_BEATS for a, b in spans])


def _fit(beats: np.ndarray, anchors: np.ndarray, period: float) -> tuple[float, float, float]:
    """(start, period, residual) of the line through the anchors that exist."""
    ok = ~np.isnan(anchors)
    k = np.round((beats - beats[0]) / period)[ok]
    step, start = np.polyfit(k, anchors[ok], 1)
    off = anchors[ok] - (start + k * step)
    keep = np.abs(off) <= max(2 * np.median(np.abs(off)), 0.005)
    if keep.sum() >= 4:
        step, start = np.polyfit(k[keep], anchors[ok][keep], 1)
        off = anchors[ok][keep] - (start + k[keep] * step)
    return float(start), float(step), float(np.sqrt(np.mean(off ** 2)))


def _fold(t: np.ndarray, rise: np.ndarray, period: float, bins: int) -> np.ndarray:
    """The attacks of the window laid over one period, smoothed, 1.0 on average."""
    hist = np.bincount((t % period / period * bins).astype(int) % bins, rise, minlength=bins)
    hist = (np.roll(hist, 1) + hist + np.roll(hist, -1)) / 3
    return hist / (hist.mean() + 1e-12)


def _place(rise: np.ndarray, hop: float, start: float, period: float, span: float, bins: int,
           min_peak: float, max_second: float) -> tuple[float, float] | None:
    """(start, period) moved so that the period's start sits on the hits of the
    `span` seconds from `start`, or None when the hits do not clearly favour one
    place in the period."""
    t = np.arange(len(rise)) * hop - start + period / 2
    inside = (t >= 0) & (t < span)
    t, rise = t[inside], rise[inside]
    if not rise.sum():
        return None
    step = period * max(FOLD_PERIODS, key=lambda f: _fold(t, rise, period * f, bins).max())
    fold = _fold(t, rise, step, bins)
    k = int(fold.argmax())
    away = np.abs((np.arange(bins) - k + bins // 2) % bins - bins // 2)
    if fold[k] < min_peak or fold[away > PEAK_BINS].max() > max_second * fold[k]:
        return None
    near = np.arange(-2, 3)
    weight = fold[(k + near) % bins]
    phase = (k + 0.5 + float((near * weight).sum() / weight.sum())) / bins
    return start + ((phase - 0.5 * period / step + 0.5) % 1.0 - 0.5) * step, step


def _low_level(track, t: np.ndarray) -> np.ndarray:
    rows = [track.bands.index(n) for n in LOW_BANDS]
    return 10 * np.log10(track.power[rows][:, track.index(t)].sum(axis=0) + 1e-12)


def _kind(track, start: float, period: float, beats: int, coverage: float) -> str | None:
    """Which of kick and bassline is more pronounced in the low end: a kick leaves
    gaps between the beats, a bassline fills them and repeats."""
    steps = 16
    level = _low_level(track, start + np.arange(beats * steps) / steps * period)
    grid = level.reshape(beats, steps)
    gap = float(np.median(grid.max(axis=1) - np.percentile(grid, 20, axis=1)))
    punch = min(1.0, gap / KICK_MODULATION_DB)
    kick = coverage * punch if coverage >= KICK_MIN_COVERAGE else 0.0

    lag = BASS_LOOP_BEATS * steps
    bass = 0.0
    if len(level) >= 2 * lag and level.std() > 0.5:
        bass = max(0.0, float(np.corrcoef(level[:-lag], level[lag:])[0, 1])) * (1 - 0.3 * punch)
    best, kind = max((kick, "kick"), (bass, "bass"))
    return kind if best >= MIN_PRONOUNCED else None


def _steady_beats(track, at_end: bool) -> tuple[float, float, int, float, float] | None:
    """(start, period, beats, kick coverage, residual) of the steady beat the track
    leaves with (at_end) or comes in with. The tempo comes from the kick hits where
    there are enough, else from the detected beats."""
    if len(track.beats) < GROOVE_MIN_BEATS or track.bpm <= 0:
        return None
    limit = fade_start(track) if at_end else np.inf
    period = 60 / track.bpm
    best = None
    for shift in (0.0, period / 2):
        beats = track.beats + shift
        beats = beats[beats <= limit]
        if len(beats) < GROOVE_MIN_BEATS:
            continue
        hits = _hits(track, beats)
        local = _local_coverage(~np.isnan(hits), forward=not at_end)
        inside = np.nonzero((local >= GROOVE_LOCAL_COVERAGE) & ~np.isnan(hits))[0]
        if len(inside) and (best is None or len(inside) > best[0]):
            best = (len(inside), beats, hits, inside)

    if best is not None:
        _, beats, hits, inside = best
        i1 = int(inside[-1]) + 1 if at_end else min(len(beats), int(inside[0]) + GROOVE_BEATS)
        i0 = max(0, i1 - GROOVE_BEATS) if at_end else int(inside[0])
    else:
        beats = track.beats[track.beats <= limit]
        hits = np.full(len(beats), np.nan)
        i0, i1 = (max(0, len(beats) - GROOVE_BEATS), len(beats)) if at_end else (0, min(len(beats), GROOVE_BEATS))
    beats, hits = beats[i0:i1], hits[i0:i1]
    if len(beats) < GROOVE_MIN_BEATS:
        return None

    coverage = float((~np.isnan(hits)).mean())
    start, step, residual = _fit(beats, hits if coverage >= GROOVE_LOCAL_COVERAGE else beats, period)
    if residual > MAX_RESIDUAL_SEC or abs(step / period - 1) > 0.03:
        return None
    count = int(round((beats[-1] - start) / step)) + 1
    return start, step, count, coverage, residual


def find_groove(track, at_end: bool, attack: dict) -> Groove | None:
    """The steady beat at an edge of the track, its beats on the low-end attacks."""
    steady = _steady_beats(track, at_end)
    if steady is None:
        return None
    start, step, count, coverage, residual = steady
    placed = _place(attack["low"], attack["hop_sec"], start, step, count * step, FOLD_BINS,
                    MIN_PEAK, MAX_SECOND_PEAK)
    if placed is None:
        return None
    start, step = placed
    return Groove(start, step, count, _kind(track, start, step, count, coverage), residual)


def find_snare(track, at_end: bool, attack: dict) -> Groove | None:
    """The steady beat at an edge of the track where a snare clearly hits every
    second beat; beat 0, 2, 4.. are the snares."""
    steady = _steady_beats(track, at_end)
    if steady is None:
        return None
    start, step, count, _, residual = steady
    placed = _place(attack["snare"], attack["hop_sec"], start, 2 * step, count * step, SNARE_FOLD_BINS,
                    SNARE_MIN_PEAK, SNARE_MAX_SECOND_PEAK)
    if placed is None or _drift(attack["snare"], attack["hop_sec"], *placed, count // 2) > SNARE_MAX_DRIFT_SEC:
        return None
    return Groove(placed[0], placed[1] / 2, count, "snare", residual)


def _drift(rise: np.ndarray, hop: float, start: float, period: float, hits: int) -> float:
    """How far the hits of the first and of the second half of the groove are from
    the straight grid through all of it."""
    t = np.arange(len(rise)) * hop - start + period / 2
    worst = 0.0
    for h0, h1 in ((0, hits // 2), (hits // 2, hits)):
        inside = (t >= h0 * period) & (t < h1 * period)
        if not rise[inside].sum():
            return np.inf
        fold = _fold(t[inside], rise[inside], period, SNARE_FOLD_BINS * 2)
        off = ((int(fold.argmax()) + 0.5) / len(fold) - 0.5) * period
        worst = max(worst, abs(off))
    return worst
