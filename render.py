"""Render a mix plan (see mixer.plan_mix and strategies.plan_transition): A, held
or ending in an effect where the plan says so, crossfaded into C on three bands
per the plan's automation, with C's speed following the plan's tempo curve
(time-stretched with rubberband, or resampled vinyl-style). A plan with
stem_automation, given the songs' stems (stems.py), crossfades the stems
instead: vocals, drums, bass and the rest each on their own curve."""

import argparse
import io
import json
import math
import os
import shutil
import subprocess
import sys

import numpy as np
import pyrubberband as pyrb
import soundfile as sf
from scipy import ndimage, signal

from dsp import HIGH_CUTOFF_HZ, LOW_CUTOFF_HZ, RATE_EPSILON, fit_length, lr_lowpass, pad_or_trim, ramp_time, rms
from effects import end_with_effect, reverb_send, sweep
from holds import held_a
import swap
import plus

FFMPEG_PATH = os.environ.get("FFMPEG_PATH", "ffmpeg")
RENDER_SR = 44100
OPUS_SR = 48000
OUTPUT_FORMATS = ("opus", "wav")
MUTE_DB = -60.0
PEAK_TARGET_DBFS = -0.3
OPUS_CEILING_DB = -3.5
LIMITER_WINDOW_SEC = 0.02
RAMP_SUBSEGMENTS = 8
JOIN_SEC = 0.02
ORIGINAL_TAIL_SEC = 0.25
# A's tempo ramp: stretched from this much before it (so the stretch is settled
# when it starts), on a time map with this many points, this much past A's stop.
RAMP_PRE_SEC = 0.5
RAMP_MAP_POINTS = 64
RAMP_MARGIN_SEC = 0.5
# With stems: the song itself becomes the sum of its stems (and back) over this long.
STEM_JOIN_SEC = 0.05
# A's bars played again (a.loop) join the music around them over this long.
LOOP_JOIN_SEC = 0.01
STEMS = ("vocals", "drums", "bass", "other")
BANDS = ("low", "mid", "high")


def check_rubberband() -> None:
    """Raise if the `rubberband` CLI (required by pyrubberband) isn't on PATH."""
    if shutil.which("rubberband") is None:
        raise RuntimeError(
            "rubberband CLI not found on PATH. Install it (e.g. "
            "`sudo apt install rubberband-cli`) or render with keylock=False."
        )


def _to_stereo(x: np.ndarray) -> np.ndarray:
    if x.shape[1] == 1:
        return np.repeat(x, 2, axis=1)
    return x[:, :2]


def _resample(x: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    if sr == target_sr:
        return x
    g = math.gcd(sr, target_sr)
    return signal.resample_poly(x, target_sr // g, sr // g, axis=0)


def _decode_with_ffmpeg(path: str) -> tuple[np.ndarray, int]:
    try:
        result = subprocess.run(
            [FFMPEG_PATH, "-v", "error", "-i", path, "-vn", "-f", "wav", "-acodec", "pcm_f32le", "-"],
            capture_output=True, check=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"cannot decode {path!r}: ffmpeg not found on PATH") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"ffmpeg failed to decode {path!r}: {exc.stderr.decode(errors='replace')}") from exc
    return sf.read(io.BytesIO(result.stdout), dtype="float64", always_2d=True)


def load_audio(path: str, target_sr: int = RENDER_SR) -> np.ndarray:
    """Stereo float64 audio at `target_sr`, mono upmixed and resampled as needed."""
    try:
        data, sr = sf.read(path, dtype="float64", always_2d=True)
    except (sf.LibsndfileError, RuntimeError):
        data, sr = _decode_with_ffmpeg(path)
    return _resample(_to_stereo(data), sr, target_sr)


def split_bands(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Low (<250Hz) / mid (250-2000Hz) / high (>2000Hz), summing back to `x`."""
    low = lr_lowpass(x, LOW_CUTOFF_HZ, sr)
    above_low = x - low
    mid = lr_lowpass(above_low, HIGH_CUTOFF_HZ, sr)
    high = above_low - mid
    return low, mid, high


def _db_to_gain(db: np.ndarray) -> np.ndarray:
    return np.where(db <= MUTE_DB, 0.0, 10 ** (db / 20))


def _band_gain(points: list[dict], db_key: str, sr: int, n_samples: int, t0: float, left: float | None = None) -> np.ndarray:
    times = np.array([p["t"] for p in points], dtype=float)
    dbs = np.array([p[db_key] for p in points], dtype=float)
    sample_t = t0 + np.arange(n_samples) / sr
    kwargs = {} if left is None else {"left": left}
    return _db_to_gain(np.interp(sample_t, times, dbs, **kwargs))


def _shaped(x: np.ndarray, automation: dict, db_key: str, sr: int, t0: float, left: float | None = None) -> np.ndarray:
    low, mid, high = split_bands(x, sr)
    bands = {"low": low, "mid": mid, "high": high}
    out = np.zeros_like(x)
    for band in BANDS:
        gain = _band_gain(automation[band], db_key, sr, len(x), t0, left)
        out += bands[band] * gain[:, None]
    return out


def _rate_segments(tempo: list[dict], c_duration: float) -> list[tuple[float, float, float, float]]:
    """(c_start, c_end, rate_start, rate_end) pieces from `tempo`, extended with
    a final rate=1.0 piece from the last tempo point to the end of the source."""
    pts = sorted(tempo, key=lambda p: p["c_time"])
    segments = [(p0["c_time"], p1["c_time"], p0["rate"], p1["rate"]) for p0, p1 in zip(pts, pts[1:])]
    last_t = pts[-1]["c_time"]
    if last_t < c_duration:
        segments.append((last_t, c_duration, 1.0, 1.0))
    return segments


def _expand_ramp_segments(segments: list[tuple[float, float, float, float]]) -> list[tuple[float, float, float]]:
    """Split into (c_start, c_end, rate) pieces, subdividing non-constant (ramp)
    segments into near-constant sub-pieces so each can be time-stretched at a
    single ratio."""
    expanded = []
    for c0, c1, r0, r1 in segments:
        if abs(r1 - r0) < RATE_EPSILON or c1 <= c0:
            expanded.append((c0, c1, (r0 + r1) / 2))
            continue
        edges = np.linspace(c0, c1, RAMP_SUBSEGMENTS + 1)
        for a0, a1 in zip(edges, edges[1:]):
            ra = r0 + (r1 - r0) * (a0 - c0) / (c1 - c0)
            rb = r0 + (r1 - r0) * (a1 - c0) / (c1 - c0)
            expanded.append((float(a0), float(a1), float((ra + rb) / 2)))
    return expanded


def _piece_frames(c0: float, c1: float, rate: float, sr: int, keylock: bool) -> int:
    if keylock or rate == 1.0:
        source = round(c1 * sr) - round(c0 * sr)
        if source <= 0 or abs(rate - 1.0) < RATE_EPSILON:
            return max(0, source)
    return max(1 if keylock else 0, round((c1 - c0) / rate * sr))


def _warp_resample(c_audio: np.ndarray, sr: int, segments: list[tuple[float, float, float]]) -> np.ndarray:
    src = np.arange(len(c_audio))
    chunks = []
    for c0, c1, rate in segments:
        n = _piece_frames(c0, c1, rate, sr, False)
        if n <= 0:
            continue
        if rate == 1.0:
            # Resume on an integer source frame even when the last tempo
            # point corresponds to a fractional sample.
            chunks.append(c_audio[round(c0 * sr):round(c1 * sr)])
            continue
        pos = c0 * sr + rate * np.arange(n)
        chunks.append(np.stack([np.interp(pos, src, c_audio[:, ch]) for ch in range(c_audio.shape[1])], axis=1))
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, c_audio.shape[1]))


def _warp_keylock(c_audio: np.ndarray, sr: int, segments: list[tuple[float, float, float]]) -> np.ndarray:
    """Pieces are stretched on their own, so their waveforms do not meet: each one
    starts JOIN_SEC early and is cross-faded into the end of the one before. The
    fade ends at the boundary, so a piece at rate 1.0 is the original from there on."""
    out = np.zeros((0, c_audio.shape[1]))
    for c0, c1, rate in segments:
        target_n = _piece_frames(c0, c1, rate, sr, True)
        s0, s1 = int(round(c0 * sr)), min(int(round(c1 * sr)), len(c_audio))
        if s1 <= s0:
            continue
        join = min(int(JOIN_SEC * sr), len(out), int(s0 / rate))
        seg = c_audio[s0 - int(round(join * rate)):s1]
        stretched = seg if abs(rate - 1.0) < RATE_EPSILON else pyrb.time_stretch(seg, sr, rate)
        piece = fit_length(stretched, join + (s1 - s0 if stretched is seg else target_n))
        if join:
            fade = np.linspace(0.0, 1.0, join)[:, None]
            out[-join:] = out[-join:] * (1 - fade) + piece[:join] * fade
        out = np.concatenate([out, piece[join:]], axis=0)
    return out


def build_c_output(c_audio: np.ndarray, sr: int, plan: dict, keylock: bool) -> np.ndarray:
    """C's audio from `start_from_sec` to end of file, warped to follow the
    plan's tempo curve. If the plan holds rate 1.0 throughout, no processing."""
    tempo = plan["tempo"]
    start_sample = int(round(plan["c"]["start_from_sec"] * sr))
    c_from_start = c_audio[start_sample:]
    if all(abs(p["rate"] - 1.0) < RATE_EPSILON for p in tempo):
        return c_from_start.copy()

    duration = len(c_from_start) / sr
    local_tempo = [{"c_time": p["c_time"] - plan["c"]["start_from_sec"], "rate": p["rate"]} for p in tempo]
    segments = _expand_ramp_segments(_rate_segments(local_tempo, duration))
    warp = _warp_keylock if keylock else _warp_resample
    return warp(c_from_start, sr, segments)


def ramped_a(a_audio: np.ndarray, sr: int, ramp: dict, stop_sec: float, keylock: bool) -> np.ndarray:
    """A on the mix's timeline up to about stop_sec: as it is up to the ramp's
    from_sec, then its tempo moving evenly to `rate` over length_sec of A's own
    time (see dsp.ramp_time), and staying there."""
    start, length, rate = ramp["from_sec"], ramp["length_sec"], ramp["rate"]
    ramp_end = float(ramp_time(start + length, start, length, rate))
    end = min(start + length + max(stop_sec + RAMP_MARGIN_SEC - ramp_end, 0.0) * rate, len(a_audio) / sr)
    pre = min(RAMP_PRE_SEC, start)
    s0, s1 = int(round((start - pre) * sr)), int(round(end * sr))
    source = a_audio[s0:s1]
    xs = np.unique(np.concatenate([np.linspace(start, min(start + length, end), RAMP_MAP_POINTS), [end]]))
    at_in = np.concatenate([[0], np.round((xs - start + pre) * sr).astype(int)])
    at_out = np.concatenate([[0], np.round((ramp_time(xs, start, length, rate) - start + pre) * sr).astype(int)])
    at_in[-1] = len(source)
    keep = np.concatenate([[True], np.diff(at_in) > 0])
    at_in, at_out = at_in[keep], at_out[keep]
    if keylock:
        # "fine" is rubberband's R3 engine, which keeps the hits in place through a long
        # slow-down. pyrubberband gives every option a value: -q again fills that.
        fine = {"rbargs": {"--fine": "-q"}} if ramp.get("fine") else {}
        warped = fit_length(pyrb.timemap_stretch(source, sr, list(zip(at_in.tolist(), at_out.tolist())), **fine),
                            at_out[-1])
    else:
        pos = np.interp(np.arange(at_out[-1]), at_out, at_in)
        warped = np.stack([np.interp(pos, np.arange(len(source)), source[:, ch]) for ch in range(source.shape[1])], axis=1)
    lead = int(round(pre * sr))
    warped = warped[lead:].copy()
    join = min(int(JOIN_SEC * sr), len(warped), len(source) - lead)
    fade = np.linspace(0.0, 1.0, join)[:, None]
    warped[:join] = source[lead:lead + join] * (1 - fade) + warped[:join] * fade
    return np.concatenate([a_audio[:s0 + lead], warped])


def looped(x: np.ndarray, sr: int, x_start_sec: float, loop: dict) -> np.ndarray:
    """x (from x_start_sec of A's file) with A's bars from loop from_sec to
    to_sec played again `repeats` times once they have played, each time joined
    over LOOP_JOIN_SEC; what follows them comes later by as much."""
    f, t = (int(round((loop[k] - x_start_sec) * sr)) for k in ("from_sec", "to_sec"))
    if not 0 <= f < t <= len(x):
        return x
    pieces, end = [x[:t]], t
    for s, e in [(f, t)] * loop["repeats"] + [(t, len(x))]:
        j = min(int(LOOP_JOIN_SEC * sr), e - s, len(x) - end)
        fade = np.linspace(0.0, 1.0, j)[:, None]
        pieces += [x[end:end + j] * (1 - fade) + x[s:s + j] * fade, x[s + j:e]]
        end = e
    return np.concatenate(pieces)


def loop_sec(plan: dict) -> float:
    """How much later A's bars played again (a.loop) make the rest of A."""
    loop = plan["a"].get("loop")
    return loop["repeats"] * (loop["to_sec"] - loop["from_sec"]) if loop else 0.0


def build_a_output(a_audio: np.ndarray, sr: int, plan: dict, keylock: bool = True) -> np.ndarray:
    """A's audio up to a.stop_sec, held (see holds.py), ending in an effect (see
    effects.py) or with its tempo ramped where the plan says so."""
    hold, effect, ramp = plan["a"].get("hold"), plan["a"].get("effect"), plan["a"].get("ramp")
    if plan["a"].get("loop"):
        a_audio = looped(a_audio, sr, 0.0, plan["a"]["loop"])
    if ramp:
        a_audio = ramped_a(a_audio, sr, ramp, plan["a"]["stop_sec"], keylock)
    if effect:
        return end_with_effect(a_audio, sr, effect, plan["a"]["mix_start_sec"], plan["a"]["stop_sec"])
    if hold:
        a_audio = held_a(a_audio, sr, hold)
    return pad_or_trim(a_audio, int(round(plan["a"]["stop_sec"] * sr)))


def _stem_gain(points: list[dict], n: int, sr: int) -> np.ndarray:
    t = np.arange(n) / sr
    return _db_to_gain(np.interp(t, [p["t"] for p in points], [p["db"] for p in points]))


def _from_stems(original: np.ndarray, parts: dict[str, np.ndarray], curves: dict, sr: int, join_at_end: bool) -> np.ndarray:
    """The stems (each as long as `original`) mixed on their gain curves (dB at
    t seconds from their start; a stem without one is left at 0 dB), joined to
    the untouched `original` at the start (or at the end, with join_at_end)."""
    n = len(original)
    out = sum(parts[name] * _stem_gain(curves[name], n, sr)[:, None] if name in curves else parts[name]
              for name in STEMS)
    join = min(int(STEM_JOIN_SEC * sr), n)
    fade = np.linspace(0.0, 1.0, join)[:, None]
    if join_at_end:
        out[n - join:] = out[n - join:] * (1 - fade) + original[n - join:] * fade
    else:
        out[:join] = original[:join] * (1 - fade) + out[:join] * fade
    return out


def _throw(a: np.ndarray, parts: dict[str, np.ndarray], throw: dict, sr: int) -> None:
    """Add to a (from A's mix start) a reverb of its voice and melodies, as they
    are from from_sec to to_sec, ringing on after them."""
    start, cut = int(round(throw["from_sec"] * sr)), min(int(round(throw["to_sec"] * sr)), len(a))
    source = sum(parts[name] for name in throw["stems"])
    if cut - start < sr // 4 or rms(source[start:cut]) < 1e-4:
        return
    effect = {"decay_sec": throw["decay_sec"], "level": throw["level"], "drastic": True,
              "pan_path": [[0.0, 0.0], [1.0, 0.0]]}
    a[start:] += reverb_send(source, sr, start, cut, effect, len(a) - start)


def _stem_plan(plan: dict, stems: dict | None) -> bool:
    """The plan crossfades stems and they are all there, covering its overlap."""
    if plan.get("swap"):
        return bool(stems and stems.get("a") and stems.get("c")) and swap.covers(plan, stems["a"], stems["c"])
    if not plan.get("stem_automation") or not stems or not stems.get("a") or not stems.get("c"):
        return False
    a, c = plan["a"], plan["c"]
    c_end = c["start_from_sec"] + (a["stop_sec"] - a["mix_start_sec"]) * c["playback_rate"]
    return (stems["a"].covers(a["mix_start_sec"], a["stop_sec"] - loop_sec(plan))
            and stems["c"].covers(c["start_from_sec"], c_end))


def _c_stems(stems, sr: int, plan: dict, keylock: bool, n: int) -> dict[str, np.ndarray]:
    """C's stems for the first n samples of C's output, at C's speed."""
    start = plan["c"]["start_from_sec"]
    if all(abs(p["rate"] - 1.0) < RATE_EPSILON for p in plan["tempo"]):
        return {name: stems.at(name, start, n) for name in STEMS}
    out = {}
    for name in STEMS:
        whole = stems.at(name, 0.0, int(round(stems.end_sec * sr)))
        out[name] = pad_or_trim(build_c_output(whole, sr, plan, keylock), n)
    return out


C_CLIP_MARGIN_SEC = 10.0
# A transition is no louder than the songs: than this percentile of their blocks
# of this length, this long before and after it.
LEVEL_REFERENCE_SEC = 8.0
LEVEL_BLOCK_SEC = 0.1
LEVEL_PERCENTILE = 95
LEVEL_WINDOW_BLOCKS = 4  # loudness is measured over this many blocks
LEVEL_EDGE_SEC = 0.2
SHAPE_LEAD_SEC = 8.0


def _instrumental_window(audio: np.ndarray, stems, start: float, length: float) -> None:
    """Fade to the instrumental stems just for the DJ's words. Work in
    source time before warping, so the bed and original stay aligned."""
    sr = RENDER_SR
    edge = round(0.25 * sr)
    i, j = round(start * sr) - edge, round((start + length) * sr) + edge
    if i < 0 or j > len(audio) or not stems.covers(i / sr, j / sr):
        return
    bed = sum(stems.at(name, i / sr, j - i) for name in ("drums", "bass", "other"))
    fade = np.linspace(0, 1, edge)[:, None]
    bed[:edge] = audio[i:i + edge] * (1 - fade) + bed[:edge] * fade
    bed[-edge:] = audio[j - edge:j] * fade + bed[-edge:] * (1 - fade)
    audio[i:j] = bed


def mix_audio(plan: dict, path_a: str, path_c: str, keylock: bool = True,
              c_gain_release_sec: float | None = None, stems: dict | None = None,
              c_limit_sec: float | None = None) -> np.ndarray:
    """The mixed A->C audio (stereo, RENDER_SR), before peak normalization.
    With c_limit_sec only the first c_limit_sec of C's file are used, for a clip
    that needs no more of it: the rest is not warped, which costs gigabytes.
    With c_gain_release_sec C's gain_db returns to 0 dB over that time from C's
    entry, for a clip after which a player continues the original C file.
    `stems` ({"a": A's tail, "c": C's head}, stems.EdgeStems) are used where
    the plan has stem_automation; without them its band automation is."""
    if keylock:
        check_rubberband()

    sr = RENDER_SR
    automation = plan["automation"]
    use_stems = _stem_plan(plan, stems)

    a_file = load_audio(path_a, sr)
    if use_stems and plan.get("swap"):
        a_file = swap.a_source(a_file, plan, stems["a"])
    a_audio = build_a_output(a_file, sr, plan, keylock)
    if stems and "dj_start_sec" in plan:
        _instrumental_window(a_audio, stems["a"], plan["a"]["mix_start_sec"] + plan["dj_start_sec"],
                             plan["dj_duration_sec"])
    if use_stems and plan.get("swap"):
        a_mixed = a_audio.copy()
        i0 = int(round((plan["a"]["mix_start_sec"] + plan["c"]["delay_sec"]) * sr))
        part = swap.held(plan, stems["a"])[:len(a_mixed) - i0]
        a_mixed[i0:i0 + len(part)] += part
    elif use_stems:
        i0 = int(round(plan["a"]["mix_start_sec"] * sr))
        n = len(a_audio) - i0
        start, loop = plan["a"]["mix_start_sec"], plan["a"].get("loop")
        parts = {name: stems["a"].at(name, start, n) for name in STEMS}
        if loop:
            parts = {name: pad_or_trim(looped(part, sr, start, loop), n) for name, part in parts.items()}
        a_mixed = a_audio.copy()
        a_mixed[i0:] = _from_stems(a_audio[i0:], parts, plan["stem_automation"]["a"], sr, join_at_end=False)
        if plan.get("stem_throw"):
            _throw(a_mixed[i0:], parts, plan["stem_throw"], sr)
    else:
        # A is left as it is (0 dB) until its mix starts, so only from a little before that is it split
        # into bands: doing it to the whole song took gigabytes.
        mix_start = plan["a"]["mix_start_sec"]
        k = max(0, int(round((mix_start - SHAPE_LEAD_SEC) * sr)))
        a_mixed = np.concatenate([a_audio[:k],
                                  _shaped(a_audio[k:], automation, "a_db", sr, t0=k / sr - mix_start, left=0.0)])

    c_audio = load_audio(path_c, sr)
    if c_limit_sec is not None:
        c_audio = c_audio[:int(round(c_limit_sec * sr))]
    if stems and "dj_start_sec" in plan:
        rate = plan["c"]["playback_rate"]
        _instrumental_window(c_audio, stems["c"], plan["c"]["start_from_sec"] + plan["dj_start_sec"] * rate,
                             plan["dj_duration_sec"] * rate)
    c_out = build_c_output(c_audio, sr, plan, keylock)
    if use_stems and plan.get("swap"):
        swap.mix_c(c_out, plan, stems["c"])
    elif use_stems:
        n = min(int(round((plan["a"]["stop_sec"] - plan["a"]["mix_start_sec"]) * sr)), len(c_out))
        parts = _c_stems(stems["c"], sr, plan, keylock, n)
        c_out[:n] = _from_stems(c_out[:n], parts, plan["stem_automation"]["c"], sr, join_at_end=True)
    delay = float(plan["c"].get("delay_sec", 0.0))
    opening = (plan["a"].get("effect") or {}).get("open_sec")
    if opening:
        n = min(int(opening * sr), len(c_out))
        c_out[:n] = sweep(c_out[:n], sr, np.linspace(0.75, 0, n), "low")
    gain_db = np.full(len(c_out), float(plan["c"].get("gain_db", 0.0)))
    if c_gain_release_sec:
        gain_db *= np.clip(1 - np.arange(len(c_out)) / ((c_gain_release_sec - delay) * sr), 0.0, 1.0)
    c_shaped = c_out if use_stems else _shaped(c_out, automation, "c_db", sr, t0=delay)
    c_mixed = c_shaped * (10 ** (gain_db / 20))[:, None]
    a_mixed, c_mixed = plus.apply(a_mixed, c_mixed, sr, plan)

    c_start_sample = int(round((plan["a"]["mix_start_sec"] + delay) * sr))
    total_len = max(len(a_mixed), c_start_sample + len(c_mixed))
    mix = np.zeros((total_len, 2), dtype=np.float64)
    mix[:len(a_mixed)] += a_mixed
    mix[c_start_sample:c_start_sample + len(c_mixed)] += c_mixed
    i0 = int(round(plan["a"]["mix_start_sec"] * sr))
    after = c_shaped[len(a_mixed) - c_start_sample:] * (10 ** (gain_db[len(a_mixed) - c_start_sample:] / 20))[:, None]
    hold_level(mix[i0:len(a_mixed)], sr, [a_audio[max(0, i0 - int(LEVEL_REFERENCE_SEC * sr)):i0],
                                          after[:int(LEVEL_REFERENCE_SEC * sr)]])
    return mix


def _short_levels(x: np.ndarray, size: int) -> np.ndarray:
    """RMS of x in blocks of size samples."""
    n = len(x) // size
    power = (x[:n * size] ** 2).reshape(n, size, -1).mean(axis=(1, 2))
    return np.sqrt(np.maximum(ndimage.uniform_filter1d(power, LEVEL_WINDOW_BLOCKS, mode="nearest"), 0.0))


def hold_level(mix: np.ndarray, sr: int, songs: list[np.ndarray]) -> None:
    """Turn the transition `mix` down, in place, wherever it is louder than the
    songs around it are by themselves. It is never turned up, and its first and
    last moments are left alone so that it still joins them."""
    size = int(LEVEL_BLOCK_SEC * sr)
    own = [_short_levels(song, size) for song in songs if len(song) >= size]
    levels = _short_levels(mix, size)
    if not own or not len(levels):
        return
    ceiling = max(float(np.percentile(x, LEVEL_PERCENTILE)) for x in own)
    if ceiling <= 0:
        return
    gain = np.minimum(1.0, ceiling / np.maximum(levels, 1e-12))
    # Down a block before the loud one, up a block after it.
    gain = ndimage.minimum_filter1d(gain, LEVEL_WINDOW_BLOCKS + 1, mode="nearest")
    gain = np.interp(np.arange(len(mix)), (np.arange(len(gain)) + 0.5) * size, gain)
    edge = min(int(LEVEL_EDGE_SEC * sr), len(mix) // 2)
    fade = np.linspace(0, 1, edge)
    gain[:edge] = 1 + (gain[:edge] - 1) * fade
    gain[len(gain) - edge:] = 1 + (gain[len(gain) - edge:] - 1) * fade[::-1]
    mix *= gain[:, None]


def _oversampled_peaks(mix: np.ndarray) -> np.ndarray:
    """Stereo-linked 4x peak estimate per frame. Overlap the FIR support so
    a long mix never needs a complete four-times-oversampled copy in RAM."""
    peaks = np.empty(len(mix))
    block, margin = 65536, 16
    for i in range(0, len(mix), block):
        end = min(i + block, len(mix))
        start = max(0, i - margin)
        up = signal.resample_poly(mix[start:end + margin], 4, 1, axis=0)
        frames = up[4 * (i - start):4 * (end - start)]
        peaks[i:end] = np.abs(frames).reshape(end - i, -1).max(axis=1)
    return peaks


def limit_peaks(mix: np.ndarray, sr: int = RENDER_SR, *, opus: bool = False) -> np.ndarray:
    """Stereo look-ahead limiter with extra headroom for Opus reconstruction.
    A clip keeps the level of the songs it is stitched between."""
    if not mix.size:
        return mix
    target = 10 ** ((OPUS_CEILING_DB if opus else PEAK_TARGET_DBFS) / 20)
    peaks = _oversampled_peaks(mix) if opus else np.max(np.abs(mix), axis=1)
    need = np.minimum(1.0, target / np.maximum(peaks, 1e-12))
    size = 2 * int(LIMITER_WINDOW_SEC * sr) + 1
    gain = ndimage.uniform_filter1d(ndimage.minimum_filter1d(need, size, mode="nearest"), size, mode="nearest")
    return mix * np.minimum(gain, need)[:, None]


def write_audio(mix: np.ndarray, out_path: str, fmt: str = "wav", sr: int = RENDER_SR) -> None:
    """Peak-limit `mix` to PEAK_TARGET_DBFS and write it as 24-bit WAV or Ogg
    Opus (resampled to OPUS_SR, which Opus requires)."""
    if fmt not in OUTPUT_FORMATS:
        raise ValueError(f"unsupported format {fmt!r}; use one of {', '.join(OUTPUT_FORMATS)}")
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    target_peak = 10 ** (PEAK_TARGET_DBFS / 20)
    if peak > target_peak:
        mix = mix * (target_peak / peak)
    if fmt == "opus":
        audio = limit_peaks(_resample(mix, sr, OPUS_SR), OPUS_SR, opus=True)
        sf.write(out_path, audio, OPUS_SR, format="OGG", subtype="OPUS")
    else:
        sf.write(out_path, mix, sr, subtype="PCM_24")


def transition_bounds(plan: dict, sr: int = RENDER_SR, *, keylock: bool = True) -> dict:
    """Track integer frames through the same pieces as build_c_output. The
    original C must resume on the very next sample, including near-unity
    pieces that keylock passes through without stretching."""
    start = plan["a"]["mix_start_sec"]
    delay = round((start + plan["c"].get("delay_sec", 0.0)) * sr) - round(start * sr)
    overlap = round(plan["a"]["stop_sec"] * sr) - round(start * sr) - delay
    c_start = plan["c"]["start_from_sec"]
    local = sorted((dict(c_time=p["c_time"] - c_start, rate=p["rate"]) for p in plan["tempo"]),
                   key=lambda p: p["c_time"])
    consumed = round(local[-1]["c_time"] * sr)
    warped = consumed
    extra = 0
    if any(abs(p["rate"] - 1.0) >= RATE_EPSILON for p in local):
        segments = _expand_ramp_segments(_rate_segments(local, local[-1]["c_time"]))
        warped = sum(_piece_frames(c0, c1, rate, sr, keylock) for c0, c1, rate in segments)
        extra = round(ORIGINAL_TAIL_SEC * sr)
    extra += max(0, overlap - warped)
    return {"a_start_sec": start, "duration_sec": (delay + warped + extra) / sr,
            "c_resume_sec": (round(c_start * sr) + consumed + extra) / sr}


def transition_clip(plan: dict, path_a: str, path_c: str, keylock: bool = True, stems: dict | None = None,
                    before_sec: float = 0.0, after_sec: float = 0.0) -> np.ndarray:
    """The plan's transition clip (transition_bounds), before peak limiting,
    widened by before_sec of what plays before it (A as it is) and after_sec of
    what follows it (C at its own speed and level)."""
    bounds = transition_bounds(plan, keylock=keylock)
    # The clip ends where C continues from c_resume_sec (plus what is asked after it); a few seconds
    # more give the time-stretch its context. The rest of C's file is left out: warping all of it
    # took gigabytes and ran a live show's server out of memory.
    c_limit_sec = bounds["c_resume_sec"] + after_sec + C_CLIP_MARGIN_SEC
    mix = mix_audio(plan, path_a, path_c, keylock, c_gain_release_sec=bounds["duration_sec"], stems=stems,
                    c_limit_sec=c_limit_sec)
    start = int(round(bounds["a_start_sec"] * RENDER_SR))
    n = int(round(bounds["duration_sec"] * RENDER_SR))
    before, after = int(round(before_sec * RENDER_SR)), int(round(after_sec * RENDER_SR))
    if before > start:
        raise ValueError("cannot widen the clip before the start of A")
    return mix[start - before:start + n + after]


def crossfade(tail: np.ndarray, head: np.ndarray) -> np.ndarray:
    """Equal-power fallback. The caller supplies only the available tail."""
    n = min(len(tail), max(1, len(head) // 2), 2 * RENDER_SR)
    if not n or not len(head):
        raise ValueError("empty song in crossfade")
    f = np.linspace(0, np.pi / 2, n)[:, None]
    return tail[-n:] * np.cos(f) + head[:n] * np.sin(f)


def render_broadcast(plan: dict | None, path_a: str, path_c: str, out_path: str, stems: dict | None) -> float:
    """Write the two originals around the live transition, returning C's entry in output seconds."""
    if plan is None:
        a, c = load_audio(path_a), load_audio(path_c)
        clip = crossfade(a, c)
        with sf.SoundFile(out_path, "w", RENDER_SR, 2, subtype="PCM_16") as out:
            out.write(a[:-len(clip)])
            out.write(limit_peaks(clip))
            out.write(c[len(clip):])
        return (len(a) - len(clip)) / RENDER_SR
    bounds = transition_bounds(plan)
    clip = transition_clip(plan, path_a, path_c, True, stems)
    start = round(bounds["a_start_sec"] * RENDER_SR)
    resume = round(bounds["c_resume_sec"] * RENDER_SR)
    entry = round((plan["a"]["mix_start_sec"] + float(plan["c"].get("delay_sec", 0))) * RENDER_SR)
    if not 0 <= start <= entry < start + len(clip) or len(clip) != round(bounds["duration_sec"] * RENDER_SR):
        raise ValueError("incoming song outside the transition")
    # Keep the live renderer's bounded time stretch. Only the transition needs processing.
    with sf.SoundFile(out_path, "w", RENDER_SR, 2, subtype="PCM_16") as out:
        out.write(load_audio(path_a)[:start])
        out.write(limit_peaks(clip))
        c = load_audio(path_c)
        if not 0 <= resume <= len(c):
            raise ValueError("transition past the end of C")
        out.write(c[resume:])
    return entry / RENDER_SR


def render(plan: dict, path_a: str, path_c: str, out_path: str, keylock: bool = True, fmt: str = "wav",
           transition_only: bool = False, stems: dict | None = None) -> None:
    if transition_only:
        mix = limit_peaks(transition_clip(plan, path_a, path_c, keylock, stems))
    else:
        mix = mix_audio(plan, path_a, path_c, keylock, stems=stems)
    write_audio(mix, out_path, fmt)


def main() -> None:
    parser = argparse.ArgumentParser(prog="render")
    parser.add_argument("plan", help="mix plan JSON file, e.g. the X-Mix-Plan header of /mix")
    parser.add_argument("a", help="outgoing track (same file used to build the plan)")
    parser.add_argument("c", help="incoming track (same file used to build the plan)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--no-keylock", action="store_true")
    args = parser.parse_args()

    with open(args.plan) as f:
        plan = json.load(f)

    try:
        render(plan, args.a, args.c, args.out, keylock=not args.no_keylock)
    except RuntimeError as e:
        print(e, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
