"""Render a coincidense mix plan (see mixer.plan_mix) to a WAV file: crossfade
A into C on three bands per the plan's automation, warping C's speed to the
plan's tempo curve (time-stretched with rubberband, or resampled vinyl-style)."""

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

from effects import end_with_effect, sweep

FFMPEG_PATH = os.environ.get("FFMPEG_PATH", "ffmpeg")
RENDER_SR = 44100
OPUS_SR = 48000
OUTPUT_FORMATS = ("opus", "wav")
LOW_CUTOFF_HZ = 250.0
HIGH_CUTOFF_HZ = 2000.0
RECON_ERROR_DB_MAX = -60.0
MUTE_DB = -60.0
PEAK_TARGET_DBFS = -0.3
LIMITER_WINDOW_SEC = 0.02
RATE_EPSILON = 1e-3
RAMP_SUBSEGMENTS = 8
JOIN_SEC = 0.02
ORIGINAL_TAIL_SEC = 0.25
BANDS = ("low", "mid", "high")
HOLD_JOIN_SEC = 0.01
PAD_JOIN_SEC = 0.15
KICK_CUTOFF_HZ = 150.0
KICK_PRE_SEC = 0.02
KICK_HOLD_SEC = 0.22
KICK_RELEASE_SEC = 0.06
SNARE_CUTOFF_HZ = 150.0
SNARE_HOLD_SEC = 0.16
SNARE_RELEASE_SEC = 0.10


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


def _pad_or_trim(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) == n:
        return x
    if len(x) > n:
        return x[:n]
    return np.concatenate([x, np.zeros((n - len(x), x.shape[1]), dtype=x.dtype)], axis=0)


def _lr_lowpass(x: np.ndarray, cutoff: float, sr: int) -> np.ndarray:
    """4th-order Linkwitz-Riley lowpass: two cascaded 2nd-order Butterworths, zero-phase."""
    sos = signal.butter(2, cutoff, btype="low", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, signal.sosfiltfilt(sos, x, axis=0), axis=0)


def split_bands(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Low (<250Hz) / mid (250-2000Hz) / high (>2000Hz), summing back to `x`."""
    low = _lr_lowpass(x, LOW_CUTOFF_HZ, sr)
    above_low = x - low
    mid = _lr_lowpass(above_low, HIGH_CUTOFF_HZ, sr)
    high = above_low - mid
    return low, mid, high


def check_reconstruction(x: np.ndarray, low: np.ndarray, mid: np.ndarray, high: np.ndarray) -> None:
    recon = low + mid + high
    ref = float(np.sqrt(np.mean(x ** 2))) + 1e-12
    err = float(np.sqrt(np.mean((x - recon) ** 2))) + 1e-12
    db = 20 * np.log10(err / ref)
    if db >= RECON_ERROR_DB_MAX:
        raise AssertionError(f"band reconstruction error {db:.1f} dB exceeds {RECON_ERROR_DB_MAX} dB")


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
    check_reconstruction(x, low, mid, high)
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


def _fit_length(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) == n:
        return x
    if len(x) < 2:
        return _pad_or_trim(x, n)
    idx = np.linspace(0, len(x) - 1, n)
    src = np.arange(len(x))
    return np.stack([np.interp(idx, src, x[:, ch]) for ch in range(x.shape[1])], axis=1)


def _warp_resample(c_audio: np.ndarray, sr: int, segments: list[tuple[float, float, float]]) -> np.ndarray:
    src = np.arange(len(c_audio))
    chunks = []
    for c0, c1, rate in segments:
        n = int(round((c1 - c0) / rate * sr))
        if n <= 0:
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
        target_n = max(int(round((c1 - c0) / rate * sr)), 1)
        s0, s1 = int(round(c0 * sr)), min(int(round(c1 * sr)), len(c_audio))
        if s1 <= s0:
            continue
        join = min(int(JOIN_SEC * sr), len(out), int(s0 / rate))
        seg = c_audio[s0 - int(round(join * rate)):s1]
        stretched = seg if abs(rate - 1.0) < RATE_EPSILON else pyrb.time_stretch(seg, sr, rate)
        piece = _fit_length(stretched, join + (s1 - s0 if stretched is seg else target_n))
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


def _hit_gate(n: int, sr: int, beat: float, hold_sec: float, release_sec: float) -> np.ndarray:
    """Open around each beat, closed between."""
    since = np.mod(np.arange(n) / sr, beat)
    length = min(KICK_PRE_SEC + hold_sec, beat * 0.6)
    attack = np.clip(since / (KICK_PRE_SEC / 2), 0.0, 1.0)
    release = np.clip((length + release_sec - since) / release_sec, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * np.minimum(attack, release))


def _percussive(x: np.ndarray, sr: int) -> np.ndarray:
    """The drum hits of x without its sustained notes (median-filter separation)."""
    out = np.zeros_like(x)
    sos = signal.butter(2, SNARE_CUTOFF_HZ, "high", fs=sr, output="sos")
    for ch in range(x.shape[1]):
        _, _, spec = signal.stft(signal.sosfiltfilt(sos, x[:, ch]), sr, nperseg=1024, noverlap=768)
        mag = np.abs(spec)
        sustained = ndimage.median_filter(mag, (1, 31)) ** 2
        hits = ndimage.median_filter(mag, (31, 1)) ** 2
        _, y = signal.istft(spec * hits / (hits + sustained + 1e-12), sr, nperseg=1024, noverlap=768)
        out[:, ch] = _pad_or_trim(y[:, None], len(x))[:, 0]
    return out


def _snare_only(a_audio: np.ndarray, sr: int, start: int, n: int, beat: float) -> np.ndarray:
    """A's snares alone: its hits, open on every second beat from `start`."""
    pad = min(start, sr // 2)
    x = _pad_or_trim(a_audio[start - pad:start + n + sr // 2], pad + n + sr // 2)
    hits = _percussive(x, sr)[pad:pad + n]
    return hits * _hit_gate(n, sr, 2 * beat, SNARE_HOLD_SEC, SNARE_RELEASE_SEC)[:, None]


def _snare_hold(a_audio: np.ndarray, sr: int, hold: dict) -> np.ndarray:
    """A from its lead on: thinning out to the snare, then the snare looped and
    faded away. Returns everything from hold from_sec - lead_sec."""
    beat = hold["beat_sec"]
    lead = int(round(hold["lead_sec"] * sr))
    need = int(round(hold["duration_sec"] * sr))
    at = int(round(hold["from_sec"] * sr))
    full = a_audio[at - lead:at]
    snare = _snare_only(a_audio, sr, at - lead, lead, beat)
    gone = (np.sin(np.linspace(0, np.pi / 2, lead)) ** 2)[:, None]
    first = full * (1 - gone) + snare * gone

    bar = hold["loop_beats"] * beat * sr
    n = int(np.ceil(bar))
    piece = _snare_only(a_audio, sr, int(round(hold["loop_start_sec"] * sr)), n, beat)
    loop = np.zeros((need + n, 2))
    for i in range(int(np.ceil(need / bar))):
        start = int(round(i * bar))
        loop[start:start + n] += piece
    loop = loop[:need]
    fade = min(int(round(hold["fade_sec"] * sr)), need)
    loop[need - fade:] *= np.linspace(1, 0, fade)[:, None]
    return np.concatenate([first, loop])


def _groove_loop(a_audio: np.ndarray, sr: int, hold: dict) -> np.ndarray:
    """A's kick (gated) or bassline from its last bars, repeated on the beat."""
    beat, beats = hold["beat_sec"], hold["loop_beats"]
    start = int(round(hold["loop_start_sec"] * sr))
    bar = beats * beat * sr
    need = int(round(hold["duration_sec"] * sr))
    join = int(HOLD_JOIN_SEC * sr)
    cutoff = KICK_CUTOFF_HZ if hold["kind"] == "kick" else LOW_CUTOFF_HZ
    n = int(np.ceil(bar)) + join
    pad = sr // 2
    low = _lr_lowpass(a_audio[max(0, start - pad):start + n + pad], cutoff, sr)[min(start, pad):]
    piece = _pad_or_trim(low, n)
    if hold["kind"] == "kick":
        piece = piece * _hit_gate(n, sr, beat, KICK_HOLD_SEC, KICK_RELEASE_SEC)[:, None]
    fade = np.linspace(0.0, 1.0, join)[:, None]
    out = np.zeros((need + n, 2))
    for i in range(int(np.ceil(need / bar))):
        at = int(round(i * bar))
        chunk = piece.copy()
        chunk[-join:] *= 1 - fade
        if i:
            chunk[:join] *= fade
        out[at:at + n] += chunk
    return out[:need]


def build_a_output(a_audio: np.ndarray, sr: int, plan: dict) -> np.ndarray:
    """A's audio up to a.stop_sec, with the part after a.hold's from_sec replaced by
    the held sound (its groove looped, or its pad stretched), or ending in a.effect."""
    hold, effect = plan["a"].get("hold"), plan["a"].get("effect")
    if effect:
        return end_with_effect(a_audio, sr, effect, plan["a"]["mix_start_sec"], plan["a"]["stop_sec"])
    if hold and hold["kind"] == "snare":
        start = int(round(hold["from_sec"] * sr)) - int(round(hold["lead_sec"] * sr))
        a_audio = np.concatenate([a_audio[:start], _snare_hold(a_audio, sr, hold)])
    elif hold:
        start = int(round(hold["from_sec"] * sr))
        need = int(round(hold["duration_sec"] * sr))
        if hold["kind"] == "pad":
            source = a_audio[start:int(round(hold["to_sec"] * sr))]
            rate = len(source) / need
            held = source if abs(rate - 1.0) < RATE_EPSILON else pyrb.time_stretch(source, sr, rate)
            held = _fit_length(held, need)
        else:
            held = _groove_loop(a_audio, sr, hold)
        join = min(int((PAD_JOIN_SEC if hold["kind"] == "pad" else HOLD_JOIN_SEC) * sr), need, len(a_audio) - start)
        fade = np.linspace(0.0, 1.0, join)[:, None]
        held = held.copy()
        held[:join] = a_audio[start:start + join] * (1 - fade) + held[:join] * fade
        a_audio = np.concatenate([a_audio[:start], held])
    return _pad_or_trim(a_audio, int(round(plan["a"]["stop_sec"] * sr)))


def mix_audio(plan: dict, path_a: str, path_c: str, keylock: bool = True,
              c_gain_release_sec: float | None = None) -> np.ndarray:
    """The mixed A->C audio (stereo, RENDER_SR), before peak normalization.
    With c_gain_release_sec C's gain_db returns to 0 dB over that time from C's
    entry, for a clip after which a player continues the original C file."""
    if keylock:
        check_rubberband()

    sr = RENDER_SR
    automation = plan["automation"]

    a_audio = build_a_output(load_audio(path_a, sr), sr, plan)
    a_mixed = _shaped(a_audio, automation, "a_db", sr, t0=-plan["a"]["mix_start_sec"], left=0.0)

    c_audio = load_audio(path_c, sr)
    c_out = build_c_output(c_audio, sr, plan, keylock)
    delay = float(plan["c"].get("delay_sec", 0.0))
    opening = (plan["a"].get("effect") or {}).get("open_sec")
    if opening:
        n = min(int(opening * sr), len(c_out))
        c_out[:n] = sweep(c_out[:n], sr, np.linspace(0.75, 0, n), "low")
    gain_db = np.full(len(c_out), float(plan["c"].get("gain_db", 0.0)))
    if c_gain_release_sec:
        gain_db *= np.clip(1 - np.arange(len(c_out)) / ((c_gain_release_sec - delay) * sr), 0.0, 1.0)
    c_mixed = _shaped(c_out, automation, "c_db", sr, t0=delay) * (10 ** (gain_db / 20))[:, None]

    c_start_sample = int(round((plan["a"]["mix_start_sec"] + delay) * sr))
    total_len = max(len(a_mixed), c_start_sample + len(c_mixed))
    mix = np.zeros((total_len, 2), dtype=np.float64)
    mix[:len(a_mixed)] += a_mixed
    mix[c_start_sample:c_start_sample + len(c_mixed)] += c_mixed
    return mix


def limit_peaks(mix: np.ndarray, sr: int = RENDER_SR) -> np.ndarray:
    """Look-ahead limiter to PEAK_TARGET_DBFS: turns down only around the peaks,
    so a clip keeps the level of the songs it is stitched between."""
    if not mix.size:
        return mix
    target = 10 ** (PEAK_TARGET_DBFS / 20)
    need = np.minimum(1.0, target / np.maximum(np.max(np.abs(mix), axis=1), 1e-12))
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
        sf.write(out_path, _resample(mix, sr, OPUS_SR), OPUS_SR, format="OGG", subtype="OPUS")
    else:
        sf.write(out_path, mix, sr, subtype="PCM_24")


def transition_bounds(plan: dict, sr: int = RENDER_SR) -> dict:
    """The clip of the mix a player needs: it starts where A's mix begins and
    ends once C is back at rate 1.0 (the end of the plan's tempo curve), so
    C continues from c_resume_sec of its own file at normal speed."""
    start_sec = float(plan["a"]["mix_start_sec"])
    c_start = float(plan["c"]["start_from_sec"])
    delay = float(plan["c"].get("delay_sec", 0.0))
    overlap_sec = float(plan["a"]["stop_sec"]) - start_sec - delay
    pts = sorted(plan["tempo"], key=lambda p: p["c_time"])
    local = [{"c_time": p["c_time"] - c_start, "rate": p["rate"]} for p in pts]
    segments = _expand_ramp_segments(_rate_segments(local, local[-1]["c_time"]))
    warped_sec = sum((c1 - c0) / rate for c0, c1, rate in segments)
    c_resume_sec = pts[-1]["c_time"]
    if warped_sec < overlap_sec:
        c_resume_sec += overlap_sec - warped_sec
        warped_sec = overlap_sec
    if any(abs(p["rate"] - 1.0) >= RATE_EPSILON for p in pts):
        # End on C's own samples, so the player can line the clip up with the file.
        warped_sec += ORIGINAL_TAIL_SEC
        c_resume_sec += ORIGINAL_TAIL_SEC
    return {
        "a_start_sec": round(start_sec, 3),
        "duration_sec": round(int(round((delay + warped_sec) * sr)) / sr, 3),
        "c_resume_sec": round(c_resume_sec, 3),
    }


def render(plan: dict, path_a: str, path_c: str, out_path: str, keylock: bool = True, fmt: str = "wav",
           transition_only: bool = False) -> None:
    bounds = transition_bounds(plan) if transition_only else None
    mix = mix_audio(plan, path_a, path_c, keylock,
                    c_gain_release_sec=bounds["duration_sec"] if bounds else None)
    if bounds:
        start = int(round(bounds["a_start_sec"] * RENDER_SR))
        mix = limit_peaks(mix[start:start + int(round(bounds["duration_sec"] * RENDER_SR))])
    write_audio(mix, out_path, fmt)


def main() -> None:
    parser = argparse.ArgumentParser(prog="coincidense.render")
    parser.add_argument("plan", help="mix plan JSON file, as produced by coincidense --out")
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
