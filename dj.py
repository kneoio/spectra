"""Clips for live party shows (live.py): the end of song A into the start of
song C, or the start of C alone, optionally with the DJ's speech.

Voice modes:
- over: the voice is laid over the transition, with the music ducked under it
  on a smooth curve and brought back up after the voice ends;
- between: A fades out, the voice plays, and C comes in under its last words
  and rises once it has ended.

The voice is brought to the loudness of the songs around it. Each clip starts
and ends on the songs' own samples (SEAM_SEC untouched at a song's edge), so
the stream continues the original files at the returned positions. Every time
in the returned info is in seconds: a_start_sec and c_resume_sec are positions
in the songs' files, voice start_sec and end_sec positions in the clip."""

import numpy as np

from dsp import highpass
from render import RENDER_SR, limit_peaks, load_audio, transition_bounds, transition_clip

VOICE_MODES = ("over", "between")
# Ducking: the music this far down under the voice, going down over the attack
# before the voice starts and back up over the release after it ends.
DUCK_DB = -10.0
DUCK_ATTACK_SEC = 0.5
DUCK_RELEASE_SEC = 1.5
# The voice's loudness relative to the songs' (both measured as below).
VOICE_LEVEL_DB = 0.0
VOICE_MAX_GAIN_DB = 24.0
# Loudness: mean power in blocks, above 100 Hz (so a song's bass does not make
# the voice seem quiet), of the blocks above an absolute and a relative gate.
LOUDNESS_BLOCK_SEC = 0.4
LOUDNESS_HIGHPASS_HZ = 100.0
LOUDNESS_GATE_DB = -60.0
LOUDNESS_RELATIVE_GATE_DB = -20.0
# How much of C's start measures its loudness.
C_LOUDNESS_SEC = 15.0
# Audio left as it is at a song's edge of a clip.
SEAM_SEC = 0.25
# over without A: where the voice starts in C, which starts ducked.
INTRO_VOICE_AT_SEC = 0.3
# between: how much of A's end plays (silence at its very end not counted),
# fading out over its last A_FADE_SEC; the voice starts VOICE_OVERLAP_SEC before
# A ends; C comes in, fading up to the ducked level over C_FADE_IN_SEC, this long
# before the voice ends (at most half the voice).
BETWEEN_A_SEC = 3.0
A_FADE_SEC = 1.5
VOICE_OVERLAP_SEC = 0.3
BETWEEN_C_LEAD_SEC = 1.5
C_FADE_IN_SEC = 0.5
SILENCE_DB = -50.0
SILENCE_BLOCK_SEC = 0.05


def loudness_db(x: np.ndarray, sr: int = RENDER_SR) -> float | None:
    """Gated loudness of stereo audio in dB, None if it is all silence."""
    block = int(LOUDNESS_BLOCK_SEC * sr)
    n = len(x) // block
    if n == 0:
        return None
    power = (highpass(x, LOUDNESS_HIGHPASS_HZ, sr)[:n * block] ** 2).mean(axis=1).reshape(n, block).mean(axis=1)
    db = 10 * np.log10(power + 1e-12)
    loud = db > LOUDNESS_GATE_DB
    if not loud.any():
        return None
    gated = db > 10 * np.log10(power[loud].mean()) + LOUDNESS_RELATIVE_GATE_DB
    return float(10 * np.log10(power[loud & gated].mean()))


def leveled(voice: np.ndarray, target_db: float | None) -> np.ndarray:
    """The voice at target_db loudness (+ VOICE_LEVEL_DB), as it is if either
    loudness is unknown."""
    own = loudness_db(voice)
    if own is None or target_db is None:
        return voice
    gain = np.clip(target_db + VOICE_LEVEL_DB - own, -VOICE_MAX_GAIN_DB, VOICE_MAX_GAIN_DB)
    return voice * 10 ** (gain / 20)


def _ramp(n: int, lo_db: float, hi_db: float) -> np.ndarray:
    """dB from lo_db to hi_db over n samples on a raised-cosine curve."""
    return lo_db + (hi_db - lo_db) * (1 - np.cos(np.linspace(0, np.pi, n))) / 2


def duck_gain(n: int, voice_start: float, voice_end: float, from_start: bool = False,
              sr: int = RENDER_SR) -> np.ndarray:
    """Linear gain for n samples of music under a voice from voice_start to
    voice_end (seconds): 0 dB, down to DUCK_DB over DUCK_ATTACK_SEC before the
    voice (or ducked from the first sample with from_start), and back to 0 dB
    over DUCK_RELEASE_SEC after it."""
    db = np.zeros(n)
    s, e = int(round(voice_start * sr)), int(round(voice_end * sr))
    a, r = int(DUCK_ATTACK_SEC * sr), int(DUCK_RELEASE_SEC * sr)
    down = 0 if from_start else max(0, s - a)
    db[down:e] = DUCK_DB
    if not from_start and s > down:
        db[down:s] = _ramp(s - down, 0.0, DUCK_DB)
    up = min(r, max(0, n - e))
    db[e:e + up] = _ramp(up, DUCK_DB, 0.0)
    return 10 ** (db / 20)


def _add(music: np.ndarray, voice: np.ndarray, at: float) -> np.ndarray:
    i = int(round(at * RENDER_SR))
    out = music.copy()
    out[i:i + len(voice)] += voice[:len(out) - i]
    return out


def _voice_info(mode: str, start: float, voice: np.ndarray) -> dict:
    return {"mode": mode, "start_sec": round(start, 3), "end_sec": round(start + len(voice) / RENDER_SR, 3)}


def _over_transition(plan: dict, path_a: str, path_c: str, voice: np.ndarray, keylock: bool,
                     stems: dict | None, earliest_a_sec: float) -> tuple[np.ndarray, dict]:
    """The plan's transition with the voice over its middle, the clip widened
    (into A first, not before earliest_a_sec, then into C) where the voice needs
    more room than it has."""
    bounds = transition_bounds(plan)
    length = len(voice) / RENDER_SR
    room = length + DUCK_ATTACK_SEC + DUCK_RELEASE_SEC + 2 * SEAM_SEC
    short = max(0.0, room - bounds["duration_sec"])
    before = min(short, max(0.0, bounds["a_start_sec"] - earliest_a_sec))
    after = short - before
    clip = transition_clip(plan, path_a, path_c, keylock, stems, before, after)
    total = len(clip) / RENDER_SR
    start = before + bounds["duration_sec"] / 2 - length / 2
    start = float(np.clip(start, SEAM_SEC + DUCK_ATTACK_SEC, total - SEAM_SEC - DUCK_RELEASE_SEC - length))
    i, j = int(round(start * RENDER_SR)), int(round((start + length) * RENDER_SR))
    voice = leveled(voice, loudness_db(clip[i:j]))
    out = _add(clip * duck_gain(len(clip), start, start + length)[:, None], voice, start)
    info = {"a_start_sec": round(bounds["a_start_sec"] - before, 3), "duration_sec": round(total, 3),
            "c_resume_sec": round(bounds["c_resume_sec"] + after, 3), "voice": _voice_info("over", start, voice)}
    return out, info


def _audible_end(x: np.ndarray, sr: int = RENDER_SR) -> int:
    """The sample after the last block of x above SILENCE_DB."""
    block = int(SILENCE_BLOCK_SEC * sr)
    n = len(x) // block
    if n == 0:
        return len(x)
    db = 10 * np.log10((x[:n * block] ** 2).mean(axis=1).reshape(n, block).mean(axis=1) + 1e-12)
    loud = np.flatnonzero(db > SILENCE_DB)
    return len(x) if not loud.size else min(len(x), (int(loud[-1]) + 1) * block)


def _between(a_audio: np.ndarray | None, c_audio: np.ndarray, voice: np.ndarray) -> tuple[np.ndarray, dict]:
    """A's end fading out (if there is A), the voice, then C coming in under the
    voice's last words and rising once it has ended."""
    sr, info = RENDER_SR, {}
    a_part = np.zeros((0, 2))
    if a_audio is not None:
        end = _audible_end(a_audio)
        a_from = max(0, end - int(BETWEEN_A_SEC * sr))
        a_part = a_audio[a_from:end].copy()
        fade = min(int(A_FADE_SEC * sr), len(a_part) - int(SEAM_SEC * sr))
        if fade > 0:
            a_part[-fade:] *= np.cos(np.linspace(0, np.pi / 2, fade))[:, None]
        info["a_start_sec"] = round(a_from / sr, 3)
    length = len(voice) / sr
    voice_at = max(0.0, len(a_part) / sr - VOICE_OVERLAP_SEC) if len(a_part) else 0.0
    voice_end = voice_at + length
    c_at = max(voice_at, voice_end - min(BETWEEN_C_LEAD_SEC, length / 2))
    total = voice_end + DUCK_RELEASE_SEC + SEAM_SEC
    c_n = int(round((total - c_at) * sr))
    c_part = c_audio[:c_n]
    c_gain = duck_gain(len(c_part), 0.0, voice_end - c_at, from_start=True)
    fade_in = min(int(C_FADE_IN_SEC * sr), len(c_part))
    c_gain[:fade_in] *= np.linspace(0, 1, fade_in)
    targets = [db for db in (loudness_db(a_part) if len(a_part) else None,
                             loudness_db(c_audio[:int(C_LOUDNESS_SEC * sr)])) if db is not None]
    voice = leveled(voice, float(np.mean(targets)) if targets else None)
    out = np.zeros((int(round(total * sr)), 2))
    out[:len(a_part)] += a_part
    out = _add(out, voice, voice_at)
    c0 = int(round(c_at * sr))
    out[c0:c0 + len(c_part)] += (c_part * c_gain[:, None])[:len(out) - c0]
    info.update({"duration_sec": round(len(out) / sr, 3), "c_resume_sec": round(len(c_part) / sr, 3),
                 "voice": _voice_info("between", voice_at, voice)})
    return out, info


def _over_intro(c_audio: np.ndarray, voice: np.ndarray) -> tuple[np.ndarray, dict]:
    """C from its start, ducked under the voice, and rising once it has ended."""
    sr = RENDER_SR
    length = len(voice) / sr
    total = INTRO_VOICE_AT_SEC + length + DUCK_RELEASE_SEC + SEAM_SEC
    clip = c_audio[:int(round(total * sr))]
    voice = leveled(voice, loudness_db(c_audio[:int(C_LOUDNESS_SEC * sr)]))
    out = _add(clip * duck_gain(len(clip), 0.0, INTRO_VOICE_AT_SEC + length, from_start=True)[:, None],
               voice, INTRO_VOICE_AT_SEC)
    return out, {"duration_sec": round(len(out) / sr, 3), "c_resume_sec": round(len(clip) / sr, 3),
                 "voice": _voice_info("over", INTRO_VOICE_AT_SEC, voice)}


def dj_clip(path_c: str, path_a: str | None = None, plan: dict | None = None, voice_path: str | None = None,
            voice_mode: str | None = None, keylock: bool = True, stems: dict | None = None,
            earliest_a_sec: float = 0.0) -> tuple[np.ndarray, dict]:
    """The clip (stereo float at RENDER_SR, peak limited) and its info (see the
    module doc). With A and without voice "between", `plan` is the transition
    to render; an "over" voice widens it into A no earlier than earliest_a_sec.
    Without A and without voice there is no clip: it is empty, and C plays
    from its start (c_resume_sec 0)."""
    voice = load_audio(voice_path) if voice_path else None
    if voice is not None and not len(voice):
        raise ValueError(f"the voice file {voice_path} has no audio")
    if path_a and voice_mode != "between":
        if plan is None:
            raise ValueError("a transition plan is needed")
        if voice is None:
            clip, info = transition_clip(plan, path_a, path_c, keylock, stems), dict(transition_bounds(plan))
        else:
            clip, info = _over_transition(plan, path_a, path_c, voice, keylock, stems, earliest_a_sec)
    elif voice is None:
        return np.zeros((0, 2)), {"duration_sec": 0.0, "c_resume_sec": 0.0}
    else:
        c_audio = load_audio(path_c)
        if voice_mode == "between":
            clip, info = _between(load_audio(path_a) if path_a else None, c_audio, voice)
        else:
            clip, info = _over_intro(c_audio, voice)
    return limit_peaks(clip), info
