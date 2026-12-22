"""Clips for live party shows (live.py): the end of song A into the start of
song C, or the start of C alone, optionally with the DJ's speech.

With A the clip is always the transition spectra plans for the two songs (the
AI's view of the music, beat matching, filters, drums, stems...), with or without
voice. The voice is laid into it, the music ducked under it on a smooth curve and
brought back up after the voice ends. Voice modes:
- over: the voice is in the middle of the transition;
- between: the voice starts as A leaves (the plan's A stop), over C coming in.
The clip is widened (into A first, then into C) where the voice needs more room.
A voice alone (voice_clip) is an item without a song. Without A, over puts the voice over C's start, and between plays the voice
first, C coming in under its last words.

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
# between with A: the voice starts this long before A stops.
VOICE_OVERLAP_SEC = 0.3
# between without A: C comes in, fading up to the ducked level over
# C_FADE_IN_SEC, this long before the voice ends (at most half the voice).
BETWEEN_C_LEAD_SEC = 1.5
C_FADE_IN_SEC = 0.5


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


def _voiced_transition(plan: dict, path_a: str, path_c: str, voice: np.ndarray, mode: str, keylock: bool,
                       stems: dict | None, earliest_a_sec: float, gain: float = 1.0) -> tuple[np.ndarray, dict]:
    """The plan's transition with the voice laid into it (see the module doc),
    the clip widened into A (not before earliest_a_sec) and C where the voice
    needs more room than it has."""
    bounds = transition_bounds(plan)
    length = len(voice) / RENDER_SR
    if mode == "over":
        at = (bounds["duration_sec"] - length) / 2
    else:
        at = float(plan["a"]["stop_sec"]) - bounds["a_start_sec"] - VOICE_OVERLAP_SEC
    lead, tail = SEAM_SEC + DUCK_ATTACK_SEC, DUCK_RELEASE_SEC + SEAM_SEC
    before = min(max(0.0, lead - at), max(0.0, bounds["a_start_sec"] - earliest_a_sec))
    at = max(at + before, lead)
    after = max(0.0, at + length + tail - bounds["duration_sec"] - before)
    clip = transition_clip(plan, path_a, path_c, keylock, stems, before, after)
    i, j = int(round(at * RENDER_SR)), int(round((at + length) * RENDER_SR))
    voice = leveled(voice, loudness_db(clip[i:j])) * gain
    out = _add(clip * duck_gain(len(clip), at, at + length)[:, None], voice, at)
    info = {"a_start_sec": round(bounds["a_start_sec"] - before, 3), "duration_sec": round(len(clip) / RENDER_SR, 3),
            "c_resume_sec": round(bounds["c_resume_sec"] + after, 3), "voice": _voice_info(mode, at, voice)}
    return out, info


def _voice_then_c(c_audio: np.ndarray, voice: np.ndarray, gain: float = 1.0) -> tuple[np.ndarray, dict]:
    """The voice alone, then C coming in under its last words and rising once it
    has ended."""
    sr = RENDER_SR
    length = len(voice) / sr
    c_at = length - min(BETWEEN_C_LEAD_SEC, length / 2)
    total = length + DUCK_RELEASE_SEC + SEAM_SEC
    c_part = c_audio[:int(round((total - c_at) * sr))]
    c_gain = duck_gain(len(c_part), 0.0, length - c_at, from_start=True)
    fade_in = min(int(C_FADE_IN_SEC * sr), len(c_part))
    c_gain[:fade_in] *= np.linspace(0, 1, fade_in)
    voice = leveled(voice, loudness_db(c_audio[:int(C_LOUDNESS_SEC * sr)])) * gain
    out = _add(np.zeros((int(round(total * sr)), 2)), voice, 0.0)
    c0 = int(round(c_at * sr))
    out[c0:c0 + len(c_part)] += (c_part * c_gain[:, None])[:len(out) - c0]
    return out, {"duration_sec": round(len(out) / sr, 3), "c_resume_sec": round(len(c_part) / sr, 3),
                 "voice": _voice_info("between", 0.0, voice)}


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


def voice_clip(voice_path: str, level_db: float | None) -> tuple[np.ndarray, dict]:
    """The voice alone (stereo float at RENDER_SR, peak limited) at level_db
    loudness, as it is if that is unknown, and its info: with no song, so
    c_resume_sec is 0."""
    voice = load_audio(voice_path)
    if not len(voice):
        raise ValueError(f"the voice file {voice_path} has no audio")
    voice = leveled(voice, level_db)
    return limit_peaks(voice), {"duration_sec": round(len(voice) / RENDER_SR, 3), "c_resume_sec": 0.0,
                                "voice": _voice_info("only", 0.0, voice)}


def dj_clip(path_c: str, path_a: str | None = None, plan: dict | None = None, voice_path: str | None = None,
            voice_mode: str | None = None, keylock: bool = True, stems: dict | None = None,
            earliest_a_sec: float = 0.0) -> tuple[np.ndarray, dict]:
    """The clip (stereo float at RENDER_SR, peak limited) and its info (see the
    module doc). With A, `plan` is the transition to render, the voice (if any)
    laid into it with A used no earlier than earliest_a_sec. Without A and
    without voice there is no clip: it is empty, and C plays from its start
    (c_resume_sec 0)."""
    voice = load_audio(voice_path) if voice_path else None
    if voice is not None and not len(voice):
        raise ValueError(f"the voice file {voice_path} has no audio")
    if path_a:
        if plan is None:
            raise ValueError("a transition plan is needed")
        if voice is None:
            clip, info = transition_clip(plan, path_a, path_c, keylock, stems), dict(transition_bounds(plan))
        else:
            clip, info = _voiced_transition(plan, path_a, path_c, voice, voice_mode, keylock, stems, earliest_a_sec)
    elif voice is None:
        return np.zeros((0, 2)), {"duration_sec": 0.0, "c_resume_sec": 0.0}
    else:
        c_audio = load_audio(path_c)
        clip, info = _voice_then_c(c_audio, voice) if voice_mode == "between" else _over_intro(c_audio, voice)
    return limit_peaks(clip), info


def render_voice(path_c: str, paths: list[str], gains: list[float], output: str,
                 path_a: str | None, plan: dict | None, stems: dict | None) -> float:
    """One or two ordered voices. With two songs the last voice bridges them."""
    import soundfile as sf

    voices = [load_audio(path) for path in paths]
    if any(not len(v) for v in voices):
        raise ValueError("empty voice recording")
    sr = RENDER_SR
    with sf.SoundFile(output, "w", sr, 2, subtype="PCM_16") as out:
        if path_a:
            resume = 0
            if len(voices) == 2:
                opening, info = _voice_then_c(load_audio(path_a), voices[0], gains[0])
                out.write(limit_peaks(opening))
                resume = round(info["c_resume_sec"] * sr)
            offset = out.tell() - resume
            clip, info = _voiced_transition(plan, path_a, path_c, voices[-1], "over", True,
                                            stems, resume / sr, gains[-1])
            start = round(info["a_start_sec"] * sr)
            if start < resume or info["voice"]["end_sec"] > info["duration_sec"]:
                raise ValueError("songs too short for speech")
            out.write(load_audio(path_a)[resume:start])
            entry = offset / sr + plan["a"]["mix_start_sec"] + plan["c"].get("delay_sec", 0)
        else:
            c = load_audio(path_c)
            if len(voices) == 2:
                target = loudness_db(c[:int(C_LOUDNESS_SEC * sr)])
                out.write(limit_peaks(leveled(voices[0], target) * gains[0]))
            clip, info = _voice_then_c(c, voices[-1], gains[-1])
            entry = out.tell() / sr + info["duration_sec"] - info["c_resume_sec"]
        out.write(limit_peaks(clip))
        out.write(load_audio(path_c)[round(info["c_resume_sec"] * sr):])
    return entry


def _trimmed(path: str) -> np.ndarray:
    """Remove quiet edges at the same -40 dB threshold as aiVOX."""
    audio = load_audio(path)
    active = np.flatnonzero(np.max(np.abs(audio), axis=1) > 0.01)
    if not len(active):
        raise ValueError("silent jingle input")
    return audio[active[0]:active[-1] + 1]


def render_jingle(jingle: str, content: str, outro: str | None, background: str | None,
                  intro: str | None, gain: float, output: str) -> None:
    """Filler followed by a song, or a spoken bulletin between two jingles."""
    import soundfile as sf

    with sf.SoundFile(output, "w", RENDER_SR, 2, subtype="PCM_16") as out:
        if intro and outro:
            out.write(limit_peaks(load_audio(intro) * gain))
        out.write(_trimmed(jingle))
        main = _trimmed(content)
        if not outro:
            if intro:
                opening, info = _voice_then_c(main, _trimmed(intro), gain)
                out.write(limit_peaks(opening))
                main = main[round(info["c_resume_sec"] * RENDER_SR):]
            out.write(main)
            return
        if background:
            bed = _trimmed(background)
            # Match the bed to the speech before ducking it for the whole bulletin.
            bed = leveled(bed, loudness_db(main))
            bed = np.tile(bed, ((len(main) + len(bed) - 1) // len(bed), 1))[:len(main)]
            fade = min(RENDER_SR // 10, len(main) // 2)
            if fade:
                bed[:fade] *= np.linspace(0, 1, fade)[:, None]
                bed[-fade:] *= np.linspace(1, 0, fade)[:, None]
            main = limit_peaks(main + bed * 10 ** (DUCK_DB / 20))
        out.write(main)
        out.write(_trimmed(outro))
