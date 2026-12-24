"""Clips for live party shows (live.py): the end of song A into the start of
song C, or the start of C alone, optionally with the DJ's speech.

Short live remarks get a beat-aligned window chosen for the speech. Long
announcements and transitions without room for every word use a speech bridge.
Voice modes:
- over: the voice is inside the transition;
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
from scipy import signal

from dsp import highpass
from mixer import DJ_OVER_MUSIC, NoFit, allows
from render import RENDER_SR, crossfade, limit_peaks, load_audio, transition_bounds, transition_clip

VOICE_MODES = ("over", "between")
# Fixed bed gain for bulletins. Live DJ speech uses the adaptive margin below.
DUCK_DB = -10.0
DJ_MARGIN_DB = 12.0
# The music's level under the voice in a dj_over_music mix: quieter, but clearly heard.
MUSIC_UNDER_DB = -12.0
SPEECH_BAND_DB = -5.0
MAX_BLEND_SEC = 12.0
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


def _duck_amount(n: int, start: int, end: int, from_start: bool, sr: int = RENDER_SR) -> np.ndarray:
    """Raised cosine attack and release, holding at one across every syllable."""
    amount = np.zeros(n)
    attack = 0 if from_start else min(start, round(DUCK_ATTACK_SEC * sr))
    release = min(n - end, round(DUCK_RELEASE_SEC * sr))
    if attack:
        amount[start - attack:start] = (1 - np.cos(np.linspace(0, np.pi, attack))) / 2
    amount[0 if from_start else start:end] = 1
    amount[end:end + release] = (1 + np.cos(np.linspace(0, np.pi, release))) / 2
    return amount


def duck_gain(n: int, voice_start: float, voice_end: float, from_start: bool = False,
              sr: int = RENDER_SR) -> np.ndarray:
    """Fixed-depth duck for callers that only have timing, without a recording."""
    start = min(n, max(0, round(voice_start * sr)))
    end = min(n, max(start, round(voice_end * sr)))
    return 10 ** (_duck_amount(n, start, end, from_start, sr) * DUCK_DB / 20)


def _speech_mix(music: np.ndarray, voice: np.ndarray, at: float, from_start: bool = False,
                under_db: float | None = None) -> np.ndarray:
    """Make room for an already leveled voice. Measure the actual overlap
    after the voice gain cap. Hold the duck through pauses so a loud beat
    cannot bring the music back between words."""
    i = round(at * RENDER_SR)
    if i < 0 or i + len(voice) > len(music):
        raise ValueError("the clip must contain the entire DJ recording")
    if not len(voice):
        raise ValueError("empty DJ recording")
    if under_db is not None:
        out = music * 10 ** (_duck_amount(len(music), i, i + len(voice), from_start) * under_db / 20)[:, None]
        out[i:i + len(voice)] += voice
        return out
    bed = music[i:i + len(voice)]
    # One attenuation for the phrase. Use the loudest 200 ms of music against
    # active speech, so a quiet intro cannot disguise a loud chorus.
    block = RENDER_SR // 5
    starts = np.arange(0, len(bed), block)
    counts = np.diff(np.append(starts, len(bed)))

    def levels(samples):
        power = np.add.reduceat(np.mean(samples ** 2, axis=1), starts) / counts
        return 10 * np.log10(power + 1e-12)

    speech = levels(voice)
    # Protect quieter words too, but do not chase breaths or gaps.
    active = speech >= speech.max() + LOUDNESS_RELATIVE_GATE_DB
    active &= counts >= min(block // 2, len(voice))
    reference = np.percentile(speech[active], 10) if active.any() else speech.max()
    depth = min(-DJ_MARGIN_DB, reference - levels(bed).max() - DJ_MARGIN_DB)
    amount = _duck_amount(len(music), i, i + len(voice), from_start)
    # Carve the speech band out of the music only. The TTS remains untouched.
    sos = signal.butter(2, [250, 4500], btype="bandpass", fs=RENDER_SR, output="sos")
    band = signal.sosfiltfilt(sos, music, axis=0, padlen=min(15, len(music) - 1))
    out = music - band * ((1 - 10 ** (SPEECH_BAND_DB / 20)) * amount[:, None])
    out *= 10 ** (amount[:, None] * depth / 20)
    out[i:i + len(voice)] += voice
    return out


def _voice_info(mode: str, start: float, voice: np.ndarray) -> dict:
    return {"mode": mode, "start_sec": round(start, 3), "end_sec": round(start + len(voice) / RENDER_SR, 3)}


def _voiced_transition(plan: dict, path_a: str, path_c: str, voice: np.ndarray, mode: str, keylock: bool,
                       stems: dict | None, earliest_a_sec: float, gain: float = 1.0,
                       under_db: float | None = None) -> tuple[np.ndarray, dict]:
    """The plan's transition with the voice laid into it (see the module doc),
    the clip widened into A (not before earliest_a_sec) and C where the voice
    needs more room than it has."""
    bounds = transition_bounds(plan, keylock=keylock)
    length = len(voice) / RENDER_SR
    if mode == "over":
        at = plan.get("dj_start_sec", (bounds["duration_sec"] - length) / 2)
    else:
        at = float(plan["a"]["stop_sec"]) - bounds["a_start_sec"] - VOICE_OVERLAP_SEC
    lead, tail = SEAM_SEC + DUCK_ATTACK_SEC, DUCK_RELEASE_SEC + SEAM_SEC
    before = min(max(0.0, lead - at), max(0.0, bounds["a_start_sec"] - earliest_a_sec))
    at = max(at + before, lead)
    after = max(0.0, at + length + tail - bounds["duration_sec"] - before)
    clip = transition_clip(plan, path_a, path_c, keylock, stems, before, after)
    expected = sum(round(seconds * RENDER_SR) for seconds in (bounds["duration_sec"], before, after))
    if len(clip) < expected:
        raise NoFit("songs too short for DJ transition")
    # A quiet instrumental break under the DJ should not pull down the voice.
    target = loudness_db(clip)
    voice = leveled(voice, target) * gain
    out = _speech_mix(clip, voice, at, under_db=under_db)
    info = {"a_start_sec": (round(bounds["a_start_sec"] * RENDER_SR) - round(before * RENDER_SR)) / RENDER_SR,
            "duration_sec": len(clip) / RENDER_SR,
            "c_resume_sec": bounds["c_resume_sec"] + round(after * RENDER_SR) / RENDER_SR,
            "voice": _voice_info(mode, at, voice)}
    return out, info


def _voice_then_c(c_audio: np.ndarray, voice: np.ndarray, gain: float = 1.0,
                  tail: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """The DJ carries the transition. A fades away under the first words,
    C enters under the last. Even very short songs leave every word intact."""
    sr = RENDER_SR
    lead = min(round(BETWEEN_C_LEAD_SEC * sr), len(voice) // 2, len(c_audio) // 2)
    overlap = min(round(VOICE_OVERLAP_SEC * sr), len(voice) // 2)
    start = max(0, len(tail) - overlap) if tail is not None else 0
    end = start + len(voice)
    c0 = end - lead
    n = min(len(c_audio), lead + round((DUCK_RELEASE_SEC + SEAM_SEC) * sr))
    music = np.zeros((c0 + n, 2))
    if tail is not None:
        music[:len(tail)] = tail
        fade = min(round(C_FADE_IN_SEC * sr), len(tail))
        music[len(tail) - fade:len(tail)] *= np.linspace(1, 0, fade)[:, None]
    music[c0:] = c_audio[:n]
    fade = min(int(C_FADE_IN_SEC * sr), n)
    music[c0:c0 + fade] *= np.linspace(0, 1, fade)[:, None]
    voice = leveled(voice, loudness_db(c_audio[:int(C_LOUDNESS_SEC * sr)])) * gain
    out = _speech_mix(music, voice, start / sr, from_start=start == 0)
    return out, {"duration_sec": len(out) / sr, "c_resume_sec": n / sr,
                 "voice": _voice_info("between", start / sr, voice)}


def live_bridge(a_audio: np.ndarray, c_audio: np.ndarray, earliest: int,
                voice: np.ndarray | None) -> tuple[np.ndarray, dict]:
    """Bounded live fallback using only the uncommitted int16 tail and head."""
    sr = RENDER_SR
    n = min(2 * sr, max(0, len(a_audio) - earliest))
    tail = a_audio[len(a_audio) - n:].astype(float) / 32767
    if voice is not None:
        clip, info = _voice_then_c(c_audio, voice, tail=tail)
        info["strategy"] = "dj_bridge"
    else:
        clip = crossfade(tail, c_audio)
        n = len(clip)
        info = {"strategy": "crossfade", "duration_sec": n / sr, "c_resume_sec": n / sr}
    info["a_start_sec"] = (len(a_audio) - n) / sr
    return limit_peaks(clip), info


def _over_intro(c_audio: np.ndarray, voice: np.ndarray) -> tuple[np.ndarray, dict]:
    """C from its start, ducked under the voice, and rising once it has ended."""
    sr = RENDER_SR
    length = len(voice) / sr
    total = INTRO_VOICE_AT_SEC + length + DUCK_RELEASE_SEC + SEAM_SEC
    if length > MAX_BLEND_SEC or len(c_audio) < round(total * sr):
        return _voice_then_c(c_audio, voice)
    clip = c_audio[:int(round(total * sr))]
    voice = leveled(voice, loudness_db(c_audio[:int(C_LOUDNESS_SEC * sr)]))
    out = _speech_mix(clip, voice, INTRO_VOICE_AT_SEC, from_start=True)
    return out, {"duration_sec": len(out) / sr, "c_resume_sec": len(clip) / sr,
                 "voice": _voice_info("over", INTRO_VOICE_AT_SEC, voice)}


def music_bridge(c_audio: np.ndarray, voice: np.ndarray, tail: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """dj_over_music without a planned mix, for any length of speech: A's tail
    (if any) crossfades into C from its start, which stays audible under the
    voice and rises once it has ended. info has no a_start_sec: with a tail,
    its last crossfade_sec are in the clip."""
    sr = RENDER_SR
    i = round(DUCK_ATTACK_SEC * sr)
    total = i + len(voice) + round((DUCK_RELEASE_SEC + SEAM_SEC) * sr)
    head = c_audio[:total]
    music = np.zeros((total, 2))
    music[:len(head)] = head
    n = min(2 * sr, len(tail), len(head) // 2) if tail is not None else 0
    if n:
        music[:n] = crossfade(tail[-n:], head)
    # As loud as the music it goes over, so a loud part late in a long speech does not cover it.
    voice = leveled(voice, loudness_db(music[i:i + len(voice)]))
    out = _speech_mix(music, voice, i / sr, under_db=MUSIC_UNDER_DB)
    return limit_peaks(out), {"duration_sec": total / sr, "c_resume_sec": len(head) / sr, "crossfade_sec": n / sr,
                              "strategy": DJ_OVER_MUSIC, "voice": _voice_info("over", i / sr, voice)}


def voice_over_end(tail: np.ndarray, voice: np.ndarray, level_db: float | None) -> tuple[np.ndarray, int, dict]:
    """A voice alone as dj_over_music: laid over the end of the song before it,
    of which `tail` is the part not yet played. Returns the clip, where in the
    tail it starts (sample) and its info. A tail shorter than the speech leaves
    the rest of the voice alone."""
    sr = RENDER_SR
    i = round(DUCK_ATTACK_SEC * sr)
    total = i + len(voice) + round((DUCK_RELEASE_SEC + SEAM_SEC) * sr)
    start = max(0, len(tail) - total)
    music = np.zeros((total, 2))
    music[:len(tail) - start] = tail[start:]
    # The song's level, or that of the end under the voice where it is louder.
    levels = [level for level in (level_db, loudness_db(music[i:i + len(voice)])) if level is not None]
    voice = leveled(voice, max(levels, default=None))
    out = _speech_mix(music, voice, i / sr, under_db=MUSIC_UNDER_DB)
    return limit_peaks(out), start, {"duration_sec": total / sr, "c_resume_sec": 0.0, "strategy": DJ_OVER_MUSIC,
                                     "voice": _voice_info("over", i / sr, voice)}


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


def intro_clip(c_audio: np.ndarray | None, voice: np.ndarray | None, mode: str | None,
               allowed: frozenset[str] | None = None) -> tuple[np.ndarray, dict]:
    """Render from the decoded song so a live intro needs only one read. With a
    list of allowed mix types, dj_over_music if listed, else the voice goes over
    C only where dj_blend is listed, and before it where not."""
    if voice is None:
        return np.zeros((0, 2)), {"duration_sec": 0.0, "c_resume_sec": 0.0}
    if c_audio is None:
        raise ValueError("missing intro audio")
    if allowed is not None and DJ_OVER_MUSIC in allowed:
        clip, info = music_bridge(c_audio, voice)
        del info["crossfade_sec"]
        return clip, info
    before = mode == "between" or not allows(allowed, "dj_blend")
    clip, info = _voice_then_c(c_audio, voice) if before else _over_intro(c_audio, voice)
    return limit_peaks(clip), info


def dj_clip(path_c: str, path_a: str | None = None, plan: dict | None = None, voice_path: str | None = None,
            voice_mode: str | None = None, keylock: bool = True, stems: dict | None = None,
            earliest_a_sec: float = 0.0, *, voice: np.ndarray | None = None,
            under_db: float | None = None) -> tuple[np.ndarray, dict]:
    """The clip (stereo float at RENDER_SR, peak limited) and its info (see the
    module doc). With A, `plan` is the transition to render, the voice (if any)
    laid into it with A used no earlier than earliest_a_sec. Without A and
    without voice there is no clip: it is empty, and C plays from its start
    (c_resume_sec 0)."""
    if voice is None and voice_path:
        voice = load_audio(voice_path)
    if voice is not None and not len(voice):
        raise ValueError(f"the voice file {voice_path} has no audio")
    if path_a:
        if plan is None:
            raise ValueError("a transition plan is needed")
        if voice is None:
            clip = transition_clip(plan, path_a, path_c, keylock, stems)
            info = transition_bounds(plan, keylock=keylock)
        else:
            clip, info = _voiced_transition(plan, path_a, path_c, voice, voice_mode, keylock, stems, earliest_a_sec,
                                            under_db=under_db)
    else:
        return intro_clip(load_audio(path_c) if voice is not None else None, voice, voice_mode)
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
            if plan is not None:
                clip, info = _voiced_transition(plan, path_a, path_c, voices[-1], "over", True,
                                                stems, resume / sr, gains[-1])
                start = round(info["a_start_sec"] * sr)
                if start < resume:
                    raise ValueError("transition overlaps the opening voice")
                out.write(load_audio(path_a)[resume:start])
                entry = offset / sr + plan["a"]["mix_start_sec"] + plan["c"].get("delay_sec", 0)
                c = load_audio(path_c)
            else:
                a = load_audio(path_a)
                start = max(resume, len(a) - 2 * sr)
                out.write(a[resume:start])
                c = load_audio(path_c)
                clip, info = _voice_then_c(c, voices[-1], gains[-1], tail=a[start:])
                entry = out.tell() / sr + info["duration_sec"] - info["c_resume_sec"]
        else:
            c = load_audio(path_c)
            if len(voices) == 2:
                target = loudness_db(c[:int(C_LOUDNESS_SEC * sr)])
                out.write(limit_peaks(leveled(voices[0], target) * gains[0]))
            clip, info = _voice_then_c(c, voices[-1], gains[-1])
            entry = out.tell() / sr + info["duration_sec"] - info["c_resume_sec"]
        resume = round(info["c_resume_sec"] * sr)
        if not len(c) or not 0 <= resume <= len(c):
            raise ValueError("transition past the end of C")
        out.write(limit_peaks(clip))
        out.write(c[resume:])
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


def plan_stretch(plan: dict | None) -> tuple[float, str]:
    if plan is None:
        return 1.0, "none"
    if plan["a"].get("ramp"):
        return plan["a"]["ramp"]["rate"], "ramp"
    hold = plan["a"].get("hold")
    if hold and hold["kind"] == "pad":
        return round(hold["duration_sec"] / (hold["to_sec"] - hold["from_sec"]), 4), "pad"
    rate = plan["c"]["playback_rate"]
    return (rate, "rate") if abs(rate - 1.0) > 1e-3 else (1.0, "none")
