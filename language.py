"""Sung language: Whisper listens to the isolated vocals of a song's most sung
windows. A language is named only when every window agrees and Whisper is sure;
otherwise the song is "unknown". Whisper names languages, not their variants
(Portuguese, not Brazilian or European Portuguese).

Needs the stems extra (torch, demucs, faster-whisper); without it there is no
language."""

import importlib.util
import io
import json
import logging
import os
import subprocess
import sys

import numpy as np
from scipy import signal

import stems
from analysis import EMBEDDING_HOP_SEC, EMBEDDING_SR, VOICE_THRESHOLD, _load_mono, get_model_bundle
from render import RENDER_SR, load_audio

logger = logging.getLogger("spectra.language")

MODEL = os.environ.get("SPECTRA_WHISPER_MODEL", "large-v3-turbo")
# The least mean probability over the windows for a language to be named.
MIN_CONFIDENCE = float(os.environ.get("SPECTRA_LANGUAGE_MIN_CONFIDENCE", "0.8"))
WINDOW_SEC = 30.0  # what Whisper hears at once
WINDOWS = 3
MIN_VOICE_SEC = 6.0  # a window with less singing than this is not listened to
# A vocal stem this far below the window's loudness is leakage, not a voice.
VOCALS_BELOW_DB = 20.0
# Vocals in which the speech detector (Silero) finds less than this are synths
# or leakage, from which Whisper would invent words, mostly English ones.
MIN_SPEECH_SEC = 5.0

# Seconds Whisper may take over a song, its loading included.
TIMEOUT_SEC = 600.0


def available() -> bool:
    return stems.available() and importlib.util.find_spec("faster_whisper") is not None


def _hear(windows: list[np.ndarray]) -> list[dict[str, float]]:
    """Each window's language probabilities, from Whisper in a process of its own
    (see hear_language.py)."""
    data = io.BytesIO()
    np.savez(data, *windows)
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hear_language.py")
    done = subprocess.run([sys.executable, script, MODEL, str(stems.THREADS)], input=data.getvalue(),
                          capture_output=True, timeout=TIMEOUT_SEC)
    if done.returncode:
        raise RuntimeError(f"Whisper ended with {done.returncode}: {done.stderr.decode(errors='replace')[-300:]}")
    return json.loads(done.stdout)


def _sung_windows(path: str) -> list[float]:
    """Start times (s) of up to WINDOWS non-overlapping windows with the most voice."""
    models = get_model_bundle()
    audio, _ = _load_mono(path, sample_rate=EMBEDDING_SR)
    probs = models.voice_model(models.embedding_model(audio))[:, models.voice_labels.index("voice")]
    voiced = (probs >= VOICE_THRESHOLD).astype(int)
    size = max(1, int(WINDOW_SEC / EMBEDDING_HOP_SEC))
    least = MIN_VOICE_SEC / EMBEDDING_HOP_SEC
    starts = []
    while len(starts) < WINDOWS and len(voiced):
        counts = [voiced[i:i + size].sum() for i in range(max(1, len(voiced) - size + 1))]
        best = int(np.argmax(counts))
        if counts[best] < least:
            break
        starts.append(best * EMBEDDING_HOP_SEC)
        # Spent: no later window may overlap this one.
        voiced[max(0, best - size + 1):best + size] = 0
    return sorted(starts)


def _vocals_16k(audio: np.ndarray, start: float) -> np.ndarray | None:
    """The window's vocals, mono at 16 kHz; None if there is hardly a voice."""
    i = int(start * RENDER_SR)
    window = audio[i:i + int(WINDOW_SEC * RENDER_SR)]
    vocals = stems.separate(window)["vocals"]
    if np.mean(vocals ** 2) <= np.mean(window ** 2) * 10 ** (-VOCALS_BELOW_DB / 10):
        return None
    mono = signal.resample_poly(vocals.mean(axis=1), EMBEDDING_SR, RENDER_SR).astype(np.float32)
    from faster_whisper.vad import get_speech_timestamps
    speech = sum(t["end"] - t["start"] for t in get_speech_timestamps(mono))
    return mono if speech >= MIN_SPEECH_SEC * EMBEDDING_SR else None


def _verdict(heard: list[dict[str, float]]) -> dict:
    """From each window's language probabilities: {"status", "code", "confidence"}."""
    if not heard:
        return {"status": "no_vocals", "code": None, "confidence": None}
    # Whisper splits Norwegian into Bokmal ("no") and Nynorsk ("nn").
    heard = [dict(p) for p in heard]
    for p in heard:
        if "nn" in p:
            p["no"] = p.get("no", 0.0) + p.pop("nn")
    mean = {code: sum(p.get(code, 0.0) for p in heard) / len(heard) for code in set().union(*heard)}
    code = max(mean, key=mean.get)
    sure = mean[code] >= MIN_CONFIDENCE and all(max(p, key=p.get) == code for p in heard)
    return {"status": "detected" if sure else "unknown", "code": code if sure else None,
            "confidence": round(float(mean[code]), 3)}


def detect(path: str) -> dict | None:
    """The sung language of the song at `path`, as _verdict gives it; None if it
    cannot be told (no torch/demucs/faster-whisper, or anything failing: the
    analysis then goes on without it)."""
    if not available():
        return None
    try:
        starts = _sung_windows(path)
        sung = []
        if starts:
            audio = load_audio(path)
            sung = [vocals for start in starts if (vocals := _vocals_16k(audio, start)) is not None]
            del audio
        return _verdict(_hear(sung) if sung else [])
    except Exception as e:
        logger.warning("Language of %s not detected: %s", path, e)
        return None
