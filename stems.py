"""Stems: a song's vocals, drums, bass and the rest, as the Demucs model
(htdemucs) separates them, for the edges a transition uses: the song's first
and last EDGE_SEC. Made once per sound fragment, kept with it in the bucket and
as _files rows in datanest (see db.STEM_FILE_TYPES), and loaded when a mix
names the songs by sound fragment.

Needs the optional torch and demucs packages (uv sync --extra stems); without
them there are no stems and Spectra mixes as before."""

import hashlib
import importlib.util
import logging
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass

import numpy as np
import soundfile as sf

from db import get_original_file, get_stem_files, insert_stem_files
from render import RENDER_SR, load_audio
from storage import download_to_temp, upload_file

logger = logging.getLogger("spectra.stems")

STEMS = ("vocals", "drums", "bass", "other")
EDGES = ("head", "tail")
EDGE_SEC = 45.0
MODEL = "htdemucs"
THREADS = int(os.environ.get("SPECTRA_STEM_THREADS", "4"))
OPUS_KBPS = 128
FFMPEG = os.environ.get("FFMPEG_PATH", "ffmpeg")
# Voice: where the vocal stem is at most this far below the edge's loudness,
# in blocks of this length; pauses shorter than the gap are bridged, runs
# shorter than the least are dropped.
VOICE_BELOW_DB = 20.0
VOICE_BLOCK_SEC = 0.25
VOICE_GAP_SEC = 0.5
VOICE_MIN_SEC = 0.5
NAME_RE = re.compile(r"^stem-(head|tail)-(vocals|drums|bass|other)-from-([0-9.]+)\.opus$")

_model = None


@dataclass
class EdgeStems:
    """The stems of one edge of a song: each (samples, 2) at RENDER_SR, starting
    at start_sec of the song's file."""
    start_sec: float
    parts: dict[str, np.ndarray]

    @property
    def end_sec(self) -> float:
        return self.start_sec + len(self.parts["vocals"]) / RENDER_SR

    def covers(self, t0: float, t1: float) -> bool:
        return self.start_sec <= t0 and t1 <= self.end_sec

    def at(self, name: str, t0: float, n: int) -> np.ndarray:
        """n samples of a stem from t0 seconds of the file (zeros outside)."""
        part = self.parts[name]
        i = int(round((t0 - self.start_sec) * RENDER_SR))
        out = np.zeros((n, 2))
        lo, hi = max(i, 0), min(i + n, len(part))
        if hi > lo:
            out[lo - i:hi - i] = part[lo:hi]
        return out

    def vocal_segments(self, offset: float = 0.0) -> list[dict]:
        """Where the voice is, as analysis.vocal_segments gives it: [start, end]
        seconds from `offset` of the file."""
        block = int(VOICE_BLOCK_SEC * RENDER_SR)
        song = sum(self.parts.values())
        n = len(song) // block

        def levels(x: np.ndarray) -> np.ndarray:
            return 10 * np.log10((x[:n * block] ** 2).mean(axis=1).reshape(n, block).mean(axis=1) + 1e-12)

        loud = levels(self.parts["vocals"]) > 10 * np.log10(np.mean(song ** 2) + 1e-12) - VOICE_BELOW_DB
        runs, start = [], None
        for i, on in enumerate(np.append(loud, False)):
            if on and start is None:
                start = i
            elif not on and start is not None:
                runs.append([start * VOICE_BLOCK_SEC, i * VOICE_BLOCK_SEC])
                start = None
        merged = []
        for run in runs:
            if merged and run[0] - merged[-1][1] < VOICE_GAP_SEC:
                merged[-1][1] = run[1]
            else:
                merged.append(run)
        base = self.start_sec - offset
        return [{"start": round(base + s, 3), "end": round(base + e, 3)} for s, e in merged if e - s >= VOICE_MIN_SEC]


def available() -> bool:
    return importlib.util.find_spec("torch") is not None and importlib.util.find_spec("demucs") is not None


def _get_model():
    global _model
    if _model is None:
        from demucs.pretrained import get_model
        _model = get_model(MODEL)
        _model.eval()
    return _model


def separate(audio: np.ndarray) -> dict[str, np.ndarray]:
    """Stems of (samples, 2) audio at RENDER_SR, each the same shape."""
    import torch
    from demucs.apply import apply_model
    torch.set_num_threads(THREADS)
    model = _get_model()
    with torch.no_grad():
        out = apply_model(model, torch.from_numpy(audio.T.astype(np.float32).copy())[None], device="cpu",
                          shifts=0, split=True, overlap=0.25, progress=False)[0].numpy()
    return {name: out[model.sources.index(name)].T.astype(np.float64) for name in STEMS}


def _edge_start(edge: str, duration: float) -> float:
    return 0.0 if edge == "head" else max(0.0, duration - EDGE_SEC)


def make_and_store(sound_fragment_id: str, path: str, edges: tuple[str, ...] = EDGES) -> dict[str, EdgeStems]:
    """Separate the song's edges (its file at `path`), keep the stems with the
    sound fragment, and return them."""
    original = get_original_file(sound_fragment_id)
    if original is None:
        raise FileNotFoundError(f"no original file in _files for SF={sound_fragment_id}")
    key, slug = original
    audio = load_audio(path)
    duration = len(audio) / RENDER_SR
    made, rows = {}, []
    with tempfile.TemporaryDirectory(prefix="spectra_stems_") as tmp:
        for edge in edges:
            start = _edge_start(edge, duration)
            i = int(round(start * RENDER_SR))
            parts = separate(audio[i:i + int(EDGE_SEC * RENDER_SR)])
            made[edge] = EdgeStems(start, parts)
            for name, part in parts.items():
                wav, opus = os.path.join(tmp, f"{edge}-{name}.wav"), os.path.join(tmp, f"{edge}-{name}.opus")
                sf.write(wav, part, RENDER_SR, subtype="FLOAT")
                subprocess.run([FFMPEG, "-v", "error", "-y", "-i", wav, "-c:a", "libopus", "-b:a", f"{OPUS_KBPS}k",
                                opus], check=True)
                with open(opus, "rb") as f:
                    sha256 = hashlib.sha256(f.read()).hexdigest()
                file_key = f"{key}.stem-{edge}-{name}.opus"
                upload_file(opus, file_key, "audio/ogg")
                rows.append({"stem": name, "file_key": file_key, "name": f"stem-{edge}-{name}-from-{start:.3f}.opus",
                             "slug": f"{slug}-stem-{edge}-{name}", "sha256": sha256})
    insert_stem_files(sound_fragment_id, rows)
    logger.info("Stems of SF=%s stored: %s", sound_fragment_id, ", ".join(edges))
    return made


def load(sound_fragment_id: str, only_edge: str | None = None) -> dict[str, EdgeStems]:
    """The stored stems of a sound fragment, per edge that has all four."""
    found: dict[str, dict] = {}
    for row in get_stem_files(sound_fragment_id):
        match = NAME_RE.match(row["name"] or "")
        if match:
            edge, name, start = match.groups()
            found.setdefault(edge, {"start": float(start), "keys": {}})["keys"][name] = row["file_key"]
    out = {}
    for edge, info in found.items():
        if only_edge and only_edge != edge:
            continue
        if set(info["keys"]) != set(STEMS):
            continue
        parts = {}
        for name, file_key in info["keys"].items():
            local = download_to_temp(file_key)
            try:
                parts[name] = load_audio(local)
            finally:
                os.remove(local)
        n = min(len(p) for p in parts.values())
        out[edge] = EdgeStems(info["start"], {name: p[:n] for name, p in parts.items()})
    return out


def stored_edge(sound_fragment_id: str, edge: str) -> EdgeStems | None:
    """Live shows can reuse an existing edge, never run Demucs on the clock."""
    try:
        return load(sound_fragment_id, edge).get(edge)
    except Exception as e:
        logger.warning("Cannot reuse stored %s of SF=%s: %s", edge, sound_fragment_id, e)
        return None


def for_mix(sound_fragment_id: str, path: str, edge: str, progress=lambda step: None) -> EdgeStems | None:
    """One edge's stems: the stored ones, else made now (and stored); None if
    stems cannot be had (no torch/demucs, or anything failing: the mix then goes
    on without them)."""
    if not available():
        return None
    try:
        stored = load(sound_fragment_id).get(edge)
        if stored is not None:
            return stored
        progress("AI is separating a song into vocals, drums, bass and the rest")
        return make_and_store(sound_fragment_id, path, (edge,))[edge]
    except Exception as e:
        logger.warning("Stems of SF=%s (%s) not available, mixing without them: %s", sound_fragment_id, edge, e)
        return None
