import json
import os
import subprocess
import tempfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import essentia
import essentia.standard as es
import numpy as np
from scipy import signal

essentia.log.infoActive = False
essentia.log.warningActive = False

from check_metadata import scan_file as scan_metadata_for_ai_tags

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
FFMPEG_PATH = os.environ.get("FFMPEG_PATH", "ffmpeg")


def _transcode_to_wav(path: str) -> str:
    fd, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    subprocess.run(
        [FFMPEG_PATH, "-y", "-i", path, wav_path],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return wav_path


def _load_mono(path: str, sample_rate: int | None = None) -> tuple[np.ndarray, int]:
    """Load mono audio via a normalized WAV, always transcoded through system
    ffmpeg first. Essentia's bundled decoder can't handle some codecs (e.g.
    Opus) — and a MonoLoader that fails to configure corrupts memory in its
    own cleanup path rather than just raising, so it must never even be
    constructed against a file it might not decode."""
    wav_path = _transcode_to_wav(path)
    try:
        kwargs = {"sampleRate": sample_rate} if sample_rate else {}
        loader = es.MonoLoader(filename=wav_path, **kwargs)
        return loader(), int(loader.paramValue("sampleRate"))
    finally:
        os.remove(wav_path)

EMBEDDING_MODEL = os.path.join(MODELS_DIR, "discogs-effnet-bs64-1.pb")
GENRE_MODEL = os.path.join(MODELS_DIR, "genre_discogs400-discogs-effnet-1.pb")
GENRE_LABELS_FILE = os.path.join(MODELS_DIR, "genre_discogs400-discogs-effnet-1.json")

# mood name -> (model file, label for the "positive" class in that head's json)
MOOD_MODELS = {
    "happy": "mood_happy-discogs-effnet-1",
    "sad": "mood_sad-discogs-effnet-1",
    "relaxed": "mood_relaxed-discogs-effnet-1",
    "aggressive": "mood_aggressive-discogs-effnet-1",
    "party": "mood_party-discogs-effnet-1",
}
DANCEABILITY_MODEL = "danceability-discogs-effnet-1"
VOICE_MODEL = "voice_instrumental-discogs-effnet-1"
EMBEDDING_SR = 16000
# TensorflowPredictEffnetDiscogs defaults: 128-frame patches, 62-frame hop, 256-sample frame hop at 16 kHz.
EMBEDDING_PATCH_SEC = 128 * 256 / EMBEDDING_SR
EMBEDDING_HOP_SEC = 62 * 256 / EMBEDDING_SR
VOICE_THRESHOLD = 0.5
EDGE_GENRES = 20


def load_labels(model_name: str) -> list[str]:
    with open(os.path.join(MODELS_DIR, f"{model_name}.json")) as f:
        return json.load(f)["classes"]


class ModelBundle:
    """All TF graphs + label sets, built once and reused across analyze() calls."""

    def __init__(self):
        self.embedding_model = es.TensorflowPredictEffnetDiscogs(
            graphFilename=EMBEDDING_MODEL, output="PartitionedCall:1"
        )

        self.genre_labels = load_labels("genre_discogs400-discogs-effnet-1")
        self.genre_model = es.TensorflowPredict2D(
            graphFilename=GENRE_MODEL,
            input="serving_default_model_Placeholder",
            output="PartitionedCall:0",
        )

        self.mood_labels = {}
        self.mood_models = {}
        for mood_name, model_name in MOOD_MODELS.items():
            self.mood_labels[mood_name] = load_labels(model_name)
            self.mood_models[mood_name] = es.TensorflowPredict2D(
                graphFilename=os.path.join(MODELS_DIR, f"{model_name}.pb"),
                output="model/Softmax",
            )

        self.dance_labels = load_labels(DANCEABILITY_MODEL)
        self.dance_model = es.TensorflowPredict2D(
            graphFilename=os.path.join(MODELS_DIR, f"{DANCEABILITY_MODEL}.pb"),
            output="model/Softmax",
        )

        self.voice_labels = load_labels(VOICE_MODEL)
        self.voice_model = es.TensorflowPredict2D(
            graphFilename=os.path.join(MODELS_DIR, f"{VOICE_MODEL}.pb"),
            output="model/Softmax",
        )


_bundle: ModelBundle | None = None


def get_model_bundle() -> ModelBundle:
    global _bundle
    if _bundle is None:
        _bundle = ModelBundle()
    return _bundle


def classify_genre_mood(path: str, models: ModelBundle) -> dict:
    # Discogs-EffNet embedding model expects mono 16kHz audio.
    audio_16k, _ = _load_mono(path, sample_rate=16000)
    embeddings = models.embedding_model(audio_16k)

    genre_scores = np.mean(models.genre_model(embeddings), axis=0)
    top_idx = np.argsort(genre_scores)[::-1][:5]
    top_genres = [
        {"genre": models.genre_labels[i], "score": round(float(genre_scores[i]), 3)}
        for i in top_idx
    ]

    moods = {}
    for mood_name, model in models.mood_models.items():
        labels = models.mood_labels[mood_name]
        scores = np.mean(model(embeddings), axis=0)
        moods[mood_name] = round(float(scores[labels.index(mood_name)]), 3)

    dance_scores = np.mean(models.dance_model(embeddings), axis=0)
    danceability = round(float(dance_scores[models.dance_labels.index("danceable")]), 3)

    return {
        "top_genres": top_genres,
        "moods": moods,
        "danceability": danceability,
    }


def analyze(path: str) -> dict:
    models = get_model_bundle()
    audio, sample_rate = _load_mono(path)

    duration = len(audio) / sample_rate

    rhythm_extractor = es.RhythmExtractor2013(method="multifeature")
    bpm, beats, beats_confidence, _, beats_intervals = rhythm_extractor(audio)

    key_extractor = es.KeyExtractor()
    key, scale, key_strength = key_extractor(audio)

    loudness = es.Loudness()(audio)

    result = {
        "file": path,
        "duration_sec": round(duration, 2),
        "bpm": round(float(bpm), 2),
        "beats_confidence": round(float(beats_confidence), 3),
        "key": key,
        "scale": scale,
        "key_strength": round(float(key_strength), 3),
        "loudness": round(float(loudness), 2),
    }
    result.update(classify_genre_mood(path, models))

    # Metadata-only check (e.g. Suno embeds a "made with suno" comment tag).
    # NOTE: this is a weak signal — tags are trivially stripped or forged by
    # re-encoding, so a "clean" result does NOT mean the track is human-made,
    # it only means no AI-generation tag was found in this file's metadata.
    metadata_scan = scan_metadata_for_ai_tags(path)
    result["ai_generated_metadata_check"] = {
        "suspected_ai_generated": bool(metadata_scan["suspect_hits"]),
        "evidence": metadata_scan["suspect_hits"],
        "caveat": "metadata-only signal; absence does not prove human authorship",
    }

    return result


SPECTRAL_MAP_SR = 44100
SPECTRAL_MAP_FRAME_SIZE = 2048
SPECTRAL_MAP_HOP_SIZE = 1024
LOW_ONSET_CUTOFF_HZ = 150.0
LOW_ATTACK_BAND_HZ = (35.0, 150.0)
SNARE_ATTACK_BAND_HZ = (1500.0, 6000.0)
ATTACK_HOP_SEC = 0.002
LOW_ONSET_HOP_SEC = 0.005
LOW_ONSET_RISE_DB = 10.0
LOW_ONSET_MIN_GAP_SEC = 0.1
CHROMA_HZ = (100.0, 5000.0)
# Bars are found from how much the chords of the beats before and after differ.
DOWNBEAT_WINDOW_BEATS = 4
BEATS_PER_BAR = 4
# The beat tracker's beats may sit well off the kicks, and its tempo be a little
# wrong, so the grid is fitted to the low-end attacks: the tempo within this
# share of the tracker's, searched in these steps. A tempo this close to a whole
# number is that number, if the whole one fits nearly (GRID_WHOLE_FOCUS) as well. The grid is trusted only where this share of the attacks
# agrees on it, and each part of the segment puts it within GRID_DRIFT_SEC.
GRID_TEMPO_RANGE = 0.03
GRID_TEMPO_STEP = 0.01
GRID_WHOLE_BPM = 0.15
GRID_WHOLE_FOCUS = 0.95
GRID_MIN_FOCUS = 0.5
GRID_DRIFT_SEC = 0.025
GRID_PARTS = 3
# Attacks this close together are one hit, when looking for the kick's place in the beat.
GRID_PEAK_SEC = 0.012
SNARE_PARITY_RATIO = 1.5

# (low_hz, high_hz) per band, covering 0..sr/2.
BAND_RANGES = {
    "sub": (20, 60),
    "bass": (60, 150),
    "low_mid": (150, 400),
    "mid": (400, 2000),
    "high_mid": (2000, 4000),
    "presence": (4000, 6000),
    "air": (6000, SPECTRAL_MAP_SR / 2),
}


def _segment_audio(audio: np.ndarray, segment: str, seconds: float, sr: int) -> np.ndarray:
    n = len(audio)
    seg_len = min(int(seconds * sr), n)
    if segment == "tail":
        return audio[n - seg_len:]
    if segment == "head":
        return audio[:seg_len]
    raise ValueError(f"segment must be 'tail' or 'head', got {segment!r}")


def _low_onsets(seg: np.ndarray, sr: int) -> np.ndarray:
    """Attack times (s, segment-relative) of sharp low-band hits (kicks): local
    peaks of the level rise over 10 ms that exceed LOW_ONSET_RISE_DB, at least
    LOW_ONSET_MIN_GAP_SEC apart."""
    low = es.LowPass(cutoffFrequency=LOW_ONSET_CUTOFF_HZ, sampleRate=sr)(seg)
    hop = int(LOW_ONSET_HOP_SEC * sr)
    n = len(low) // hop
    if n < 3:
        return np.zeros(0)
    energy = (low[:n * hop].reshape(n, hop).astype(np.float64) ** 2).mean(axis=1)
    level = 10 * np.log10(energy + 1e-12)
    rise = np.zeros(n)
    rise[1:-1] = level[2:] - level[:-2]
    gap = int(LOW_ONSET_MIN_GAP_SEC * sr / hop)
    onsets, last = [], -gap
    for i in range(1, n - 1):
        if rise[i] >= LOW_ONSET_RISE_DB and rise[i] >= rise[max(0, i - gap // 2):i + gap // 2 + 1].max() and i - last >= gap:
            onsets.append(i)
            last = i
    return np.asarray(onsets) * hop / sr


def _peak_phase(t: np.ndarray, weight: np.ndarray, period: float) -> float:
    """Where in the beat the attacks pile up most: the kick's own time, which the
    mean over every attack would pull towards the bass and the other hits."""
    bins = int(period / ATTACK_HOP_SEC)
    fold = np.bincount(((t / period) % 1 * bins).astype(int) % bins, weights=weight, minlength=bins)
    near = int(GRID_PEAK_SEC / ATTACK_HOP_SEC)
    around = np.arange(-near, near + 1)
    smooth = sum(np.roll(fold, k) * (near + 1 - abs(k)) for k in around)
    at = int(smooth.argmax())
    part = fold[(at + around) % bins]
    return ((at + 0.5 + float(part @ around / part.sum())) * period / bins) % period


def fit_grid(seg: np.ndarray, sr: int, bpm: float, beats: np.ndarray) -> tuple[float, np.ndarray, float, bool]:
    """(bpm, beats, focus, trusted): an even beat grid on the hits of the low end,
    near the tracker's tempo. Where no grid can be trusted, the tracker's own."""
    hop = int(ATTACK_HOP_SEC * sr)
    low = _band_level(seg.astype(np.float64), sr, LOW_ATTACK_BAND_HZ, hop)
    if bpm <= 0 or len(low) < 2 or low.max() <= 0:
        return bpm, beats, 0.0, False
    rise = np.maximum(0, np.diff(np.log(low + 1e-3 * low.max() + 1e-12), prepend=0))
    rise[0] = 0
    at = np.flatnonzero(rise > 0)
    t, weight = at * hop / sr, rise[at] ** 2  # squared: the kicks, not the rumble
    if not weight.sum():
        return bpm, beats, 0.0, False

    def fit(tempo: float, part: np.ndarray) -> complex:
        return complex(np.sum(weight[part] * np.exp(2j * np.pi * t[part] * tempo / 60)) / max(weight[part].sum(), 1e-12))

    every = np.ones(len(t), bool)
    tempos = np.arange(bpm * (1 - GRID_TEMPO_RANGE), bpm * (1 + GRID_TEMPO_RANGE), GRID_TEMPO_STEP)
    tempo = float(max(tempos, key=lambda x: abs(fit(x, every))))
    if (abs(tempo - round(tempo)) < GRID_WHOLE_BPM
            and abs(fit(round(tempo), every)) >= GRID_WHOLE_FOCUS * abs(fit(tempo, every))):
        tempo = float(round(tempo))
    whole = fit(tempo, every)
    period = 60 / tempo
    phase = _peak_phase(t, weight, period)
    drift = []
    for k in range(GRID_PARTS):
        part = (t >= k * t[-1] / GRID_PARTS) & (t <= (k + 1) * t[-1] / GRID_PARTS)
        if weight[part].sum() > 0.05 * weight.sum():  # a part without drums says nothing
            drift.append(abs(np.angle(fit(tempo, part) * np.conj(whole))) / (2 * np.pi) * period)
    trusted = bool(abs(whole) >= GRID_MIN_FOCUS and drift and max(drift) <= GRID_DRIFT_SEC)
    if not trusted:
        return bpm, beats, float(abs(whole)), False
    return tempo, np.arange(phase, len(seg) / sr, period), float(abs(whole)), True


def spectral_map(path: str, segment: str, seconds: float) -> dict:
    """Band-energy + rhythm time series for the given edge (head/tail) of a
    track, in the schema mixer.Track expects: per-frame band levels_db and
    rms_db, detected beats, low-band onsets, plus bpm/key/scale. All times
    (times/beats/low_onsets) are relative to the extracted segment, starting
    at 0 — segment_offset_sec is where that segment sits in the full file
    (0 for 'head'; full_duration - seconds for 'tail'), needed to convert a
    mix plan's times back to absolute positions in the original file."""
    sr = SPECTRAL_MAP_SR
    audio, _ = _load_mono(path, sample_rate=sr)
    seg = _segment_audio(audio, segment, seconds, sr)
    if len(seg) < SPECTRAL_MAP_FRAME_SIZE:
        raise ValueError(f"segment too short for analysis: {len(seg)} samples at sr={sr}")
    segment_offset_sec = (len(audio) - len(seg)) / sr if segment == "tail" else 0.0

    hop_sec = SPECTRAL_MAP_HOP_SIZE / sr
    windowing = es.Windowing(type="hann")
    spectrum = es.Spectrum()
    rms = es.RMS()

    n_bins = SPECTRAL_MAP_FRAME_SIZE // 2 + 1
    freqs = np.linspace(0, sr / 2, n_bins)
    band_bins = {name: np.where((freqs >= lo) & (freqs < hi))[0] for name, (lo, hi) in BAND_RANGES.items()}

    peaks = es.SpectralPeaks(orderBy="magnitude", magnitudeThreshold=1e-5, minFrequency=CHROMA_HZ[0],
                             maxFrequency=CHROMA_HZ[1], maxPeaks=60, sampleRate=sr)
    hpcp = es.HPCP(size=12, minFrequency=CHROMA_HZ[0], maxFrequency=CHROMA_HZ[1], sampleRate=sr)

    times, rms_db, chroma = [], [], []
    levels_db = {name: [] for name in BAND_RANGES}
    for i, frame in enumerate(es.FrameGenerator(seg, frameSize=SPECTRAL_MAP_FRAME_SIZE,
                                                 hopSize=SPECTRAL_MAP_HOP_SIZE, startFromZero=True)):
        spec = spectrum(windowing(frame))
        times.append(i * hop_sec)
        rms_db.append(20 * np.log10(rms(frame) + 1e-12))
        for name, bins in band_bins.items():
            energy = float(np.sum(spec[bins] ** 2)) if len(bins) else 0.0
            levels_db[name].append(10 * np.log10(energy + 1e-12))
        chroma.append(hpcp(*peaks(spec)))

    bpm, beats, beats_confidence, _, _ = es.RhythmExtractor2013(method="multifeature")(seg)

    bpm, beats, grid_focus, grid_trusted = fit_grid(seg, sr, float(bpm), np.asarray(beats, dtype=float))

    low_onsets = _low_onsets(seg, sr)

    key, scale, key_strength = es.KeyExtractor()(seg)

    snare_hop = int(ATTACK_HOP_SEC * sr)
    snare = _band_level(seg.astype(np.float64), sr, SNARE_ATTACK_BAND_HZ, snare_hop)
    downbeat, downbeat_sure = _downbeat(np.array(chroma), hop_sec, np.maximum(0, np.diff(snare, prepend=snare[0])),
                                        snare_hop / sr, float(bpm), np.asarray(beats, dtype=float))

    return {
        "segment": segment,
        "segment_offset_sec": round(segment_offset_sec, 4),
        "file_duration_sec": round(len(audio) / sr, 4),
        "hop_sec": round(hop_sec, 6),
        "times": [round(t, 4) for t in times],
        "bands": [{"name": name} for name in BAND_RANGES],
        "levels_db": {name: [round(v, 2) for v in vals] for name, vals in levels_db.items()},
        "rms_db": [round(v, 2) for v in rms_db],
        "beats": [round(float(b), 4) for b in beats],
        "beats_confidence": round(float(beats_confidence), 3),
        "low_onsets": [round(float(o), 4) for o in low_onsets],
        "bpm": round(float(bpm), 2),
        "key": key,
        "scale": scale,
        "key_strength": round(float(key_strength), 3),
        "grid_focus": round(grid_focus, 3),
        "grid_trusted": grid_trusted,
        "downbeat_sec": None if downbeat is None else round(downbeat, 4),
        "downbeat_confidence": round(downbeat_sure, 3),
    }


def _band_level(seg: np.ndarray, sr: int, band: tuple[float, float], hop: int) -> np.ndarray:
    """RMS of one frequency band per `hop` samples, lightly smoothed."""
    power = signal.sosfilt(signal.butter(2, band, btype="band", fs=sr, output="sos"), seg) ** 2
    n = len(power) // hop
    return signal.lfilter(np.ones(5) / 5, 1, np.sqrt(power[:n * hop].reshape(n, hop).mean(axis=1)))


def _downbeat(chroma: np.ndarray, hop_sec: float, snare: np.ndarray, snare_hop: float, bpm: float,
              beats: np.ndarray) -> tuple[float | None, float]:
    """(seconds, sureness 0..1) of a beat that begins a bar, on the grid at bpm
    phased on the detected beats (as mixer._beat_grid). Chords change on bar
    lines, so it is the place in the bar where the chroma of the beats before
    and after differ most; where a snare clearly hits every second beat, a bar
    begins on one of the beats between. Sureness is how far the best place is
    ahead of the next best."""
    if bpm <= 0 or len(beats) < 2:
        return None, 0.0
    period = 60 / bpm
    z = np.exp(2j * np.pi * (beats % period) / period).mean()
    grid = np.arange((np.angle(z) % (2 * np.pi)) / (2 * np.pi) * period, len(chroma) * hop_sec, period)
    w = DOWNBEAT_WINDOW_BEATS
    if len(grid) < 4 * w:
        return None, 0.0
    tone = []
    for b in grid:
        i0 = int(b / hop_sec)
        v = chroma[i0:max(i0 + 1, int((b + period) / hop_sec))].mean(axis=0)
        tone.append(v / (np.linalg.norm(v) + 1e-9))
    tone = np.array(tone)
    change, count = np.zeros(BEATS_PER_BAR), np.zeros(BEATS_PER_BAR)
    for i in range(w, len(tone) - w + 1):
        before, after = tone[i - w:i].mean(axis=0), tone[i:i + w].mean(axis=0)
        change[i % BEATS_PER_BAR] += 1 - before @ after / (np.linalg.norm(before) * np.linalg.norm(after) + 1e-9)
        count[i % BEATS_PER_BAR] += 1
    change /= np.maximum(count, 1)

    hits = np.array([snare[int(max(0.0, b - 0.03) / snare_hop):int((b + 0.05) / snare_hop)].sum() for b in grid])
    even, odd = hits[0::2].mean(), hits[1::2].mean()
    places = list(range(BEATS_PER_BAR))
    if max(even, odd) > SNARE_PARITY_RATIO * min(even, odd):
        places = [p for p in places if p % 2 == (1 if even > odd else 0)]
    ranked = sorted(places, key=lambda p: change[p], reverse=True)
    best = ranked[0]
    return float(grid[best]), float((change[best] - change[ranked[1]]) / (change[best] + 1e-9))


def beat_attacks(path: str, segment: str, seconds: float) -> dict:
    """How sharply the low end (kick, bass) and the snare range rise over the
    segment, finely enough (2 ms) to place a beat grid on the hits. The low end
    counts quiet hits too; in the snare range the loud ones stand out of the hats."""
    sr = SPECTRAL_MAP_SR
    audio, _ = _load_mono(path, sample_rate=sr)
    seg = _segment_audio(audio, segment, seconds, sr).astype(np.float64)
    hop = int(ATTACK_HOP_SEC * sr)
    low, snare = _band_level(seg, sr, LOW_ATTACK_BAND_HZ, hop), _band_level(seg, sr, SNARE_ATTACK_BAND_HZ, hop)
    low_rise = np.maximum(0, np.diff(np.log(low + 1e-3 * low.max() + 1e-12), prepend=0))
    low_rise[0] = 0
    return {"hop_sec": hop / sr, "low": low_rise, "snare": np.maximum(0, np.diff(snare, prepend=snare[0]))}


def _merge_segments(active: np.ndarray, hop: float, patch: float, limit: float) -> list[dict]:
    """[start, end] seconds of runs of active patches (patch i covers
    i*hop .. i*hop + patch), merged where they touch, clipped to [0, limit]."""
    segments = []
    for i in np.flatnonzero(active):
        start, end = i * hop, min(i * hop + patch, limit)
        if segments and start <= segments[-1]["end"]:
            segments[-1]["end"] = round(float(end), 3)
        else:
            segments.append({"start": round(float(start), 3), "end": round(float(end), 3)})
    return segments


def vocal_segments(path: str, segment: str, seconds: float) -> list[dict]:
    """Where vocals are in the head/tail segment (segment-relative seconds), from
    the voice/instrumental head on Discogs-EffNet embeddings, ~1 s resolution."""
    return edge_listen(path, segment, seconds)["vocals"]


def edge_listen(path: str, segment: str, seconds: float) -> dict:
    """What the Discogs-EffNet models hear in the head/tail segment, from one
    pass of the embedding model: "vocals" (as vocal_segments) and "music": the
    segment's EDGE_GENRES most likely genres (label: score), its moods, its
    danceability and its mean embedding (how it sounds, to compare songs by)."""
    models = get_model_bundle()
    audio, _ = _load_mono(path, sample_rate=EMBEDDING_SR)
    seg = _segment_audio(audio, segment, seconds, EMBEDDING_SR)
    embeddings = models.embedding_model(seg)
    probs = models.voice_model(embeddings)[:, models.voice_labels.index("voice")]
    vocals = _merge_segments(probs >= VOICE_THRESHOLD, EMBEDDING_HOP_SEC, EMBEDDING_PATCH_SEC, len(seg) / EMBEDDING_SR)
    genres = np.mean(models.genre_model(embeddings), axis=0)
    top = np.argsort(genres)[::-1][:EDGE_GENRES]
    moods = {name: round(float(np.mean(model(embeddings), axis=0)[models.mood_labels[name].index(name)]), 3)
             for name, model in models.mood_models.items()}
    dance = np.mean(models.dance_model(embeddings), axis=0)[models.dance_labels.index("danceable")]
    music = {
        "genres": {models.genre_labels[i]: round(float(genres[i]), 4) for i in top},
        "moods": moods,
        "danceability": round(float(dance), 3),
        "embedding": np.mean(embeddings, axis=0).astype(float).round(4).tolist(),
    }
    return {"vocals": vocals, "music": music}


def is_music(result: dict) -> bool:
    """Heuristic music-vs-speech verdict for pre-save gating.

    Uses Discogs top genre: labels under Non-Music---* (Spoken Word, Dialogue, …)
    mean the file is not a song. Tiny clips (<3s) are rejected as incomplete.
    """
    duration = float(result.get("duration_sec") or 0)
    if duration < 3.0:
        return False
    top = result.get("top_genres") or []
    if not top:
        return True
    genre = (top[0].get("genre") or "") if isinstance(top[0], dict) else ""
    return not str(genre).startswith("Non-Music---")
