import json
import os
import subprocess
import tempfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import essentia
import essentia.standard as es
import numpy as np
from scipy import ndimage, signal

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
# The beat tracker says how fast a song goes and whether its beat is even: at
# least GRID_EVEN_SHARE of the gaps between its beats must be within
# GRID_EVEN_SEC of the usual one. Its beats may still sit well off the hits and
# be a little fast or slow, so the grid is then fitted to the attacks: the tempo
# within GRID_TEMPO_RANGE of the tracker's at which they pile up most at one
# place in the beat (a whole number where that does nearly as well). The beat is
# where the low end rises most, if it piles up GRID_KICK_PILE times more there
# than on average (kicks), else where the attacks do. The grid is trusted only
# where the attacks pile up GRID_PILE times more at one place than on average,
# and the chosen place has GRID_PLACE_SHARE of that, in each half by itself too,
# and GRID_LOW_SHARE of the low end's own highest rise. The low end's loudest
# swells must be there too, and louder than half a beat away (GRID_OVER_OFF_BEAT). A tempo more than
# GRID_BPM_APART from the line's means the tracker lost its way.
GRID_MIN_BEATS = 16
GRID_EVEN_SEC = 0.03
GRID_EVEN_SHARE = 0.7
GRID_TEMPO_RANGE = 0.012
GRID_TEMPO_STEP = 0.01
GRID_WHOLE_BPM = 0.15
GRID_WHOLE_FIT = 0.95
GRID_PILE = 4.0
GRID_KICK_PILE = 2.0
GRID_PLACE_SHARE = 0.35
GRID_LOW_SHARE = 0.6
GRID_LOUD_SEC = 0.09
GRID_LOUD_SHARE = 0.6
GRID_OVER_OFF_BEAT = 1.15
GRID_BPM_APART = 0.03
ONSET_FRAME = 1024
ONSET_USUAL_SEC = 0.2
# An attack shows this long after the middle of the frame that first rises most.
ONSET_LATE_SEC = 0.008
# Attacks this close together are one hit.
GRID_PEAK_SEC = 0.012
# Of the places in the beat, one this near the tracker's is taken over a stronger
# one elsewhere (an off-beat) if it has this share of the stronger one's hits.
GRID_NEAR_SEC = 0.06
GRID_NEAR_SHARE = 0.7
SNARE_PARITY_RATIO = 1.5
PROFILE_BINS = 96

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


def _even_line(beats: np.ndarray) -> tuple[float, float, float]:
    """(period, phase, share of the gaps between the tracker's beats within
    GRID_EVEN_SEC of the usual one) of the evenly spaced beats nearest them."""
    gaps = np.diff(beats)
    usual = float(np.median(gaps))
    even = float((np.abs(gaps - usual) <= GRID_EVEN_SEC).mean())
    number = np.concatenate([[0], np.cumsum(np.maximum(np.round(gaps / usual), 1))])
    period, start = np.polyfit(number, beats, 1)
    return float(period), float(start % period), even


def _onsets(seg: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """(times, weight) of the attacks over the whole spectrum: how much each
    frequency's level rises from one ATTACK_HOP_SEC to the next, above what is
    usual around it, squared: the hits, not the rumble."""
    hop = int(ATTACK_HOP_SEC * sr)
    if len(seg) < ONSET_FRAME + hop:
        return np.zeros(0), np.zeros(0)
    frames = np.lib.stride_tricks.sliding_window_view(seg.astype(np.float32), ONSET_FRAME)[::hop]
    window = np.hanning(ONSET_FRAME).astype(np.float32)
    rise, before = np.zeros(len(frames)), None
    for i in range(0, len(frames), 2048):  # in pieces: all at once takes too much memory
        level = np.log1p(100 * np.abs(np.fft.rfft(frames[i:i + 2048] * window, axis=1)).astype(np.float32))
        steps = np.diff(level, axis=0, prepend=level[:1] if before is None else before)
        rise[i:i + len(level)] = np.maximum(0, steps).sum(axis=1)
        before = level[-1:]
    usual = ndimage.median_filter(rise, int(ONSET_USUAL_SEC / ATTACK_HOP_SEC))
    times = np.arange(len(frames)) * hop / sr + ONSET_FRAME / sr / 2 + ONSET_LATE_SEC
    return times, np.maximum(rise - usual, 0) ** 2


def _pile(t: np.ndarray, weight: np.ndarray, period: float) -> np.ndarray:
    """How much attack falls at each ATTACK_HOP_SEC of the beat, lightly smoothed."""
    bins = int(period / ATTACK_HOP_SEC)
    fold = np.bincount(((t / period) % 1 * bins).astype(int) % bins, weights=weight, minlength=bins)
    near = int(GRID_PEAK_SEC / ATTACK_HOP_SEC)
    tri = near + 1 - np.abs(np.arange(-near, near + 1))
    return np.convolve(np.concatenate([fold[-near:], fold, fold[:near]]), tri / tri.sum(), "valid")


def fit_grid(seg: np.ndarray, sr: int, bpm: float, beats: np.ndarray) -> tuple[float, np.ndarray, float, bool]:
    """(bpm, beats, pile, trusted): an even beat grid on the hits, near the
    tracker's tempo (see GRID_MIN_BEATS). Where no grid can be trusted, the
    tracker's own."""
    unsure = bpm, beats, 0.0, False
    if bpm <= 0 or len(beats) < GRID_MIN_BEATS:
        return unsure
    period, place, even = _even_line(beats)
    if even < GRID_EVEN_SHARE or abs(60 / period - bpm) > GRID_BPM_APART * bpm:
        return unsure
    t, weight = _onsets(seg, sr)
    if not weight.sum():
        return unsure
    # The low end alone, for the kicks: where it rises, at the same times.
    hop = int(ATTACK_HOP_SEC * sr)
    level = _band_level(seg.astype(np.float64), sr, LOW_ATTACK_BAND_HZ, hop)
    low = None
    if level.max() > 0:
        low = np.maximum(0, np.diff(np.log(level + 1e-2 * level.max()), prepend=0)) ** 2
        low[0] = 0
        low_t = np.arange(len(low)) * hop / sr

    def best(tempo: float) -> float:
        fold = _pile(t, weight, 60 / tempo)
        return float(fold.max() / fold.mean())

    line = 60 / period
    tempos = np.arange(line * (1 - GRID_TEMPO_RANGE), line * (1 + GRID_TEMPO_RANGE), GRID_TEMPO_STEP)
    tempo = float(max(tempos, key=best))
    if abs(tempo - round(tempo)) < GRID_WHOLE_BPM and best(round(tempo)) >= GRID_WHOLE_FIT * best(tempo):
        tempo = float(round(tempo))
    period = 60 / tempo
    fold = _pile(t, weight, period)
    bins = len(fold)
    pile = float(fold.max() / fold.mean())
    reach = int(GRID_NEAR_SEC / ATTACK_HOP_SEC)
    kicks = None if low is None else _pile(low_t, low, period)
    if kicks is not None and kicks.max() >= GRID_KICK_PILE * kicks.mean():
        # The low end marks the beat: the hits nearest where it rises most.
        at_kick = int(round(int(kicks.argmax()) / len(kicks) * bins))
        near = (at_kick + np.arange(-reach, reach + 1)) % bins
        peak = int(near[fold[near].argmax()])
    else:
        peak = int(fold.argmax())
        # The tracker's place in the beat at the middle of the segment, where its tempo's error is least.
        middle = len(seg) / sr / 2
        line_period = 60 / line
        tracker = place + np.round((middle - place) / line_period) * line_period
        near = (int(round((tracker % period) / period * bins)) + np.arange(-reach, reach + 1)) % bins
        if fold[near].max() >= GRID_NEAR_SHARE * fold[peak]:
            peak = int(near[fold[near].argmax()])
    # Trusted only if there are hits to speak of there, in each half of the segment by itself too.
    half = int(GRID_PEAK_SEC * 2 / ATTACK_HOP_SEC)
    around = (peak + np.arange(-half, half + 1)) % bins
    again = fold[peak] >= GRID_PLACE_SHARE * fold.max()
    for part in (t < len(seg) / sr / 2, t >= len(seg) / sr / 2):
        own = _pile(t[part], weight[part], period)
        again = again and weight[part].sum() > 0.2 * weight.sum() and own[around].max() >= GRID_PLACE_SHARE * own.max()
    if kicks is not None:
        # The low end must not say the beat is somewhere else.
        there = (int(round(peak / bins * len(kicks))) + np.arange(-reach, reach + 1)) % len(kicks)
        again = again and kicks[there].max() >= GRID_LOW_SHARE * kicks.max()
    if kicks is not None:
        # Nor may its loudness: the biggest swells of the low end are heard as the
        # beat, so where they are half a beat away, the place is not certain.
        loud = _pile(low_t, np.maximum(0, np.diff(level, prepend=level[0])) ** 2, period)
        wide = int(GRID_LOUD_SEC / ATTACK_HOP_SEC)
        there = (int(round(peak / bins * len(loud))) + np.arange(-wide, wide + 1)) % len(loud)
        off_beat = (there + len(loud) // 2) % len(loud)
        again = again and loud[there].max() >= max(GRID_LOUD_SHARE * loud.max(), GRID_OVER_OFF_BEAT * loud[off_beat].max())
    if not (pile >= GRID_PILE and again):
        return bpm, beats, pile, False
    near = int(GRID_PEAK_SEC / ATTACK_HOP_SEC)
    hits = (peak + np.arange(-near, near + 1)) % bins
    folded = np.bincount(((t / period) % 1 * bins).astype(int) % bins, weights=weight, minlength=bins)[hits]
    phase = ((peak + 0.5 + float(folded @ np.arange(-near, near + 1) / max(folded.sum(), 1e-12)))
             * period / bins) % period
    return tempo, np.arange(phase, len(seg) / sr, period), pile, True


def beat_profile(seg: np.ndarray, sr: int, bpm: float, beats: np.ndarray) -> list[float]:
    """How the attacks of the segment spread over a beat of its grid, from the
    beat on (PROFILE_BINS values): two songs' are compared before they are mixed
    to the beat (mixer.beat_lag)."""
    t, weight = _onsets(seg, sr)
    bins = ((t - beats[0]) * bpm / 60 % 1 * PROFILE_BINS).astype(int) % PROFILE_BINS
    profile = np.bincount(bins, weights=weight, minlength=PROFILE_BINS)
    profile = sum(np.roll(profile, k) * (3 - abs(k)) for k in range(-2, 3))
    return [round(float(v), 4) for v in profile / max(profile.max(), 1e-12)]


def _rhythm(seg: np.ndarray) -> tuple[float, np.ndarray, float]:
    bpm, beats, confidence, _, _ = es.RhythmExtractor2013(method="multifeature")(seg)
    return float(bpm), np.asarray(beats, dtype=float), float(confidence)


def track_beats(seg: np.ndarray) -> tuple[float, np.ndarray]:
    """(bpm, beat times) the beat tracker hears in seg (at SPECTRAL_MAP_SR)."""
    return _rhythm(seg)[:2]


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

    bpm, beats, beats_confidence = _rhythm(seg)

    bpm, beats, grid_focus, grid_trusted = fit_grid(seg, sr, bpm, beats)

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
        "beat_profile": beat_profile(seg, sr, bpm, beats) if grid_trusted else None,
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
