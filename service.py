import asyncio
import json
import logging
import os
import re
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from chain import HEAD_SEC, TAIL_SEC, render_chain
from dj import plan_stretch
from mixer import GRID_SOURCES, Strategy, allows_either, camelot, plan_mix
from render import BANDS, OUTPUT_FORMATS, render as render_mix, render_broadcast, transition_bounds
import stems as stem_store
from strategies import may_stem_blend, plan_transition
import swap
from taste import Taste
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from starlette.background import BackgroundTask

import language
import mixlog
from analysis import analyze, get_model_bundle, is_music, beat_attacks, edge_listen, spectral_map
from transition import transition_report
from db import (add_language_label, claim_pending, clear_pending, get_original_file_key, get_song_tags,
                mark_pending, pending_analyses, save_analysis)
from models_setup import ensure_models
from storage import download_to_temp
import live
import security
from worker import run_in_threadpool

DEFAULT_MIX_SECONDS = 30.0
# New songs get their stems (stems.py) when analyzed, where torch and demucs are installed.
STEMS_ON_ANALYZE = os.environ.get("SPECTRA_STEMS_ON_ANALYZE", "1") == "1"
# Analyses a restart cut off are run again at startup. Off unless set (the Docker
# image does): a local run must not work through production's songs.
RESUME_ANALYSES = os.environ.get("SPECTRA_RESUME_ANALYSES") == "1"
# Tries after the first run, so a song that takes the process down can't loop.
MAX_RESUMES = 2
DEFAULT_MIX_FORMAT = "opus"
MEDIA_TYPES = {"opus": "audio/ogg", "wav": "audio/wav"}
MIX_JOB_TTL_SECONDS = 1800
MIX_JOB_REAP_INTERVAL_SECONDS = 300
DEFAULT_MIX_GRID = "beats"
SSE_KEEPALIVE_SECONDS = 15
MIX_ANALYSIS_TTL_SECONDS = 1800
MAX_PLAN_RATE_SHIFT = 0.5
MIN_MOOD_SCORE = 0.5
MAX_UPLOAD_BYTES = 100 * 1024 * 1024

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("spectra.service")


class AnalyzeRequest(BaseModel):
    soundFragmentId: str
    path: str | None = None      # local original on disk (optimization); resolved
                                 # from _files when absent/missing


@dataclass
class MixJob:
    """In-memory state for one /mix/jobs run: the progress events so far (every
    SSE stream replays them from the start), plus the eventual result (or error)."""
    events: list[dict] = field(default_factory=list)
    changed: asyncio.Condition = field(default_factory=asyncio.Condition)
    status: str = "running"  # running, done, error
    created_at: float = field(default_factory=time.monotonic)
    result_path: str | None = None
    format: str = DEFAULT_MIX_FORMAT
    plan: dict | None = None
    error: str | None = None
    names: dict = field(default_factory=dict)  # the uploaded songs, for mixlog


@dataclass
class MixAnalysis:
    """Uploads and spectral maps kept by /mix/analyze so /mix and /mix/jobs can
    render from an analysis_id without re-uploading or re-analyzing."""
    path_a: str
    path_c: str
    map_a: dict
    map_c: dict
    grid: str
    vocals_a: list[dict] | None = None
    vocals_c: list[dict] | None = None
    music_a: dict | None = None
    music_c: dict | None = None
    last_used: float = field(default_factory=time.monotonic)


_mix_jobs: dict[str, MixJob] = {}
_mix_analyses: dict[str, MixAnalysis] = {}
_mix_tasks: set[asyncio.Task] = set()  # strong refs so running jobs aren't garbage-collected


async def _reap_mix_jobs() -> None:
    """Drop finished/abandoned jobs (and their result files) after
    MIX_JOB_TTL_SECONDS — a client that never calls /result would otherwise
    leak a rendered mix per job forever."""
    while True:
        await asyncio.sleep(MIX_JOB_REAP_INTERVAL_SECONDS)
        cutoff = time.monotonic() - MIX_JOB_TTL_SECONDS
        stale = [job_id for job_id, job in _mix_jobs.items() if job.created_at < cutoff]
        for job_id in stale:
            job = _mix_jobs.pop(job_id, None)
            if job:
                _cleanup(job.result_path)
        cutoff = time.monotonic() - MIX_ANALYSIS_TTL_SECONDS
        stale = [aid for aid, an in _mix_analyses.items() if an.last_used < cutoff]
        for aid in stale:
            an = _mix_analyses.pop(aid, None)
            if an:
                _cleanup(an.path_a, an.path_c)


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_models(quiet=True)
    get_model_bundle()  # build all TF graphs once, kept resident for the process lifetime
    reaper = asyncio.create_task(_reap_mix_jobs())
    live.start()
    mixlog.enabled = True
    if RESUME_ANALYSES:
        threading.Thread(target=_resume_analyses, name="resume-analyses", daemon=True).start()
    yield
    _analyses.shutdown(wait=False, cancel_futures=True)  # those not done are run again at the next start
    reaper.cancel()
    await live.stop()


app = FastAPI(title="Spectra", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/assess")
async def assess_track(file: UploadFile = File(...)) -> dict:
    """Synchronous pre-save assessment: upload a local audio file, get analysis
    back in the response (including is_music). Writes nothing to the database —
    used by jesoos chat (assess_track / upload_song) before a SoundFragment exists.
    """
    tmp_path = None
    try:
        tmp_path = await _save_upload(file)
        result = await run_in_threadpool(analyze, tmp_path)
        result.pop("file", None)
        if "duration_sec" in result:
            result["duration_seconds"] = result["duration_sec"]
        result["is_music"] = is_music(result)
        logger.info(
            "Assessed %s is_music=%s duration=%s bpm=%s",
            file.filename, result["is_music"], result.get("duration_sec"), result.get("bpm"),
        )
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Assess failed for %s", file.filename)
        raise HTTPException(status_code=500, detail=str(e)) from e
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/spectral-map")
async def spectral_map_track(
    file: UploadFile = File(...),
    segment: str = Form(...),
    seconds: float = Form(30.0),
) -> dict:
    """Band-energy/rhythm time series for one edge (head/tail) of an uploaded
    track — used by mixer.plan_mix to plan a beat-aligned crossfade. Writes
    nothing to the database."""
    tmp_path = None
    try:
        tmp_path = await _save_upload(file)
        return await run_in_threadpool(spectral_map, tmp_path, segment, seconds)
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Spectral map failed for %s", file.filename)
        raise HTTPException(status_code=500, detail=str(e)) from e
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


async def _save_upload(file: UploadFile) -> str:
    """Copy an upload to a temp file; 413 (and no temp file left) if it exceeds MAX_UPLOAD_BYTES."""
    suffix = os.path.splitext(file.filename or "")[1] or ".bin"
    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    size = 0
    with open(tmp_path, "wb") as out:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                out.close()
                _cleanup(tmp_path)
                raise HTTPException(
                    status_code=413,
                    detail=f"{file.filename!r} exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit",
                )
            out.write(chunk)
    return tmp_path


async def _save_uploads(files: list[UploadFile], owned: list[str]) -> list[str]:
    """Save each upload, appending every temp path to `owned` as it is created
    so the caller can clean up all of them if a later one fails."""
    paths = []
    for f in files:
        path = await _save_upload(f)
        owned.append(path)
        paths.append(path)
    return paths


def _check_format(fmt: str) -> None:
    if fmt not in OUTPUT_FORMATS:
        raise ValueError(f"unsupported format {fmt!r}; use one of {', '.join(OUTPUT_FORMATS)}")


def _check_grid(grid: str) -> None:
    if grid not in GRID_SOURCES:
        raise ValueError(f"unsupported grid {grid!r}; use one of {', '.join(GRID_SOURCES)}")


def _present(uploads: list[UploadFile] | None) -> list[UploadFile]:
    """Uploads that actually carry a file (some clients send an empty part for an unused list field)."""
    return [u for u in uploads or [] if u.filename]


def _upload(upload: UploadFile | None) -> UploadFile | None:
    """The upload if it actually carries a file, else None."""
    return upload if upload and upload.filename else None


def _cleanup(*paths: str | None) -> None:
    for path in paths:
        if path and os.path.exists(path):
            os.remove(path)


def _absolutize_plan(plan: dict, a_offset_sec: float) -> dict:
    """plan_mix's A-side times are relative to A's analyzed tail segment
    (which starts partway into the full file), while render() and any UI
    waveform highlight need absolute positions in A's original file. C's
    head segment always starts at file position 0, so C-side times need no
    correction. A no-op when a_offset_sec is 0 (e.g. seconds >= A's duration)."""
    if not a_offset_sec:
        return plan
    plan["a"]["mix_start_sec"] = round(plan["a"]["mix_start_sec"] + a_offset_sec, 3)
    plan["a"]["stop_sec"] = round(plan["a"]["stop_sec"] + a_offset_sec, 3)
    for band in plan["automation"].values():
        for keyframe in band:
            keyframe["a_time"] = round(keyframe["a_time"] + a_offset_sec, 3)
    for alt in plan["alternatives"]:
        alt["a_mix_start_sec"] = round(alt["a_mix_start_sec"] + a_offset_sec, 3)
    hold = plan["a"].get("hold")
    for key in ("from_sec", "to_sec", "loop_start_sec"):
        if hold and key in hold:
            hold[key] = round(hold[key] + a_offset_sec, 4)
    if "effect" in plan["a"]:
        plan["a"]["effect"]["cut_sec"] = round(plan["a"]["effect"]["cut_sec"] + a_offset_sec, 4)
    if "ramp" in plan["a"]:
        plan["a"]["ramp"]["from_sec"] = round(plan["a"]["ramp"]["from_sec"] + a_offset_sec, 4)
    loop = plan["a"].get("loop")
    for key in ("from_sec", "to_sec"):
        if loop:
            loop[key] = round(loop[key] + a_offset_sec, 4)
    return plan


def _check_plan(plan_json: str) -> dict:
    """A user-edited plan (same shape as plan_mix output, absolute A times),
    checked for what render needs: A's mix start/stop, C's start, a tempo curve
    and low/mid/high automation with non-decreasing times."""
    try:
        plan = json.loads(plan_json)
        a_start, a_stop = float(plan["a"]["mix_start_sec"]), float(plan["a"]["stop_sec"])
        c_start = float(plan["c"]["start_from_sec"])
        float(plan["c"].get("gain_db", 0.0))
        # Only the planner may make A play past its own audio, change A's tempo or
        # make C come in late; a plan without them is no longer that strategy.
        dropped = [plan["a"].pop("hold", None), plan["a"].pop("effect", None), plan["a"].pop("ramp", None),
                   plan.pop("plus", None),
                   plan["c"].pop("delay_sec", None), plan.pop("stem_automation", None)]
        # A user's plan was not chosen by the planner.
        plan.pop("decision", None)
        if any(dropped):
            plan.pop("strategy", None)
            plan.pop("strategy_name", None)
        tempo = plan["tempo"]
        automation = plan["automation"]
    except (ValueError, TypeError, KeyError, AttributeError) as e:
        raise ValueError(f"invalid plan: {e}") from e
    if not 0 <= a_start < a_stop:
        raise ValueError("invalid plan: need 0 <= a.mix_start_sec < a.stop_sec")
    if c_start < 0:
        raise ValueError("invalid plan: c.start_from_sec must be >= 0")
    if not tempo or any(abs(float(p["rate"]) - 1) > MAX_PLAN_RATE_SHIFT for p in tempo):
        raise ValueError(f"invalid plan: tempo needs points with rate within 1 +/- {MAX_PLAN_RATE_SHIFT}")
    if any(float(p1["c_time"]) < float(p0["c_time"]) for p0, p1 in zip(tempo, tempo[1:])):
        raise ValueError("invalid plan: tempo c_time must be non-decreasing")
    for band in BANDS:
        points = automation.get(band)
        if not points:
            raise ValueError(f"invalid plan: automation.{band} is missing")
        for p in points:
            float(p["t"]), float(p["a_db"]), float(p["c_db"])
        if any(float(p1["t"]) < float(p0["t"]) for p0, p1 in zip(points, points[1:])):
            raise ValueError(f"invalid plan: automation.{band} t must be non-decreasing")
    return plan


def _get_analysis(analysis_id: str) -> MixAnalysis:
    analysis = _mix_analyses.get(analysis_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="analysis not found or expired")
    analysis.last_used = time.monotonic()
    return analysis


def _transition_info(plan: dict, a_offset_sec: float, c_offset_sec: float, keylock: bool = True) -> dict:
    """The plan's transition clip bounds in positions of the full songs when A and C
    are excerpts starting at a_offset_sec / c_offset_sec of them."""
    info = transition_bounds(plan, keylock=keylock)
    if "strategy" in plan:
        info["strategy"] = plan["strategy"]
        info["strategy_name"] = plan["strategy_name"]
    if "decision" in plan:
        info["decision"] = plan["decision"]
    info["a_start_sec"] = info["a_start_sec"] + a_offset_sec
    info["c_resume_sec"] = info["c_resume_sec"] + c_offset_sec
    return info


def _check_offsets(*offsets: float) -> None:
    if any(o < 0 for o in offsets):
        raise ValueError("a_offset_sec and c_offset_sec must be >= 0")


def _request_ref(value: str | None) -> str:
    """The caller's request id if it is safe to log, else a new one."""
    return value if value and re.fullmatch(r"[\w-]{1,64}", value, re.ASCII) else uuid.uuid4().hex[:8]


def _plan_summary(plan: dict) -> str:
    a, c = plan["a"], plan["c"]
    return (f"{plan.get('strategy')}, a {a.get('bpm')} bpm {a.get('key')} at {a.get('mix_start_sec')}s, "
            f"c {c.get('bpm')} bpm {c.get('key')} from {c.get('start_from_sec')}s, "
            f"overlap {plan.get('overlap_sec')}s, on bars {plan.get('on_bars')}, "
            f"keys fit {plan.get('key_compatible')}, score {plan.get('score')}, music {plan.get('music')}")


def _mix_headers(plan: dict) -> dict:
    headers = {"X-Mix-Plan": json.dumps(plan)}
    if "transition" in plan:
        headers["X-Mix-Transition"] = json.dumps(plan["transition"])
    return headers


def _song_info(path: str) -> dict | None:
    """What a player shows about a song, from the piece of it that was sent for
    mixing; None if it cannot be analyzed (that must not fail the mix)."""
    try:
        result = analyze(path)
        genre = result["top_genres"][0]["genre"].split("---")
        mood, score = max(result["moods"].items(), key=lambda m: m[1])
        return {
            "bpm": result["bpm"],
            "key": result["key"],
            "scale": result["scale"],
            "camelot": camelot(result["key"], result["scale"]),
            "genre": genre[0],
            "style": genre[-1],
            "mood": mood if score >= MIN_MOOD_SCORE else None,
        }
    except Exception:
        logger.exception("Song info failed")
        return None


def _names(file_a: UploadFile | None, file_c: UploadFile | None) -> dict:
    """The names of the uploaded songs, for mixlog."""
    a, c = _upload(file_a), _upload(file_c)
    return {"file_a": a and a.filename, "file_c": c and c.filename}


async def _mix_sources(file_a: UploadFile | None, file_c: UploadFile | None,
                       analysis: MixAnalysis | None, owned: list[str],
                       fragment_a_id: str | None = None, fragment_c_id: str | None = None) -> tuple[str, str]:
    """(path_a, path_c): the analysis's stored files, the originals of the given
    sound fragments (materialized from storage), or the uploads saved to temp
    files. Temp files are appended to `owned` for the caller to delete."""
    by_fragment = bool(fragment_a_id or fragment_c_id)
    if analysis:
        if file_a or file_c or by_fragment:
            raise ValueError("send either analysis_id, fragment ids or file_a/file_c, not a mix of them")
        return analysis.path_a, analysis.path_c
    if by_fragment:
        if file_a or file_c:
            raise ValueError("send either fragment ids or file_a/file_c, not both")
        if not (fragment_a_id and fragment_c_id):
            raise ValueError("fragment_a_id and fragment_c_id are both required")
        paths = []
        for fragment_id in (fragment_a_id, fragment_c_id):
            try:
                path, is_temp = await run_in_threadpool(_resolve_file, fragment_id, None)
            except FileNotFoundError as e:
                raise ValueError(str(e)) from e
            if is_temp:
                owned.append(path)
            paths.append(path)
        return paths[0], paths[1]
    if not (file_a and file_c):
        raise ValueError("file_a and file_c (or fragment_a_id and fragment_c_id) are required without analysis_id")
    path_a, path_c = await _save_uploads([file_a, file_c], owned)
    return path_a, path_c


def _listen(path_a: str, path_c: str, seconds: float) -> tuple[dict, dict]:
    """What the AI models hear in A's tail and C's head (analysis.edge_listen:
    vocals and music), or {"vocals": None, "music": None} for both if they
    cannot: the plan is then made without them."""
    try:
        return edge_listen(path_a, "tail", seconds), edge_listen(path_c, "head", seconds)
    except Exception as e:
        logger.warning("Listening failed, planning without vocals and music: %s", e)
        unknown = {"vocals": None, "music": None}
        return unknown, dict(unknown)


def _stems_for(fragment_a_id: str | None, fragment_c_id: str | None, path_a: str, path_c: str,
               progress: Callable[[str], None] = lambda name: None) -> dict | None:
    """A's tail and C's head stems (stems.py) for a transition between two sound
    fragments: stored, or made now; None where they cannot be had."""
    if not (fragment_a_id and fragment_c_id and stem_store.available()):
        return None
    found = {"a": stem_store.for_mix(fragment_a_id, path_a, "tail", progress),
             "c": stem_store.for_mix(fragment_c_id, path_c, "head", progress)}
    return found if found["a"] and found["c"] else None


def _plan_for(path_a: str, path_c: str, analysis: MixAnalysis | None, plan: dict | None, seconds: float,
              grid: str, use_strategies: bool, progress: Callable[[str], None] = lambda name: None,
              get_stems: Callable[[], dict | None] | None = None, *,
              dj_seconds: float | None = None,
              allowed: frozenset[str] | None = None, with_plus: bool = True,
              made_for: dict | None = None) -> tuple[dict, dict | None]:
    """The plan to render: the user's plan as given, else a fresh one on the
    analysis's maps or on new maps of the two files. Only with use_strategies
    (transition clips of /mix) may it use the special strategies of
    plan_transition. `progress` is told each step's name as it begins, and with
    use_strategies what the AI models heard and how the choice of strategy goes.
    Returns the plan and the stems it was made with: get_stems gives them
    (stored, or made now, which takes a while), and is only asked where a stem
    blend could come of them (strategies.may_stem_blend). A mix planned with
    strategies is recorded (mixlog) with made_for: who it is for and which songs."""
    if plan is not None:
        return plan, None
    if analysis:
        map_a, map_c = analysis.map_a, analysis.map_c
    else:
        progress("Analyzing outgoing track's tail")
        map_a = spectral_map(path_a, "tail", seconds)
        progress("Analyzing incoming track's head")
        map_c = spectral_map(path_c, "head", seconds)
    if analysis and analysis.vocals_a is not None:
        vocals_a, vocals_c = analysis.vocals_a, analysis.vocals_c
        music_a, music_c = analysis.music_a, analysis.music_c
    else:
        progress("AI is listening to the songs")
        heard_a, heard_c = _listen(path_a, path_c, seconds)
        vocals_a, vocals_c = heard_a["vocals"], heard_c["vocals"]
        music_a, music_c = heard_a["music"], heard_c["music"]
    stems = None
    if use_strategies and get_stems:
        swaps = (allows_either(allowed, Strategy.KICK_SWAP) or allows_either(allowed, Strategy.BASS_SWAP))
        if (swaps and swap.near_enough(map_a["bpm"], map_c["bpm"])
                or may_stem_blend(map_a, map_c, grid, vocals_a, vocals_c, music_a, music_c)):
            progress("A stem blend may fit: getting the songs' stems")
            stems = get_stems()
        else:
            progress("A clear case: mixing without stems")
    if stems:
        # The vocal stems know where the voices are better than the voice model.
        vocals_a = stems["a"].vocal_segments(map_a["segment_offset_sec"])
        vocals_c = stems["c"].vocal_segments(map_c.get("segment_offset_sec", 0.0))
    heard = Taste(music_a, music_c).heard()
    if use_strategies and heard:
        progress(f"AI heard {heard}")
    progress("Planning the crossfade")
    if use_strategies:
        tail_sec = map_a["file_duration_sec"] - map_a["segment_offset_sec"]
        attack_a, attack_c = beat_attacks(path_a, "tail", tail_sec), beat_attacks(path_c, "head", seconds)
        progress("Choosing the mix")
        blocked: list[str] = []
        plan = plan_transition(map_a, map_c, attack_a, attack_c, grid, vocals_a, vocals_c, music_a, music_c,
                               note=progress, stems_a=stems and stems["a"], stems_c=stems and stems["c"],
                               allowed=allowed, with_plus=with_plus, blocked=blocked)
        mixlog.record(plan, blocked=blocked, allowed=allowed is not None, **(made_for or {"source": "mix"}))
    else:
        plan = plan_mix(map_a, map_c, grid, vocals_a=vocals_a, vocals_c=vocals_c, dj_seconds=dj_seconds)
    return _absolutize_plan(plan, map_a["segment_offset_sec"]), stems


@app.post("/mix/analyze", dependencies=[Depends(security.mix_slot)])
async def analyze_mix(
    file_a: UploadFile = File(..., description="outgoing track (tail is analyzed)"),
    file_c: UploadFile = File(..., description="incoming track (head is analyzed)"),
    seconds: float = Form(DEFAULT_MIX_SECONDS),
    grid: str = Form(DEFAULT_MIX_GRID, description="beat-grid phase source: beats or kicks"),
) -> dict:
    """Transition report for the interactive mixer: per-bar band levels, beats,
    kicks, vocals and edge shape of A's tail and C's head, their compatibility,
    and the automatic plan as a starting point. The uploads and maps are kept
    for MIX_ANALYSIS_TTL_SECONDS under analysis_id, which /mix and /mix/jobs
    accept (optionally with an edited plan) instead of the files."""
    path_a = path_c = None
    try:
        _check_grid(grid)
        path_a = await _save_upload(file_a)
        path_c = await _save_upload(file_c)
        map_a = await run_in_threadpool(spectral_map, path_a, "tail", seconds)
        map_c = await run_in_threadpool(spectral_map, path_c, "head", seconds)
        heard_a = await run_in_threadpool(edge_listen, path_a, "tail", seconds)
        heard_c = await run_in_threadpool(edge_listen, path_c, "head", seconds)
        vocals_a, vocals_c = heard_a["vocals"], heard_c["vocals"]
        report = transition_report(map_a, map_c, vocals_a, vocals_c, grid)
        plan = _absolutize_plan(plan_mix(map_a, map_c, grid, vocals_a=vocals_a, vocals_c=vocals_c),
                                map_a["segment_offset_sec"])
    except HTTPException:
        _cleanup(path_a, path_c)
        raise
    except ValueError as e:
        _cleanup(path_a, path_c)
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Mix analysis failed for %s / %s", file_a.filename, file_c.filename)
        _cleanup(path_a, path_c)
        raise HTTPException(status_code=500, detail=str(e)) from e

    analysis_id = uuid.uuid4().hex
    _mix_analyses[analysis_id] = MixAnalysis(path_a, path_c, map_a, map_c, grid, vocals_a, vocals_c,
                                             heard_a["music"], heard_c["music"])
    return {"analysis_id": analysis_id, "expires_in_sec": MIX_ANALYSIS_TTL_SECONDS,
            **report, "suggested_plan": plan}


@app.post("/mix", dependencies=[Depends(security.mix_slot)])
async def mix_tracks(
    file_a: UploadFile | None = File(None, description="outgoing track (tail is analyzed unless files_b is given); omit with analysis_id"),
    file_c: UploadFile | None = File(None, description="incoming track (head is analyzed unless files_b is given); omit with analysis_id"),
    files_b: list[UploadFile] | None = File(None, description="optional effect/voice tracks between A and C, in play order (not analyzed)"),
    fragment_a_id: str | None = Form(None, description="outgoing track as a sound fragment id (original file is resolved from storage); alternative to file_a"),
    fragment_c_id: str | None = Form(None, description="incoming track as a sound fragment id; alternative to file_c"),
    analysis_id: str | None = Form(None, description="use the files (and maps) of a /mix/analyze result"),
    plan: str | None = Form(None, description="JSON mix plan to render as given (e.g. an edited suggested_plan)"),
    seconds: float = Form(DEFAULT_MIX_SECONDS),
    keylock: bool = Form(True),
    head_sec: float = Form(HEAD_SEC, description="with files_b: crossfade into each B; 0 = hard cut"),
    tail_sec: float = Form(TAIL_SEC, description="with files_b: max length of the last B's mix into C"),
    format: str = Form(DEFAULT_MIX_FORMAT, description="output format: opus or wav"),
    grid: str | None = Form(None, description="beat-grid phase source: beats (detected beats, default) or kicks (low-band onsets, falling back to beats); defaults to the analysis's grid with analysis_id"),
    transition_only: bool = Form(False, description="return only the transition clip (plan.transition: a_start_sec, duration_sec, c_resume_sec) instead of the whole A->C mix; ignored with files_b"),
    a_offset_sec: float = Form(0.0, description="with transition_only: position in the full song where the uploaded file_a excerpt starts; plan.transition times are reported in full-song positions"),
    c_offset_sec: float = Form(0.0, description="with transition_only: position in the full song where the uploaded file_c excerpt starts"),
    analyze_songs: str = Form("", description="which songs to describe in the X-Mix-Analysis header (bpm, key, genre, mood): any of a and c, e.g. ac"),
    x_request_id: str | None = Header(None, description="id of the caller's request, to find it in the logs"),
) -> FileResponse:
    """Without files_b: analyze A's tail and C's head, plan a beat-aligned
    crossfade (mixer.plan_mix) and render it. With files_b: A and the B tracks
    are stitched together and only the last B is mixed into C (chain.render_chain).
    Returns the mix as Ogg Opus (default) or WAV; the plan comes back as the X-Mix-Plan header.
    With analysis_id the files come from /mix/analyze; with plan that plan is
    rendered as given instead of planning one."""
    analysis = _get_analysis(analysis_id) if analysis_id else None
    grid = grid or (analysis.grid if analysis else DEFAULT_MIX_GRID)
    owned: list[str] = []
    tmp_out = None
    ref = _request_ref(x_request_id)
    started = time.monotonic()
    try:
        _check_format(format)
        _check_grid(grid)
        _check_offsets(a_offset_sec, c_offset_sec)
        user_plan = _check_plan(plan) if plan is not None else None
        path_a, path_c = await _mix_sources(_upload(file_a), _upload(file_c), analysis, owned, fragment_a_id, fragment_c_id)
        tmp_b = await _save_uploads(_present(files_b), owned)
        logger.info("Mix [%s] files: a %d B from %.3fs, c %d B from %.3fs, transition_only=%s format=%s analyze=%r",
                    ref, os.path.getsize(path_a), a_offset_sec, os.path.getsize(path_c), c_offset_sec,
                    transition_only, format, analyze_songs)
        fd, tmp_out = tempfile.mkstemp(suffix=f".{format}")
        os.close(fd)

        if tmp_b:
            mix_plan = await run_in_threadpool(render_chain, path_a, tmp_b, path_c, tmp_out, head_sec, tail_sec, None, format)
        else:
            log_step = lambda step: logger.info("Mix [%s] %s", ref, step)  # noqa: E731
            get_stems = None
            if transition_only and user_plan is None and analysis is None and fragment_a_id and fragment_c_id:
                get_stems = lambda: _stems_for(fragment_a_id, fragment_c_id, path_a, path_c, log_step)  # noqa: E731
            mix_plan, stems = await run_in_threadpool(_plan_for, path_a, path_c, analysis, user_plan, seconds, grid,
                                                      transition_only, log_step, get_stems,
                                                      made_for={"source": "mix", "song_a": fragment_a_id,
                                                                "song_c": fragment_c_id, **_names(file_a, file_c)})
            logger.info("Mix [%s] planned at %.1fs: %s", ref, time.monotonic() - started, _plan_summary(mix_plan))
            if transition_only:
                mix_plan["transition"] = _transition_info(mix_plan, a_offset_sec, c_offset_sec, keylock)
            await run_in_threadpool(render_mix, mix_plan, path_a, path_c, tmp_out, keylock, format, transition_only,
                                    stems)

        logger.info("Mix [%s] rendered at %.1fs", ref, time.monotonic() - started)
        headers = _mix_headers(mix_plan)
        songs = {s: p for s, p in (("a", path_a), ("c", path_c)) if s in analyze_songs}
        if songs:
            headers["X-Mix-Analysis"] = json.dumps({s: await run_in_threadpool(_song_info, p) for s, p in songs.items()})

        logger.info("Mix [%s] done at %.1fs: %d B, headers %s", ref, time.monotonic() - started,
                    os.path.getsize(tmp_out), {k: len(v) for k, v in headers.items()})
        headers["X-Request-Id"] = ref

        return FileResponse(
            tmp_out,
            media_type=MEDIA_TYPES[format],
            filename=f"mix.{format}",
            headers=headers,
            background=BackgroundTask(_cleanup, *owned, tmp_out),
        )
    except HTTPException as e:
        logger.warning("Mix [%s] refused at %.1fs: %s %s", ref, time.monotonic() - started, e.status_code, e.detail)
        _cleanup(*owned, tmp_out)
        raise
    except (ValueError, RuntimeError) as e:
        logger.warning("Mix [%s] not possible at %.1fs: %s", ref, time.monotonic() - started, e, exc_info=True)
        _cleanup(*owned, tmp_out)
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Mix [%s] failed at %.1fs (analysis_id=%s)", ref, time.monotonic() - started, analysis_id)
        _cleanup(*owned, tmp_out)
        raise HTTPException(status_code=500, detail=str(e)) from e


async def _emit(job: MixJob, job_id: str, name: str, status: str, error_message: str | None = None) -> None:
    """SSEProgressDTO-shaped event (id/name/status/errorMessage) — matches the
    com.semantyca.core / io.kneo.broadcaster SSE progress convention so aivox
    can deserialize it directly. status is PROCESSING, DONE or ERROR."""
    async with job.changed:
        job.events.append({"id": job_id, "name": name, "status": status, "errorMessage": error_message})
        job.changed.notify_all()


async def _run_mix_job(job: MixJob, job_id: str, tmp_a: str, tmp_c: str, tmp_b: list[str], seconds: float,
                       keylock: bool, head_sec: float, tail_sec: float, fmt: str, grid: str,
                       analysis: MixAnalysis | None, user_plan: dict | None, owned: list[str],
                       transition_only: bool = False, a_offset_sec: float = 0.0, c_offset_sec: float = 0.0,
                       use_strategies: bool = False, fragment_a_id: str | None = None,
                       fragment_c_id: str | None = None) -> None:
    tmp_out = None
    try:
        fd, tmp_out = tempfile.mkstemp(suffix=f".{fmt}")
        os.close(fd)
        loop = asyncio.get_running_loop()

        def progress(name: str) -> None:
            asyncio.run_coroutine_threadsafe(_emit(job, job_id, name, "PROCESSING"), loop)

        if tmp_b:
            job.plan = await run_in_threadpool(
                render_chain, tmp_a, tmp_b, tmp_c, tmp_out, head_sec, tail_sec, progress, fmt)
        else:
            # Mixdeck's jobs get the classic plan; the special strategies only when asked for.
            get_stems = None
            if use_strategies and user_plan is None and analysis is None and fragment_a_id and fragment_c_id:
                get_stems = lambda: _stems_for(fragment_a_id, fragment_c_id, tmp_a, tmp_c, progress)  # noqa: E731
            job.plan, stems = await run_in_threadpool(_plan_for, tmp_a, tmp_c, analysis, user_plan, seconds, grid,
                                                      use_strategies, progress, get_stems,
                                                      made_for={"source": "mix", "song_a": fragment_a_id,
                                                                "song_c": fragment_c_id, **job.names})
            if transition_only:
                job.plan["transition"] = _transition_info(job.plan, a_offset_sec, c_offset_sec, keylock)
            await _emit(job, job_id, "Rendering the mix", "PROCESSING")
            await run_in_threadpool(render_mix, job.plan, tmp_a, tmp_c, tmp_out, keylock, fmt, transition_only, stems)
        job.result_path = tmp_out
        job.status = "done"
        await _emit(job, job_id, "Mix ready", "DONE")
    except (ValueError, RuntimeError) as e:
        job.status = "error"
        job.error = str(e)
        _cleanup(tmp_out)
        await _emit(job, job_id, "Mix failed", "ERROR", str(e))
    except Exception as e:
        logger.exception("Mix job failed for %s / %s", tmp_a, tmp_c)
        job.status = "error"
        job.error = str(e)
        _cleanup(tmp_out)
        await _emit(job, job_id, "Mix failed", "ERROR", str(e))
    finally:
        security.release_mix_slot()
        _cleanup(*owned)


@app.post("/mix/jobs", status_code=202)
async def create_mix_job(
    file_a: UploadFile | None = File(None, description="outgoing track (tail is analyzed); omit with analysis_id"),
    file_c: UploadFile | None = File(None, description="incoming track (head is analyzed unless files_b is given); omit with analysis_id"),
    files_b: list[UploadFile] | None = File(None, description="optional effect/voice tracks between A and C, in play order (not analyzed)"),
    fragment_a_id: str | None = Form(None, description="outgoing track as a sound fragment id (original file is resolved from storage); alternative to file_a"),
    fragment_c_id: str | None = Form(None, description="incoming track as a sound fragment id; alternative to file_c"),
    analysis_id: str | None = Form(None, description="use the files (and maps) of a /mix/analyze result"),
    plan: str | None = Form(None, description="JSON mix plan to render as given (e.g. an edited suggested_plan)"),
    seconds: float = Form(DEFAULT_MIX_SECONDS),
    keylock: bool = Form(True),
    head_sec: float = Form(HEAD_SEC),
    tail_sec: float = Form(TAIL_SEC),
    format: str = Form(DEFAULT_MIX_FORMAT, description="output format: opus or wav"),
    grid: str | None = Form(None, description="beat-grid phase source: beats (detected beats, default) or kicks (low-band onsets, falling back to beats); defaults to the analysis's grid with analysis_id"),
    transition_only: bool = Form(False, description="return only the transition clip (plan.transition) instead of the whole A->C mix; ignored with files_b"),
    a_offset_sec: float = Form(0.0, description="with transition_only: position in the full song where the uploaded file_a excerpt starts"),
    c_offset_sec: float = Form(0.0, description="with transition_only: position in the full song where the uploaded file_c excerpt starts"),
    strategies: bool = Form(False, description="with transition_only: plan as /mix does, with the special strategies (holds, tempo ramp, effects, drops) chosen with the AI models, and stream what the AI heard and how it chooses as progress events"),
) -> dict:
    """Start a /mix run in the background and return a job_id immediately.
    Progress streams from GET /mix/jobs/{job_id}/events (SSE); the finished
    mix (Ogg Opus by default) is fetched from GET /mix/jobs/{job_id}/result.
    With transition_only and strategies the events include the AI's choice of
    strategy, e.g. "AI heard Deep House into Techno: both danceable, they sound
    alike", "AI weighs the endings: Echo 58%, Filter Sweep 21%, ...", "AI chose
    Echo Out"."""
    analysis = _get_analysis(analysis_id) if analysis_id else None
    grid = grid or (analysis.grid if analysis else DEFAULT_MIX_GRID)
    owned: list[str] = []
    security.acquire_mix_slot()
    try:
        _check_format(format)
        _check_grid(grid)
        _check_offsets(a_offset_sec, c_offset_sec)
        user_plan = _check_plan(plan) if plan is not None else None
        tmp_a, tmp_c = await _mix_sources(_upload(file_a), _upload(file_c), analysis, owned, fragment_a_id, fragment_c_id)
        tmp_b = await _save_uploads(_present(files_b), owned)
    except HTTPException:
        security.release_mix_slot()
        _cleanup(*owned)
        raise
    except ValueError as e:
        security.release_mix_slot()
        _cleanup(*owned)
        raise HTTPException(status_code=400, detail=str(e)) from e
    except BaseException:
        security.release_mix_slot()
        _cleanup(*owned)
        raise
    job_id = uuid.uuid4().hex
    job = MixJob(format=format)
    job.names = _names(file_a, file_c)
    _mix_jobs[job_id] = job
    task = asyncio.create_task(
        _run_mix_job(job, job_id, tmp_a, tmp_c, tmp_b, seconds, keylock, head_sec, tail_sec, format, grid,
                     analysis, user_plan, owned, transition_only, a_offset_sec, c_offset_sec,
                     transition_only and strategies, fragment_a_id, fragment_c_id))
    _mix_tasks.add(task)
    task.add_done_callback(_mix_tasks.discard)
    return {"job_id": job_id}


@app.get("/mix/jobs/{job_id}/events")
async def mix_job_events(job_id: str) -> StreamingResponse:
    job = _mix_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")

    async def event_stream():
        """Replays all events so far, then follows new ones; sends an SSE comment
        every SSE_KEEPALIVE_SECONDS of silence so proxies don't time the stream out."""
        sent = 0
        while True:
            async with job.changed:
                if sent >= len(job.events):
                    try:
                        await asyncio.wait_for(job.changed.wait(), SSE_KEEPALIVE_SECONDS)
                    except TimeoutError:
                        pass
                pending = job.events[sent:]
            if not pending:
                yield ": keepalive\n\n"
                continue
            for event in pending:
                yield f"data: {json.dumps(event)}\n\n"
            sent += len(pending)
            if pending[-1]["status"] in ("DONE", "ERROR"):
                break

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/mix/jobs/{job_id}/result")
async def mix_job_result(job_id: str) -> FileResponse:
    job = _mix_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    if job.status == "error":
        _mix_jobs.pop(job_id, None)
        raise HTTPException(status_code=400, detail=job.error)
    if job.status != "done" or not job.result_path:
        raise HTTPException(status_code=409, detail="job not finished yet")

    # Pop immediately so a duplicate/concurrent fetch gets a clean 404 rather
    # than racing the background file delete below.
    _mix_jobs.pop(job_id, None)

    return FileResponse(
        job.result_path,
        media_type=MEDIA_TYPES[job.format],
        filename=f"mix.{job.format}",
        headers=_mix_headers(job.plan),
        background=BackgroundTask(_cleanup, job.result_path),
    )


def _live_plan(path_a: str, path_c: str, strategies: bool, fragment_a_id: str, fragment_c_id: str,
               log: Callable[[str], None], with_plus: bool = True) -> tuple[dict, dict | None]:
    """The plan of a live show's transition, as /mix/jobs makes it."""
    get_stems = None
    if strategies:
        get_stems = lambda: _stems_for(fragment_a_id, fragment_c_id, path_a, path_c, log)  # noqa: E731
    plan, stems = _plan_for(path_a, path_c, None, None, DEFAULT_MIX_SECONDS, DEFAULT_MIX_GRID, strategies, log,
                            get_stems, with_plus=with_plus, made_for={"source": "radio", "song_a": fragment_a_id,
                                                      "song_c": fragment_c_id})
    log(f"planned: {_plan_summary(plan)}")
    return plan, stems


def _render_pair(path_a: str, path_c: str, a: str, c: str, log: Callable[[str], None],
                 render_pair: Callable, with_plus: bool = True) -> tuple[float, str, float, str]:
    plan, stems = _live_plan(path_a, path_c, True, a, c, log, with_plus)
    return (render_pair(plan, stems), plan.get("strategy", "classic"), *plan_stretch(plan))


@app.post("/mix/broadcast", dependencies=[Depends(security.mix_slot)])
async def broadcast_mix(fragment_a_id: uuid.UUID = Form(...), fragment_c_id: uuid.UUID = Form(...),
                        x_request_id: str | None = Header(None)) -> FileResponse:
    """Full WAV for aiVOX. X-Mix-C-Start-Sec is C's entry on the rendered timeline."""
    a, c = str(fragment_a_id), str(fragment_c_id)
    ref = _request_ref(x_request_id)
    owned: list[str] = []
    try:
        path_a, path_c = await _mix_sources(None, None, None, owned, a, c)
        log = lambda step: logger.info("Broadcast [%s] %s", ref, step)
        fd, output = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        owned.append(output)
        entry, strategy, rate, stretch = await run_in_threadpool(
            _render_pair, path_a, path_c, a, c, log,
            lambda plan, stems: render_broadcast(plan, path_a, path_c, output, stems))
        response = FileResponse(output, media_type=MEDIA_TYPES["wav"], background=BackgroundTask(_cleanup, *owned),
                                headers={"X-Mix-C-Start-Sec": str(entry), "X-Request-Id": ref,
                                         "X-Mix-Strategy": str(strategy), "X-Mix-Rate": str(rate),
                                         "X-Mix-Stretch": stretch})
        owned.clear()  # response now owns the files
        return response
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        _cleanup(*owned)


def _party_plan(path_a: str, path_c: str, strategies: bool, fragment_a_id: str, fragment_c_id: str,
                log: Callable[[str], None], dj_seconds: float | None, deadline: float,
                allowed: frozenset[str] | None = None) -> tuple[dict, dict | None]:
    """Only live HLS has a playback deadline. Never separate stems on this path."""
    def cached():
        if deadline - time.monotonic() < live.ADVANCED_LEAD_SEC:
            return None
        a = stem_store.stored_edge(fragment_a_id, "tail")
        if not a or deadline - time.monotonic() < live.ADVANCED_LEAD_SEC:
            return None
        c = stem_store.stored_edge(fragment_c_id, "head")
        return {"a": a, "c": c} if c else None

    plan, stems = _plan_for(path_a, path_c, None, None, DEFAULT_MIX_SECONDS, DEFAULT_MIX_GRID,
                            strategies and dj_seconds is None, log, cached, dj_seconds=dj_seconds, allowed=allowed,
                            made_for={"source": "radio_live", "song_a": fragment_a_id, "song_c": fragment_c_id})
    if dj_seconds is not None and plan["score"]["dj_vocal_overlap"] > 0:
        stems = cached()
    log(f"planned: {_plan_summary(plan)}")
    return plan, stems


live.setup(live.Hooks(
    fragment_exists=lambda fragment_id: bool(get_original_file_key(fragment_id)),
    resolve_file=lambda fragment_id: _resolve_file(fragment_id, None),
    plan=_party_plan,
    song_tags=get_song_tags,
))
app.include_router(live.router)


def _resolve_file(sound_fragment_id: str, path: str | None) -> tuple[str, bool]:
    """Prefer the local original if it's still on disk (optimization); otherwise
    materialize the ORIGINAL (non-opus) file from Hetzner, resolving its key from
    _files by the SoundFragment id. Returns (local_path, is_temp) — is_temp marks
    a downloaded copy spectra must delete."""
    path = security.allowed_analyze_path(path)
    if path and os.path.isfile(path):
        return path, False
    file_key = get_original_file_key(sound_fragment_id)
    if not file_key:
        raise FileNotFoundError(
            f"No local path {path!r} and no original file in _files for SF={sound_fragment_id}"
        )
    return download_to_temp(file_key), True


def _store_stems(sound_fragment_id: str, path: str) -> None:
    """Make and keep the song's stems for later transitions (stems.py); a song
    without them is still mixed, without stems."""
    if not (STEMS_ON_ANALYZE and stem_store.available()):
        return
    try:
        stem_store.make_and_store(sound_fragment_id, path)
    except Exception as e:
        logger.warning("Stems of SF=%s not made: %s", sound_fragment_id, e)


def _label_language(sound_fragment_id: str, code: str) -> None:
    try:
        label = add_language_label(sound_fragment_id, code)
        logger.info("Language of SF=%s is %s, label %s", sound_fragment_id, code, label or "missing")
    except Exception as e:
        logger.warning("Language label of SF=%s not set: %s", sound_fragment_id, e)


def _resume_analyses() -> None:
    """Run the analyses still due from before this start, one at a time."""
    try:
        due = pending_analyses()
    except Exception:
        logger.exception("Pending analyses not read")
        return
    for sound_fragment_id, token in due:
        try:
            if claim_pending(sound_fragment_id, token, MAX_RESUMES):
                logger.info("Resuming analysis of SF=%s", sound_fragment_id)
                _analyses.submit(_analyze_and_store, sound_fragment_id, None, token).result()
            else:
                clear_pending(sound_fragment_id, token)
                logger.warning("Analysis of SF=%s given up", sound_fragment_id)
        except Exception:
            logger.exception("Analysis of SF=%s not resumed", sound_fragment_id)


# One analysis at a time: each may take gigabytes (Demucs, Whisper), and a batch of
# uploads asks for all of them at once.
_analyses = ThreadPoolExecutor(max_workers=1, thread_name_prefix="analysis")


def _analyze_and_store(sound_fragment_id: str, path: str | None, token: str | None = None) -> None:
    local_path, is_temp = None, False
    try:
        local_path, is_temp = _resolve_file(sound_fragment_id, path)
        result = analyze(local_path)
        result.pop("file", None)  # local/temp path is not meaningful to persist
        updated = save_analysis(sound_fragment_id, result)
        if updated:
            logger.info("Analyzed and stored SF=%s (temp=%s)", sound_fragment_id, is_temp)
            # Saved first: the language is slow and heavy, and must not cost the rest.
            sung = language.detect(local_path)
            if sung:
                save_analysis(sound_fragment_id, result | {"language": sung})
                if sung["code"]:
                    _label_language(sound_fragment_id, sung["code"])
            _store_stems(sound_fragment_id, local_path)
            if token:
                clear_pending(sound_fragment_id, token)
        else:
            logger.warning("SF=%s not found in DB; analysis discarded", sound_fragment_id)
    except Exception:
        logger.exception("Analysis failed for SF=%s", sound_fragment_id)
    finally:
        # Only delete copies spectra downloaded itself; never the shared local
        # original (that belongs to datanest / metriq cleanup).
        if is_temp and local_path and os.path.exists(local_path):
            os.remove(local_path)


@app.post("/analyze", status_code=202)
def analyze_track(request: AnalyzeRequest) -> dict:
    """Accept a file reference over REST, acknowledge immediately (202), and run
    analysis in the background, after those asked for before it. On success the result is written to the
    SoundFragment's `add_info` column — it does NOT come back in the HTTP
    response."""
    try:
        token = mark_pending(request.soundFragmentId)
    except Exception as e:
        token = None
        logger.warning("Analysis of SF=%s not marked pending: %s", request.soundFragmentId, e)
    _analyses.submit(_analyze_and_store, request.soundFragmentId, request.path, token)
    return {"status": "accepted", "soundFragmentId": request.soundFragmentId}


@app.post("/mix/voice", dependencies=[Depends(security.mix_slot)])
async def voice_mix(fragment_c_id: uuid.UUID = Form(...), voices: list[UploadFile] = File(...),
                    gains: list[float] = Form(...), fragment_a_id: uuid.UUID | None = Form(None),
                    x_request_id: str | None = Header(None)) -> FileResponse:
    """Ordered speech into C, or an optional opening and a voiced A-to-C transition."""
    from dj import render_voice

    if not 1 <= len(voices) <= 2 or len(gains) != len(voices) or any(not 0 < g < float("inf") for g in gains):
        raise HTTPException(400, "expected one or two voices with positive gains")
    owned = []
    ref = _request_ref(x_request_id)
    try:
        paths = await _save_uploads(voices, owned)
        c = str(fragment_c_id)
        fd, output = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        owned.append(output)
        if fragment_a_id:
            a = str(fragment_a_id)
            path_a, path_c = await _mix_sources(None, None, None, owned, a, c)
            entry, strategy, rate, stretch = await run_in_threadpool(
                _render_pair, path_a, path_c, a, c, lambda step: logger.info("Voice [%s] %s", ref, step),
                lambda plan, stems: render_voice(path_c, paths, gains, output, path_a, plan, stems),
                False)  # no plus under the DJ: the words stay clear
        else:
            path_c, temporary = await run_in_threadpool(_resolve_file, c, None)
            if temporary:
                owned.append(path_c)
            entry = await run_in_threadpool(render_voice, path_c, paths, gains, output, None, None, None)
            strategy, rate, stretch = "intro", 1.0, "none"
        response = FileResponse(output, media_type="audio/wav", background=BackgroundTask(_cleanup, *owned),
                                headers={"X-Mix-C-Start-Sec": str(entry), "X-Request-Id": ref,
                                         "X-Mix-Strategy": str(strategy), "X-Mix-Rate": str(rate),
                                         "X-Mix-Stretch": stretch})
        owned.clear()
        return response
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        _cleanup(*owned)


@app.post("/mix/jingle", dependencies=[Depends(security.mix_slot)])
async def jingle_mix(jingle_id: uuid.UUID = Form(...), content_id: uuid.UUID = Form(...),
                     outro_id: uuid.UUID | None = Form(None), background_id: uuid.UUID | None = Form(None),
                     intro: UploadFile | None = File(None), gain: float = Form(1.0, gt=0, allow_inf_nan=False),
                     x_request_id: str | None = Header(None)) -> FileResponse:
    """One playlist item. An outro identifies a bulletin, otherwise content is a song."""
    from dj import render_jingle

    if background_id and not outro_id:
        raise HTTPException(400, "background requires an outro")
    owned = []
    try:
        sources = []
        for fragment in (jingle_id, content_id, outro_id, background_id):
            path = None
            if fragment:
                path, temporary = await run_in_threadpool(_resolve_file, str(fragment), None)
                if temporary:
                    owned.append(path)
            sources.append(path)
        voice = (await _save_uploads([intro], owned))[0] if intro else None
        fd, output = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        owned.append(output)
        await run_in_threadpool(render_jingle, *sources, voice, gain, output)
        response = FileResponse(output, media_type="audio/wav", background=BackgroundTask(_cleanup, *owned),
                                headers={"X-Mix-C-Start-Sec": "0", "X-Request-Id": _request_ref(x_request_id),
                                         "X-Mix-Strategy": "bulletin" if outro_id else "jingle",
                                         "X-Mix-Rate": "1.0", "X-Mix-Stretch": "none"})
        owned.clear()
        return response
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        _cleanup(*owned)
