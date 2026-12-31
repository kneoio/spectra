"""Live party shows for jesoos: one HLS stream per player show, mixed here.

jesoos creates a session (keyed by an unguessable slug made by the app) and
appends items one at a time, just in time: a song (sound fragment) and
optionally the DJ's speech (a TTS file on the shared disk) over the transition
into it or between the songs. spectra mixes each transition when its item
arrives and plays the song through; the player opens only
GET /live/{slug}/index.m3u8 and its chunks.

The stream:
- One FFmpeg hls muxer per session encodes 16-bit PCM written to its stdin
  into AAC chunks of CHUNK_SEC in MPEG-TS, listed in a sliding-window live
  playlist of LIST_SIZE chunks. Chunks and playlist are files in the
  session's directory, served as they are.
- PCM is written at the pace of the player: at most LEAD_SEC ahead of where
  the player is estimated to be (wall time since its first fetch, never past
  what it has fetched). So a paused player pauses the show, and a few seconds
  only are ever encoded but not yet fetched.
- Up to HOLD_SEC of the current song are held back until the next item
  is known: its transition replaces that tail. When the stream reaches the
  held tail while the next item's transition is still rendering, it waits for
  it. When it reaches it with no next item, the song plays to its end, the
  encoder is closed so its last chunk is listed, and the stream waits; a
  later item then starts like the first one (its intro, no transition). Each
  new run of the encoder is marked #EXT-X-DISCONTINUITY.
- Pause stops the show where it is: nothing more is written and the clock stands, so the player
  may stop fetching for up to PAUSE_MAX_SEC. Resume goes on; the player loads the playlist again and
  starts at the live edge, where the show stopped.
- Interrupt drops everything not yet written to the encoder (the rest of the
  current song, queued items and their renders), writes a FADE_OUT_SEC fade
  of the cut audio and closes the encoder: the player hears the cut within
  about one chunk after what it has already fetched.
- Rendering is lazy: only the transition into the next item is rendered, and
  only songs that are current or next are decoded.

A session may be given lists of allowed mix types (mixer.MIX_TYPES) per scene
when it is created. An item names its scene; the transition into it, and the
speech with it, are then made of that scene's types only, and while such a late
mix renders, the current song goes on into its held tail instead of stalling.

Only jesoos calls the control endpoints (there is no authentication in spectra:
the proxy must expose only the GETs of the playlist and its chunks)."""

import asyncio
import json
import logging
import os
import re
import shutil
import tempfile
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np
from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

import security
from dj import (C_LOUDNESS_SEC, MAX_BLEND_SEC, MUSIC_UNDER_DB, VOICE_MODES, dj_clip, intro_clip, live_bridge,
                loudness_db, music_bridge, plan_stretch, voice_clip, voice_over_end)
from mixer import DJ_OVER_MUSIC, NoFit, allows, mix_list
from render import FFMPEG_PATH, RENDER_SR, limit_peaks, load_audio
from worker import run_in_threadpool

SR = RENDER_SR
CHUNK_SEC = 2
LIST_SIZE = 8
LEAD_SEC = 8.0
HOLD_SEC = 40.0
# Keep expensive effects and storage lookups away from the playback deadline.
ADVANCED_LEAD_SEC = 12.0
PLAN_LEAD_SEC = 5.0
FADE_OUT_SEC = 0.4
IDLE_SEC = 120.0
PAUSE_MAX_SEC = 900.0
ENDED_TTL_SEC = 3600.0
REAP_INTERVAL_SEC = 60.0
TICK_SEC = 0.2
WRITE_BLOCK = SR // 2
ENCODER_CLOSE_TIMEOUT_SEC = 15.0
AAC_BITRATE = "160k"
# Catch intersample peaks on the continuous stream, including unprocessed song
# bodies. Leave room for AAC synthesis and compensate the limiter's lookahead
# so HLS tags stay on the original PCM timeline.
AAC_CEILING_DB = -4.5
AAC_FILTER = (f"aresample={SR * 4},alimiter=limit={10 ** (AAC_CEILING_DB / 20):.6f}:"
              f"attack=10:release=100:level=0:latency=1,aresample={SR}")
LIVE_DIR = os.environ.get("SPECTRA_LIVE_DIR", os.path.join(tempfile.gettempdir(), "spectra_live"))
PLAYLIST = "index.m3u8"
SLUG_RE = re.compile(r"[A-Za-z0-9_-]{8,128}")
CHUNK_RE = re.compile(r"seg_\d{6,}\.ts")
PLAYLIST_TYPE = "application/vnd.apple.mpegurl"
CHUNK_TYPE = "video/mp2t"

logger = logging.getLogger("spectra.live")
router = APIRouter()


@dataclass
class Hooks:
    """What the live engine takes from the service: whether a sound fragment
    has an original file, the original as a local file (path, is_temp), and the
    plan of a transition (plan, stems) for (path_a, path_c, strategies,
    fragment_a_id, fragment_c_id, log, dj_seconds, deadline), and the song tags."""
    fragment_exists: Callable[[str], bool]
    resolve_file: Callable[[str], tuple[str, bool]]
    plan: Callable[..., tuple[dict, dict | None]]
    song_tags: Callable[[str], dict] = lambda fragment_id: {}


_hooks: Hooks | None = None


def setup(hooks: Hooks) -> None:
    global _hooks
    _hooks = hooks


def _int16(x: np.ndarray) -> np.ndarray:
    if x.size and (x.max() > 1 or x.min() < -1):
        x = limit_peaks(x)
    return np.clip(np.round(x * 32767.0), -32768, 32767).astype(np.int16)


def _cleanup(path: str | None) -> None:
    if path and os.path.exists(path):
        os.remove(path)


@dataclass
class Item:
    item_id: str
    fragment_id: str | None  # None: the DJ's voice alone, no song (tts_path is then set)
    tts_path: str | None
    voice_mode: str | None
    strategies: bool
    generation: int
    title: str | None = None  # the song's title, artist and slug, written into the playlist for the player
    artist: str | None = None
    slug_name: str | None = None
    tags: dict = field(default_factory=dict)  # the song's genres, labels and analysis, for the playlist
    remaining_sec: int | None = None  # estimated party time left from this item's start, from jesoos
    level_db: float | None = None  # a voice alone is brought to this loudness, that of the song before it
    length_sec: float | None = None  # estimated stream length of the item, set when it is rendered
    state: str = "queued"  # queued, rendering, ready, playing, done, failed, dropped
    path: str | None = None
    is_temp: bool = False
    audio: np.ndarray | None = None  # the song, int16 stereo at SR
    clip: np.ndarray | None = None  # the transition (or intro) into it, int16
    from_item: str | None = None  # the item it was mixed from, None for an intro
    a_start: int = 0  # with from_item: where in that item's song the clip starts (sample)
    c_resume: int = 0  # where in the song its body continues after the clip (sample)
    info: dict | None = None
    start_sec: float | None = None  # stream time where its audio starts
    error: str | None = None
    allowed: frozenset[str] | None = None  # the mix types into it, None: all, chosen as without a list

    def release(self) -> None:
        self.audio = None
        self.clip = None
        if self.is_temp:
            _cleanup(self.path)
            self.is_temp = False


@dataclass
class Session:
    slug: str
    dir: str
    scene_mixes: dict[str, frozenset[str]] = field(default_factory=dict)  # scene id -> its allowed mix types
    created: float = field(default_factory=time.monotonic)
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))  # stream sec 0, for the playlist's times
    state: str = "waiting"  # waiting, running, ended
    ended_reason: str | None = None
    ended_at: float | None = None
    unheard_sec: float = 0.0  # at the end: how much of the stream the player had still to play
    end_requested: bool = False
    generation: int = 0
    items: list[Item] = field(default_factory=list)
    pending: list[Item] = field(default_factory=list)  # appended, not yet current, in play order
    pieces: deque = field(default_factory=deque)  # (int16 audio, item_id) committed before cur's body
    cur: Item | None = None
    pos: int = 0  # next sample of cur's song to write
    limit: int = 0  # cur's body is written up to here; < len while its tail is held
    startup_wait: float | None = None  # monotonic time when a very short intro first needed a successor
    produced: int = 0  # samples written to the encoder(s)
    marks: list = field(default_factory=list)  # (stream sec, item_id) where each item's audio starts
    last_item: str | None = None
    proc: asyncio.subprocess.Process | None = None
    proc_log: object = None
    segments: dict = field(default_factory=dict)  # chunk name -> (start sec, end sec)
    listed_end: float = 0.0
    fetched_end: float = 0.0
    clock: float = 0.0  # estimated play position: wall time since first fetch, <= fetched_end
    last_fetch: float | None = None
    last_fetch_at: str | None = None
    paused_at: float | None = None  # while paused: nothing is written, the clock stands, no fetch is expected
    errors: list = field(default_factory=list)
    io: asyncio.Lock = field(default_factory=asyncio.Lock)
    task: asyncio.Task | None = None
    renders: set = field(default_factory=set)

    # --- the timeline --------------------------------------------------

    def _hold(self, item: Item, start: int) -> int:
        # Leave room to poll the producer after the initial encoder burst.
        # A previous transition may already have used much of a short song.
        remaining = len(item.audio) - start
        lead = round((LEAD_SEC + PLAN_LEAD_SEC) * SR)
        reserve = min(round(HOLD_SEC * SR), remaining // 2, max(CHUNK_SEC * SR, remaining - lead))
        return len(item.audio) - reserve

    def _make_current(self, item: Item) -> None:
        if item.clip is not None and len(item.clip):
            self.pieces.append((item.clip, item.item_id))
        item.clip = None
        item.state = "playing"
        self.cur = item
        self.startup_wait = None
        self.pos = item.c_resume
        self.limit = self._hold(item, self.pos)

    def _finish_current(self) -> None:
        if self.cur:
            self.cur.state = "done"
            self.cur.release()
        self.cur = None

    def _take(self, n: int) -> tuple[np.ndarray, str] | None:
        """Up to n samples of what plays next and the item they belong to, or
        None if nothing can be written now (waiting for a render, or dry)."""
        while True:
            if self.pieces:
                audio, item_id = self.pieces[0]
                if len(audio) <= n:
                    self.pieces.popleft()
                    return audio, item_id
                self.pieces[0] = (audio[n:], item_id)
                return audio[:n], item_id
            cur = self.cur
            if cur is not None:
                if self.pos < self.limit:
                    end = min(self.limit, self.pos + n)
                    block = cur.audio[self.pos:end]
                    self.pos = end
                    return block, cur.item_id
                if self.limit < len(cur.audio):  # at the held tail
                    head = self.pending[0] if self.pending else None
                    if head is None:
                        # Only commit this block. A late append can still mix
                        # into the part of the tail we haven't sent to FFmpeg.
                        self.limit = min(self.pos + n, len(cur.audio))
                        continue
                    if head.state == "ready" and head.from_item == cur.item_id:
                        self.pending.pop(0)
                        self._finish_current()
                        self._make_current(head)
                        continue
                    if (head.allowed is not None and head.state != "ready" and self.fetched_end > 0
                            and self.produced / SR - self.clock < PLAN_LEAD_SEC):
                        # The player is running short: go on with the song; the render is redone if it
                        # comes too late for the part already sent.
                        self.limit = min(self.pos + n, len(cur.audio))
                        continue
                    return None  # the transition into head is still rendering
                self._finish_current()
                continue
            head = self.pending[0] if self.pending else None
            if head is not None and head.state == "ready" and head.from_item is None:
                self.pending.pop(0)
                self._make_current(head)
                continue
            return None

    def _ready_sec(self) -> float:
        """Audio that plays from the write position on before the stream needs
        what it does not have yet: what is committed, the held tail if no item
        follows (it then plays to its end), and the next item once rendered."""
        n = sum(len(a) for a, _ in self.pieces)
        cur = self.cur
        head = self.pending[0] if self.pending else None
        if cur is not None:
            n += max(0, self.limit - self.pos)
            if self.limit < len(cur.audio) and head is None:
                n += len(cur.audio) - self.limit
        if head is not None and head.state == "ready":
            n += len(head.clip)
            if len(self.pending) == 1:
                n += len(head.audio) - head.c_resume
            else:
                n += self._hold(head, head.c_resume) - head.c_resume
        return n / SR

    def _due_sec(self) -> float | None:
        """Seconds to the preferred transition deadline. Zero means append
        immediately while there is still uncommitted audio."""
        cur = self.cur
        if cur is None or self.pending or self.limit >= len(cur.audio):
            return None
        until = self.produced + sum(len(a) for a, _ in self.pieces) + self.limit - self.pos
        return max(0.0, until / SR - LEAD_SEC - self.clock)

    def _dry(self) -> bool:
        return not self.pieces and self.cur is None and not self.pending

    # --- rendering ---------------------------------------------------------

    def _advance(self) -> None:
        """Start the render of the next item where it is due."""
        if not self.pending or self.pending[0].state != "queued":
            return
        head = self.pending[0]
        cur = self.cur
        a_item = cur if cur is not None and self.limit < len(cur.audio) and head.fragment_id else None
        if head.fragment_id is None and cur is not None:
            # A voice alone follows the song's end, which then plays out whole, at the song's loudness.
            # As dj_over_music it goes over the end not yet played.
            if head.allowed is not None and DJ_OVER_MUSIC in head.allowed and self.limit < len(cur.audio):
                a_item = cur
            else:
                self.limit = len(cur.audio)
            head.level_db = loudness_db(cur.audio[-int(C_LOUDNESS_SEC * SR):].astype(np.float64) / 32767.0)
        head.state = "rendering"
        head.from_item = a_item.item_id if a_item else None
        task = asyncio.create_task(self._render(head, a_item, self.limit / SR if a_item else 0.0))
        self.renders.add(task)
        task.add_done_callback(self.renders.discard)

    async def _render(self, item: Item, a_item: Item | None, earliest_sec: float) -> None:
        started = time.monotonic()
        kind = f"from {a_item.item_id}" if a_item else "as an intro"
        try:
            async with security.live_mix_slot():
                logger.info("Live [%s] rendering %s (SF=%s, voice %s, strategies=%s) %s", self.slug, item.item_id,
                            item.fragment_id, item.voice_mode or "none", item.strategies, kind)
                await run_in_threadpool(self._render_sync, item, a_item, earliest_sec)
        except Exception as e:
            if item.generation != self.generation:
                item.release()
                return
            logger.error("Live [%s] item %s failed after %.1fs: %s", self.slug, item.item_id,
                         time.monotonic() - started, e, exc_info=not isinstance(e, (ValueError, FileNotFoundError)))
            self._fail(item, str(e))
            return
        if item.generation != self.generation or item.state != "rendering":
            item.release()
            return
        if a_item is not None:
            if self.cur is not a_item or item.a_start < self.pos:
                # Never replay a tail that has already gone to the encoder.
                logger.warning("Live [%s] missed transition into %s, requeuing", self.slug, item.item_id)
                item.release()
                item.state = "queued"
                return
            self.limit = item.a_start
        item.state = "ready"
        logger.info("Live [%s] item %s ready in %.1fs: %s", self.slug, item.item_id, time.monotonic() - started,
                    item.info)

    def _render_sync(self, item: Item, a_item: Item | None, earliest_sec: float) -> None:
        if item.fragment_id is None:
            if a_item is not None:
                earliest = round(earliest_sec * SR)
                voice = load_audio(item.tts_path)
                if not voice.any() or not np.isfinite(voice).all():
                    raise ValueError("invalid DJ recording")
                clip, start, info = voice_over_end(a_item.audio[earliest:].astype(np.float64) / 32767.0, voice,
                                                   item.level_db)
                item.a_start, item.c_resume = earliest + start, 0
                item.clip, item.audio, item.info = _int16(clip), np.zeros((0, 2), dtype=np.int16), info
                item.length_sec = len(item.clip) / SR
                return
            clip, info = voice_clip(item.tts_path, item.level_db)
            item.c_resume = 0
            item.clip, item.audio, item.info = _int16(clip), np.zeros((0, 2), dtype=np.int16), info
            item.length_sec = len(item.clip) / SR
            return
        item.path, item.is_temp = _hooks.resolve_file(item.fragment_id)
        audio = load_audio(item.path)
        if not len(audio):
            raise ValueError("empty song")
        if not np.isfinite(audio).all():
            raise ValueError("invalid song samples")
        voice = None
        if item.tts_path:
            voice = load_audio(item.tts_path)
            if not voice.any() or not np.isfinite(voice).all():
                raise ValueError("invalid DJ recording")
        item.audio = _int16(audio)
        if a_item is None:
            clip, info = intro_clip(audio, voice, item.voice_mode, item.allowed)
        else:
            del audio  # do not hold a full floating-point copy through the render
            clip, info = self._transition(a_item, item, earliest_sec, voice)
            item.a_start = round(info["a_start_sec"] * SR)
        item.c_resume = round(info["c_resume_sec"] * SR)
        item.clip, item.info = _int16(clip), info
        item.length_sec = (len(item.clip) + len(item.audio) - item.c_resume) / SR

    def _transition(self, previous: Item, item: Item, earliest_sec: float,
                    voice: np.ndarray | None) -> tuple[np.ndarray, dict]:
        """Speech takes priority over effects. If the planned transition no
        longer fits the songs or the clock, keep both the song and the DJ."""
        tail = previous.audio
        earliest = round(earliest_sec * SR)
        seconds = len(voice) / SR if voice is not None else None
        over_music = voice is not None and item.allowed is not None and DJ_OVER_MUSIC in item.allowed
        planned = voice is None or over_music or allows(item.allowed, "dj_blend")
        budget = (self.produced + self.limit - self.pos) / SR - self.clock

        def log(msg: str) -> None:
            logger.info("Live [%s] %s: %s", self.slug, item.item_id, msg)

        if planned and budget >= PLAN_LEAD_SEC and (seconds is None or seconds <= MAX_BLEND_SEC):
            try:
                clip = self._planned(previous, item, earliest_sec, voice, budget,
                                     MUSIC_UNDER_DB if over_music else None, log)
                if clip is not None:
                    if over_music:
                        clip[1]["strategy"] = DJ_OVER_MUSIC
                    return clip
            except NoFit as e:
                if item.allowed is None:
                    raise
                log(f"{e}; using {DJ_OVER_MUSIC if over_music else 'the plain ' + ('crossfade' if voice is None else 'bridge')}")
        if over_music:
            head = item.audio[:len(voice) + round(C_LOUDNESS_SEC * SR)].astype(float) / 32767
            n = min(2 * SR, max(0, len(tail) - earliest))
            clip, info = music_bridge(head, voice, tail[len(tail) - n:].astype(float) / 32767)
            info["a_start_sec"] = (len(tail) - round(info.pop("crossfade_sec") * SR)) / SR
            return clip, info
        head = item.audio[:round(C_LOUDNESS_SEC * SR)].astype(float) / 32767
        return live_bridge(tail, head, earliest, voice)

    def _planned(self, previous: Item, item: Item, earliest_sec: float, voice: np.ndarray | None, budget: float,
                 under_db: float | None, log: Callable[[str], None]) -> tuple[np.ndarray, dict] | None:
        """The planned transition, None if planning it used up the time."""
        tail = previous.audio
        earliest = round(earliest_sec * SR)
        advanced = voice is None and item.strategies and budget >= ADVANCED_LEAD_SEC
        dj_seconds = len(voice) / SR if voice is not None and item.voice_mode == "over" else None
        deadline = time.monotonic() + budget
        plan, stems = _hooks.plan(previous.path, item.path, advanced, previous.fragment_id,
                                  item.fragment_id, log, dj_seconds, deadline, item.allowed)
        if voice is None and not allows(item.allowed, plan["strategy"]):
            raise NoFit(f"{plan['strategy']} is not in the list")
        if deadline - time.monotonic() < CHUNK_SEC:
            return None
        clip, info = dj_clip(item.path, previous.path, plan, voice_mode=item.voice_mode, voice=voice,
                             stems=stems, earliest_a_sec=earliest_sec, under_db=under_db)
        if round(info["a_start_sec"] * SR) < earliest:
            # Possible after a late render: the song went on past where this mix would start.
            raise NoFit("transition does not fit the remaining audio")
        if not (round(info["a_start_sec"] * SR) < len(tail)
                and 0 <= round(info["c_resume_sec"] * SR) <= len(item.audio)
                and len(clip) == round(info["duration_sec"] * SR) > 0 and np.isfinite(clip).all()):
            raise ValueError("transition does not fit the remaining audio")
        rate, stretch = plan_stretch(plan)
        return clip, {**info, "strategy": plan["strategy"], "rate": rate, "stretch": stretch}

    def _fail(self, item: Item, error: str) -> None:
        item.state = "failed"
        item.error = error
        item.release()
        if item in self.pending:
            self.pending.remove(item)
        self.errors.append({"item_id": item.item_id, "error": error,
                            "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})

    # --- the encoder -------------------------------------------------------

    def _playlist(self) -> str:
        return os.path.join(self.dir, PLAYLIST)

    async def _start_encoder(self) -> None:
        flags = "delete_segments+omit_endlist+temp_file"
        if os.path.exists(self._playlist()):
            flags += "+append_list"  # continues the numbering, marked #EXT-X-DISCONTINUITY
        args = [FFMPEG_PATH, "-hide_banner", "-loglevel", "error", "-f", "s16le", "-ar", str(SR), "-ac", "2",
                "-i", "pipe:0", "-af", AAC_FILTER, "-c:a", "aac", "-b:a", AAC_BITRATE,
                "-f", "hls", "-hls_time", str(CHUNK_SEC),
                "-hls_list_size", str(LIST_SIZE), "-hls_flags", flags,
                "-hls_segment_filename", os.path.join(self.dir, "seg_%06d.ts"), self._playlist()]
        self.proc_log = open(os.path.join(self.dir, "ffmpeg.log"), "ab")
        self.proc = await asyncio.create_subprocess_exec(*args, stdin=asyncio.subprocess.PIPE,
                                                         stdout=asyncio.subprocess.DEVNULL, stderr=self.proc_log)
        logger.info("Live [%s] encoder started at %.1fs of the stream", self.slug, self.produced / SR)

    async def _write(self, block: np.ndarray, item_id: str) -> None:
        if self.proc is None:
            await self._start_encoder()
        if item_id != self.last_item:
            sec = self.produced / SR
            self.marks.append((sec, item_id))
            self.last_item = item_id
            for item in self.items:
                if item.item_id == item_id and item.start_sec is None:
                    item.start_sec = sec
        self.proc.stdin.write(np.ascontiguousarray(block).tobytes())
        await self.proc.stdin.drain()
        self.produced += len(block)

    async def _close_encoder(self) -> None:
        """Close the encoder's input, so it lists its last chunk, and wait for it."""
        proc, self.proc = self.proc, None
        if proc is None:
            return
        proc.stdin.close()
        try:
            code = await asyncio.wait_for(proc.wait(), ENCODER_CLOSE_TIMEOUT_SEC)
        except TimeoutError:
            proc.kill()
            code = await proc.wait()
        self.proc_log.close()
        self.scan()
        if code != 0:
            with open(os.path.join(self.dir, "ffmpeg.log"), "rb") as f:
                tail = f.read()[-2000:].decode(errors="replace")
            logger.error("Live [%s] encoder exited with %s: %s", self.slug, code, tail)
            self.errors.append({"item_id": None, "error": f"encoder exited with {code}: {tail[-300:]}",
                                "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        else:
            logger.info("Live [%s] encoder closed at %.1fs of the stream", self.slug, self.produced / SR)

    def scan(self) -> None:
        """Learn the stream times of newly listed chunks from the playlist."""
        try:
            with open(self._playlist()) as f:
                lines = f.read().splitlines()
        except FileNotFoundError:
            return
        duration = None
        for line in lines:
            if line.startswith("#EXTINF:"):
                duration = float(line[8:].split(",")[0])
            elif line and not line.startswith("#") and duration is not None:
                if line not in self.segments:
                    self.segments[line] = (self.listed_end, self.listed_end + duration)
                    self.listed_end += duration
                duration = None

    def tagged_playlist(self) -> str:
        """The playlist with each chunk's song, the way aivox lists it: #EXT-X-CUSTOM-SONG before the
        first listed chunk of a song, and "Title - Artist" on each chunk's #EXTINF. For the player's
        timelines: #EXT-X-CUSTOM-PARTY (start and estimated length of the whole show) before the first
        chunk, an #EXT-X-DATERANGE per song next to its #EXT-X-CUSTOM-SONG, and #EXT-X-PROGRAM-DATE-TIME
        on each chunk, all on one clock: started_at plus the stream time. Before the first chunk the
        playlist has no chunks, only the party tag (status warming_up)."""
        if os.path.exists(self._playlist()):
            with open(self._playlist()) as f:
                lines = f.read().splitlines()
        else:
            lines = ["#EXTM3U", "#EXT-X-VERSION:3", f"#EXT-X-TARGETDURATION:{CHUNK_SEC}", "#EXT-X-MEDIA-SEQUENCE:0"]
            if self.state == "ended":
                lines.append("#EXT-X-ENDLIST")
        by_id = {item.item_id: item for item in self.items}
        out: list[str] = []
        extinf = None
        shown = None
        party_shown = False
        for line in lines:
            if line.startswith("#EXTINF:"):
                extinf = line
                continue
            if extinf is not None and line and not line.startswith("#"):
                if not party_shown:
                    out.append(self._party_tag())
                    party_shown = True
                item = by_id.get(self._item_at(line))
                duration = extinf[8:].split(",")[0]
                span = self.segments.get(line)
                if span is not None:
                    out.append("#EXT-X-PROGRAM-DATE-TIME:" + self._utc(span[0]))
                if item is not None:
                    if item.item_id != shown:
                        song = {"title": item.title or "", "artist": item.artist or "", "slugName": item.slug_name or ""}
                        song.update(item.tags)
                        out.append("#EXT-X-CUSTOM-SONG:" + json.dumps(song, ensure_ascii=False, separators=(",", ":")))
                        daterange = self._daterange(item)
                        if daterange:
                            out.append(daterange)
                        shown = item.item_id
                    label = " - ".join(part for part in (item.title, item.artist) if part)
                    out.append(f"#EXTINF:{duration},{label}")
                else:
                    out.append(extinf)
                extinf = None
            out.append(line)
        if not party_shown:
            at = len(out) - 1 if out and out[-1] == "#EXT-X-ENDLIST" else len(out)
            out.insert(at, self._party_tag())
        return "\n".join(out) + "\n"

    def _utc(self, stream_sec: float) -> str:
        """The playlist clock time of a stream time, ISO 8601 UTC with milliseconds."""
        at = self.started_at + timedelta(seconds=stream_sec)
        return at.isoformat(timespec="milliseconds").replace("+00:00", "Z")

    def _daterange(self, item: Item) -> str | None:
        """The song's #EXT-X-DATERANGE: its start and estimated length, fixed once the song has started
        so every reload repeats the same values. A song mixed from the one before it carries X-STRATEGY,
        the mixing's name (mixer.Strategy value), and one with the DJ's voice X-VOICE (over or between)."""
        if item.start_sec is None or item.length_sec is None:
            return None
        attrs = [f'ID="{_quoted(item.item_id)}"', f'START-DATE="{self._utc(item.start_sec)}"',
                 f"DURATION={item.length_sec:.3f}"]
        if item.title:
            attrs.append(f'X-TITLE="{_quoted(item.title)}"')
        if item.artist:
            attrs.append(f'X-ARTIST="{_quoted(item.artist)}"')
        if item.info.get("strategy"):
            attrs.append(f'X-STRATEGY="{item.info["strategy"]}"')
        if item.info.get("stretch"):
            attrs.append(f'X-STRETCH="{item.info["stretch"]}"')
            attrs.append(f"X-RATE={item.info['rate']}")
        if item.info.get("voice"):
            attrs.append(f'X-VOICE="{item.info["voice"]["mode"]}"')
        return "#EXT-X-DATERANGE:" + ",".join(attrs)

    def _party_tag(self) -> str:
        """#EXT-X-CUSTOM-PARTY: when the show started and its estimated length, the time already played
        up to the latest started item plus what jesoos estimated is left from there (both null before
        the show starts), and the show's status: warming_up until its first chunk is listed, running
        from then on, finished once it has ended and the player has played what was left. The playlist
        ends with #EXT-X-ENDLIST as soon as the last chunk is listed, so finished follows it by up to
        about LEAD_SEC."""
        started = [item for item in self.items if item.start_sec is not None]
        party = {"startDate": None, "durationSec": None}
        if started:
            first = min(item.start_sec for item in started)
            party["startDate"] = self._utc(first)
            latest = [item for item in started if item.remaining_sec is not None]
            if latest:
                last = max(latest, key=lambda item: item.start_sec)
                party["durationSec"] = round(last.start_sec + last.remaining_sec - first)
        party["status"] = ("finished" if self._heard_out()
                           else "running" if os.path.exists(self._playlist()) else "warming_up")
        return "#EXT-X-CUSTOM-PARTY:" + json.dumps(party, separators=(",", ":"))

    def _heard_out(self) -> bool:
        """Whether the show has ended and the player is estimated to have played all of it."""
        return self.state == "ended" and time.monotonic() >= self.ended_at + self.unheard_sec

    def _item_at(self, chunk: str) -> str | None:
        """The item whose audio is in the middle of a listed chunk."""
        span = self.segments.get(chunk)
        if span is None:
            return None
        middle = (span[0] + span[1]) / 2
        current = None
        for sec, item_id in self.marks:
            if sec <= middle:
                current = item_id
        return current

    def fetched(self, name: str | None) -> None:
        now = time.monotonic()
        self.last_fetch = now
        self.last_fetch_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if name is None:
            return
        if name not in self.segments:
            self.scan()
        span = self.segments.get(name)
        if span:
            self.fetched_end = max(self.fetched_end, span[1])

    # --- the loop ----------------------------------------------------------

    async def run(self) -> None:
        last = time.monotonic()
        try:
            while self.state != "ended":
                await asyncio.sleep(TICK_SEC)
                now = time.monotonic()
                dt, last = now - last, now
                if self.paused_at is not None:
                    if now - self.paused_at > PAUSE_MAX_SEC:
                        logger.info("Live [%s] paused for more than %.0fs: ended", self.slug, PAUSE_MAX_SEC)
                        await self.finish("idle")
                        return
                    continue
                if now - (self.last_fetch or self.created) > IDLE_SEC:
                    logger.info("Live [%s] no player fetch for %.0fs: ended", self.slug, IDLE_SEC)
                    await self.finish("idle")
                    return
                async with self.io:
                    if self.state == "ended":
                        return
                    await self._tick(dt)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.exception("Live [%s] stream failed", self.slug)
            self.errors.append({"item_id": None, "error": f"stream failed: {e}",
                                "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            await self.finish("error")

    def _keep_tail(self) -> bool:
        """Give the producer a poll to supply the next item without starving
        playback. At startup a tiny first track may not fill even one chunk,
        so bound its wait by wall time, independent of fetches."""
        if self.pending or self.end_requested or self.pieces or self.cur is None or self.pos < self.limit:
            return False
        if not 0 < len(self.cur.audio) - self.pos <= CHUNK_SEC * SR:
            return False
        if self.fetched_end > 0:
            return self.produced / SR - self.clock >= PLAN_LEAD_SEC
        now = time.monotonic()
        if self.startup_wait is None:
            self.startup_wait = now
        return now - self.startup_wait < PLAN_LEAD_SEC

    async def _tick(self, dt: float) -> None:
        if self.proc is not None:
            self.scan()
        if self.fetched_end > 0:
            self.clock = min(self.clock + dt, self.fetched_end)
        self._advance()
        need = int((self.clock + LEAD_SEC) * SR) - self.produced
        while need > 0 and not self._keep_tail():
            taken = self._take(min(need, WRITE_BLOCK))
            if taken is None:
                break
            await self._write(*taken)
            need -= len(taken[0])
            self._advance()
        if self._dry():
            if self.proc is not None:
                await self._close_encoder()
            if self.end_requested:
                await self.finish("end", locked=True)
                return
        self.state = "waiting" if self._dry() else "running"

    async def interrupt(self) -> int:
        """Drop all that is not yet written; returns how many items were dropped."""
        self.generation += 1
        fade = int(FADE_OUT_SEC * SR)
        blocks = []
        while fade > 0:
            taken = self._take(fade)
            if taken is None:
                break
            blocks.append(taken)
            fade -= len(taken[0])
        dropped = 0
        for item in self.pending:
            item.state = "dropped"
            item.release()
            dropped += 1
        self.pending.clear()
        self.pieces.clear()
        self._finish_current()
        if blocks:
            total = sum(len(b) for b, _ in blocks)
            gain = np.cos(np.linspace(0, np.pi / 2, total))
            at = 0
            for block, item_id in blocks:
                faded = _int16(block.astype(np.float64) / 32767.0 * gain[at:at + len(block), None])
                await self._write(faded, item_id)
                at += len(block)
        await self._close_encoder()
        self.state = "waiting"
        return dropped

    async def finish(self, reason: str, locked: bool = False) -> None:
        if not locked:
            async with self.io:
                await self.finish(reason, locked=True)
            return
        if self.state == "ended":
            return
        await self._close_encoder()
        if os.path.exists(self._playlist()):
            with open(self._playlist(), "a") as f:
                f.write("#EXT-X-ENDLIST\n")
        for item in self.pending:
            item.state = "dropped"
            item.release()
        self.pending.clear()
        self.pieces.clear()
        self._finish_current()
        self.state, self.ended_reason, self.ended_at = "ended", reason, time.monotonic()
        self.unheard_sec = max(0.0, self.produced / SR - self.clock) if self.fetched_end > 0 else 0.0
        logger.info("Live [%s] ended (%s) at %.1fs of the stream", self.slug, reason, self.produced / SR)

    async def destroy(self) -> None:
        if self.task:
            self.task.cancel()
        for task in list(self.renders):
            task.cancel()
        if self.proc is not None:
            self.proc.kill()
            await self.proc.wait()
            self.proc_log.close()
            self.proc = None
        for item in self.items:
            item.release()
        shutil.rmtree(self.dir, ignore_errors=True)

    def status(self) -> dict:
        played = self.clock
        current = None
        if self.fetched_end > 0:
            for sec, item_id in self.marks:
                if sec <= played + 1e-6:
                    current = item_id
        queued = [it.item_id for it in self.items
                  if it.state not in ("failed", "dropped", "done") and it.item_id != current
                  and (it.start_sec is None or it.start_sec > played)]
        ahead = max(0.0, self.produced / SR - self.fetched_end) + self._ready_sec()
        return {"state": self.state, "current_item_id": current, "played_sec": round(played, 1),
                "ahead_sec": round(ahead, 1), "queued_item_ids": queued, "last_fetch_at": self.last_fetch_at,
                "next_item_due_sec": None if (due := self._due_sec()) is None else round(due, 1),
                "ended_reason": self.ended_reason, "chunk_sec": CHUNK_SEC, "paused": self.paused_at is not None,
                "errors": self.errors}


_sessions: dict[str, Session] = {}
_reaper: asyncio.Task | None = None


async def _reap() -> None:
    while True:
        await asyncio.sleep(REAP_INTERVAL_SEC)
        cutoff = time.monotonic() - ENDED_TTL_SEC
        for slug, s in list(_sessions.items()):
            if s.state == "ended" and s.ended_at and s.ended_at < cutoff:
                logger.info("Live [%s] removed %.0fs after it ended", slug, ENDED_TTL_SEC)
                _sessions.pop(slug, None)
                await s.destroy()


def start() -> None:
    global _reaper
    os.makedirs(LIVE_DIR, exist_ok=True)
    _reaper = asyncio.create_task(_reap())


async def stop() -> None:
    if _reaper:
        _reaper.cancel()
    for slug in list(_sessions):
        await _sessions.pop(slug).destroy()


# --- HTTP ----------------------------------------------------------------


def _quoted(value: str) -> str:
    """A value for a quoted HLS attribute, which may not hold a double quote or a line break."""
    return value.replace('"', "'").replace("\r", " ").replace("\n", " ")


class SessionRequest(BaseModel):
    scene_mixes: dict[str, list[str]] = {}


class ItemRequest(BaseModel):
    item_id: str
    fragment_id: str | None = None
    tts_path: str | None = None
    voice_mode: str | None = None
    strategies: bool = False
    title: str | None = None
    artist: str | None = None
    slug_name: str | None = None
    remaining_sec: int | None = None
    scene_id: str | None = None


def _slug(slug: str) -> str:
    if not SLUG_RE.fullmatch(slug):
        raise HTTPException(status_code=400, detail="slug must be 8-128 of A-Z a-z 0-9 _ -")
    return slug


def _session(slug: str) -> Session:
    s = _sessions.get(_slug(slug))
    if s is None:
        raise HTTPException(status_code=404, detail=f"no live session {slug}")
    return s


def _ref(value: str | None) -> str:
    return value if value and re.fullmatch(r"[\w-]{1,64}", value, re.ASCII) else "-"


@router.post("/live/{slug}", status_code=201)
async def create_session(slug: str, request: SessionRequest | None = None,
                         x_request_id: str | None = Header(None)) -> dict:
    """Create the session of one player show. 409 if it exists. scene_mixes
    (scene id -> mixer.MIX_TYPES names) limits the transitions into the items of
    those scenes; a scene not in it, or with an empty list, allows all."""
    _slug(slug)
    try:
        lists = {}
        for scene, names in (request.scene_mixes if request else {}).items():
            try:
                lists[scene] = mix_list(names)
            except ValueError as e:
                raise ValueError(f"scene {_ref(scene)}: {e}") from e
    except ValueError as e:
        logger.warning("Live [%s] create refused [%s]: %s", slug, _ref(x_request_id), e)
        raise HTTPException(status_code=400, detail=str(e)) from e
    if slug in _sessions:
        logger.warning("Live [%s] create refused [%s]: exists", slug, _ref(x_request_id))
        raise HTTPException(status_code=409, detail=f"live session {slug} exists")
    path = os.path.join(LIVE_DIR, slug)
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path)
    s = Session(slug=slug, dir=path, scene_mixes={scene: allowed for scene, allowed in lists.items() if allowed})
    _sessions[slug] = s
    s.task = asyncio.create_task(s.run())
    logger.info("Live [%s] created [%s], allowed mixes by scene: %s", slug, _ref(x_request_id),
                "; ".join(f"{_ref(scene)}: {', '.join(sorted(a))}" for scene, a in s.scene_mixes.items()) or "all")
    return {"slug": slug, "playlist": f"/live/{slug}/{PLAYLIST}", "chunk_sec": CHUNK_SEC}


@router.post("/live/{slug}/items", status_code=202)
async def append_item(slug: str, request: ItemRequest, x_request_id: str | None = Header(None)) -> dict:
    """Append the next item: its song (fragment_id), and optionally the DJ's
    speech (tts_path, an absolute path under SPECTRA_TTS_ROOTS) over the
    transition into it ("over") or between the songs ("between"). It is mixed
    from the previous item when it arrives and played after the queued ones.
    Without fragment_id the item is the speech alone (tts_path, no voice_mode):
    the song before it plays to its end, then the speech, at that song's loudness."""
    s = _session(slug)
    ref = _ref(x_request_id)
    logger.info("Live [%s] item [%s]: %s SF=%s voice %s %s strategies=%s", slug, ref, request.item_id,
                request.fragment_id, request.voice_mode or "none", request.tts_path or "", request.strategies)
    try:
        if s.state == "ended" or s.end_requested:
            raise HTTPException(status_code=409, detail=f"live session {slug} has ended or is ending")
        if not request.item_id:
            raise HTTPException(status_code=400, detail="item_id is required")
        if not request.fragment_id and not request.tts_path:
            raise HTTPException(status_code=400, detail="fragment_id or tts_path is required")
        if not request.fragment_id and request.voice_mode:
            raise HTTPException(status_code=400, detail="voice_mode is given without fragment_id")
        if any(it.item_id == request.item_id for it in s.items):
            raise HTTPException(status_code=409, detail=f"item {request.item_id} was already appended")
        if request.fragment_id and request.tts_path and request.voice_mode not in VOICE_MODES:
            raise HTTPException(status_code=400,
                                detail=f"voice_mode must be one of {', '.join(VOICE_MODES)} with tts_path")
        if request.voice_mode and not request.tts_path:
            raise HTTPException(status_code=400, detail="voice_mode is given without tts_path")
        try:
            tts = security.tts_file(request.tts_path) if request.tts_path else None
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        if request.fragment_id and not await run_in_threadpool(_hooks.fragment_exists, request.fragment_id):
            raise HTTPException(status_code=400, detail=f"no original file for sound fragment {request.fragment_id}")
    except HTTPException as e:
        logger.warning("Live [%s] item [%s] %s refused: %s %s", slug, ref, request.item_id, e.status_code, e.detail)
        raise
    try:
        tags = await run_in_threadpool(_hooks.song_tags, request.fragment_id) if request.fragment_id else {}
    except Exception as e:
        # The playlist then lists the song without them, as aivox does.
        logger.warning("Live [%s] item [%s] %s: no genres or labels: %s", slug, ref, request.item_id, e)
        tags = {}
    item = Item(item_id=request.item_id, fragment_id=request.fragment_id, tts_path=tts,
                voice_mode=request.voice_mode, strategies=request.strategies, generation=s.generation,
                allowed=s.scene_mixes.get(request.scene_id),
                title=request.title, artist=request.artist, slug_name=request.slug_name,
                tags=tags, remaining_sec=request.remaining_sec)
    s.items.append(item)
    s.pending.append(item)
    return {"item_id": item.item_id, "queued_item_ids": s.status()["queued_item_ids"]}


@router.post("/live/{slug}/interrupt")
async def interrupt_session(slug: str, x_request_id: str | None = Header(None)) -> dict:
    """Drop everything not yet fetched by the player; items appended after
    this play next, after an #EXT-X-DISCONTINUITY."""
    s = _session(slug)
    async with s.io:
        if s.state == "ended":
            raise HTTPException(status_code=409, detail=f"live session {slug} has ended")
        dropped = await s.interrupt()
    logger.info("Live [%s] interrupted [%s]: %d queued items dropped, cut at %.1fs of the stream", slug,
                _ref(x_request_id), dropped, s.produced / SR)
    return s.status()


@router.post("/live/{slug}/pause")
async def pause_session(slug: str, x_request_id: str | None = Header(None)) -> dict:
    """Stop the show where it is: nothing more is written and the clock stands, so the player can stop
    fetching for up to PAUSE_MAX_SEC. Items already appended stay queued."""
    s = _session(slug)
    if s.state == "ended":
        raise HTTPException(status_code=409, detail=f"live session {slug} has ended")
    if s.paused_at is None:
        s.paused_at = time.monotonic()
    logger.info("Live [%s] paused [%s]", slug, _ref(x_request_id))
    return s.status()


@router.post("/live/{slug}/resume")
async def resume_session(slug: str, x_request_id: str | None = Header(None)) -> dict:
    """Go on after a pause. The player is to load the playlist again: it then starts at the live edge, where
    the show stopped."""
    s = _session(slug)
    if s.state == "ended":
        raise HTTPException(status_code=409, detail=f"live session {slug} has ended")
    if s.paused_at is not None:
        s.paused_at = None
        s.last_fetch = time.monotonic()  # the player's idle time starts again from now
    logger.info("Live [%s] resumed [%s]", slug, _ref(x_request_id))
    return s.status()


@router.post("/live/{slug}/end")
async def end_session(slug: str, x_request_id: str | None = Header(None)) -> dict:
    """Finish after the queued items with #EXT-X-ENDLIST."""
    s = _session(slug)
    s.end_requested = True
    logger.info("Live [%s] end requested [%s]", slug, _ref(x_request_id))
    return s.status()


@router.delete("/live/{slug}", status_code=204)
async def delete_session(slug: str, x_request_id: str | None = Header(None)) -> None:
    """Stop now and delete the session's files."""
    s = _session(slug)
    _sessions.pop(slug, None)
    await s.destroy()
    logger.info("Live [%s] deleted [%s]", slug, _ref(x_request_id))


@router.get("/live/{slug}/status")
async def session_status(slug: str, x_request_id: str | None = Header(None)) -> dict:
    s = _session(slug)
    status = s.status()
    logger.info("Live [%s] status [%s]: %s, current %s, played %.1fs, ahead %.1fs", slug, _ref(x_request_id),
                status["state"], status["current_item_id"], status["played_sec"], status["ahead_sec"])
    return status


@router.get("/live/{slug}/{name}")
async def player_file(slug: str, name: str) -> Response:
    """The playlist or one of its chunks, for the player."""
    s = _session(slug)
    if name == PLAYLIST:
        s.fetched(None)
        s.scan()
        return Response(s.tagged_playlist(), media_type=PLAYLIST_TYPE, headers={"Cache-Control": "no-cache"})
    if not CHUNK_RE.fullmatch(name):
        raise HTTPException(status_code=404, detail="not found")
    path = os.path.join(s.dir, name)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="chunk no longer in the stream")
    s.fetched(name)
    return FileResponse(path, media_type=CHUNK_TYPE)
