import asyncio
import os
import time
from contextlib import asynccontextmanager

from fastapi import HTTPException

# Spectra runs inside the internal network and is called only by datanest and
# jesoos, which authenticate the end user. There is no authentication or
# per-client rate limit here; the only guard is a cap on concurrent mixes to
# protect CPU/memory.
#
# Interactive mixes (/mix, /mix/jobs, /mix/analyze) may run up to
# MAX_CONCURRENT_MIXES at once and are refused (429) beyond that. DJ clips
# (/mix/dj, jesoos's streams) have DJ_RESERVED_MIXES more slots on top that
# interactive mixes never take, may also take any free interactive slot, and
# wait up to DJ_SLOT_WAIT_SEC for a slot instead of being refused at once.

MAX_CONCURRENT_MIXES = int(os.environ.get("SPECTRA_MAX_CONCURRENT_MIXES", "2"))
DJ_RESERVED_MIXES = int(os.environ.get("SPECTRA_DJ_RESERVED_MIXES", "1"))
DJ_SLOT_WAIT_SEC = float(os.environ.get("SPECTRA_DJ_SLOT_WAIT_SEC", "60"))
DJ_SLOT_POLL_SEC = 0.2
ANALYZE_ROOTS = [os.path.realpath(p) for p in os.environ.get("SPECTRA_ANALYZE_ROOTS", "").split(os.pathsep) if p]
TTS_ROOTS = [os.path.realpath(p) for p in os.environ.get("SPECTRA_TTS_ROOTS", "").split(os.pathsep) if p]

_active_mixes = 0


def acquire_mix_slot() -> None:
    global _active_mixes
    if _active_mixes >= MAX_CONCURRENT_MIXES:
        raise HTTPException(status_code=429, detail="server is busy mixing, retry shortly", headers={"Retry-After": "10"})
    _active_mixes += 1


def release_mix_slot() -> None:
    global _active_mixes
    _active_mixes = max(0, _active_mixes - 1)


async def mix_slot():
    acquire_mix_slot()
    try:
        yield
    finally:
        release_mix_slot()


@asynccontextmanager
async def dj_mix_slot():
    """A slot for a DJ clip: any free one of all MAX_CONCURRENT_MIXES +
    DJ_RESERVED_MIXES, waited for up to DJ_SLOT_WAIT_SEC (then 429)."""
    global _active_mixes
    deadline = time.monotonic() + DJ_SLOT_WAIT_SEC
    while _active_mixes >= MAX_CONCURRENT_MIXES + DJ_RESERVED_MIXES:
        if time.monotonic() >= deadline:
            raise HTTPException(status_code=429, detail="server is busy mixing, retry shortly",
                                headers={"Retry-After": "10"})
        await asyncio.sleep(DJ_SLOT_POLL_SEC)
    _active_mixes += 1
    try:
        yield
    finally:
        release_mix_slot()


def allowed_analyze_path(path: str | None) -> str | None:
    if not path or not ANALYZE_ROOTS:
        return None
    real = os.path.realpath(path)
    if any(real == root or real.startswith(root + os.sep) for root in ANALYZE_ROOTS):
        return real
    return None


def tts_file(path: str) -> str:
    """The DJ speech file at `path`, which must be an existing file under one of
    SPECTRA_TTS_ROOTS; ValueError saying why not otherwise."""
    if not os.path.isabs(path):
        raise ValueError(f"tts_path must be an absolute path: {path!r}")
    if not TTS_ROOTS:
        raise ValueError("tts_path is given but SPECTRA_TTS_ROOTS is not set, so no speech file may be read")
    real = os.path.realpath(path)
    if not any(real.startswith(root + os.sep) for root in TTS_ROOTS):
        raise ValueError(f"tts_path {path!r} is outside SPECTRA_TTS_ROOTS")
    if not os.path.isfile(real):
        raise ValueError(f"tts_path {path!r} does not exist")
    return real
