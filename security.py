import os

from fastapi import HTTPException

# Spectra runs inside the internal network and is called only by datanest, which
# authenticates the end user. There is no authentication or per-client rate limit
# here; the only guard is a cap on concurrent mixes to protect CPU/memory.

MAX_CONCURRENT_MIXES = int(os.environ.get("SPECTRA_MAX_CONCURRENT_MIXES", "2"))
ANALYZE_ROOTS = [os.path.realpath(p) for p in os.environ.get("SPECTRA_ANALYZE_ROOTS", "").split(os.pathsep) if p]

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


def allowed_analyze_path(path: str | None) -> str | None:
    if not path or not ANALYZE_ROOTS:
        return None
    real = os.path.realpath(path)
    if any(real == root or real.startswith(root + os.sep) for root in ANALYZE_ROOTS):
        return real
    return None
