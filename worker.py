"""Work in a thread that does not keep a failed job's songs in memory.

An exception holds the frames it came through, and those hold the songs and stems of
the job (0.4 GB and more). The exception and the thread pool's future hold each other
too, so all of it stayed until Python's collector came by, and with several failed
mixes in between the server ran out of memory."""

import traceback

from starlette.concurrency import run_in_threadpool as _run


def forget(error: BaseException | None) -> None:
    """Drop the local variables of the frames `error` (and what it came from) went
    through. Its message and the lines of its traceback stay."""
    seen = set()
    todo = [error]
    while todo:
        e = todo.pop()
        if e is None or id(e) in seen:
            continue
        seen.add(id(e))
        traceback.clear_frames(e.__traceback__)
        todo += [e.__cause__, e.__context__]


async def run_in_threadpool(func, *args, **kwargs):
    try:
        return await _run(func, *args, **kwargs)
    except BaseException as e:
        forget(e)
        raise
