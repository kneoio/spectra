"""One row per mix made, to learn from later which mixes the songs get and what
keeps the preferred ones out (Scripts/add_mix_log.sql in mxpldb). Made, not heard. Written
in the background; a failure never touches the mix."""
import logging
import threading

import db

logger = logging.getLogger("spectra.mixlog")

# Set by the running service only: mixes made by tests or by hand are not counted.
enabled = False


def row(plan: dict, source: str, song_a: str | None, song_c: str | None, blocked: list[str],
        allowed: bool, file_a: str | None = None, file_c: str | None = None) -> dict:
    name = plan.get("strategy") or "classic"
    decision = plan.get("decision") or {}
    a, c = plan.get("a", {}), plan.get("c", {})
    return {"source": source, "song_a": song_a, "song_c": song_c, "file_a": file_a, "file_c": file_c,
            "strategy": name.removesuffix("_plus"),
            "plus": name.endswith("_plus"), "limited": allowed, "decided_by": decision.get("by"),
            "reasons": decision.get("reasons") or [], "blocked": blocked, "bpm_a": a.get("bpm"), "bpm_c": c.get("bpm"),
            "key_a": " ".join(filter(None, (a.get("key"), a.get("scale")))) or None,
            "key_c": " ".join(filter(None, (c.get("key"), c.get("scale")))) or None}


def record(plan: dict, source: str, song_a: str | None = None, song_c: str | None = None,
           blocked: list[str] | None = None, allowed: bool = False, file_a: str | None = None,
           file_c: str | None = None) -> None:
    """source: radio (a broadcast), radio_live (a live show) or mix (the player, the
    vibe app: they cannot be told apart here). A song is known by its id where the
    caller sends one, else by the name of the file it uploaded."""
    if not enabled:
        return
    values = row(plan, source, song_a, song_c, blocked or [], allowed, file_a, file_c)

    def write() -> None:
        try:
            db.insert_mix_log(values)
        except Exception as e:
            logger.warning("Mix not recorded: %s", e)

    threading.Thread(target=write, daemon=True).start()
