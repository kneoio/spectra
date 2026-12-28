import json
import os
import uuid

import psycopg2
from dotenv import load_dotenv

load_dotenv()

# datanest's DB (moon). Spectra UPDATEs the analysis result onto an existing
# SoundFragment row, adds its stems as _files rows and its language label. The only
# rows it deletes are language labels it added itself.
DB_HOST = os.environ.get("SPECTRA_DB_HOST", "127.0.0.1")
DB_PORT = int(os.environ.get("SPECTRA_DB_PORT", "8572"))
DB_NAME = os.environ.get("SPECTRA_DB_NAME", "moon")
DB_USER = os.environ.get("SPECTRA_DB_USER", "regolith")
DB_PASSWORD = os.environ.get("SPECTRA_DB_PASSWORD")

SF_TABLE = "mixpla__sound_fragments"

# _files.file_type: 101 = original SOUND_FRAGMENT, 102 = OPUS_ENCODED, 0 = legacy
# original (pre-typing). We must analyze the ORIGINAL, never the opus encode or a stem.
ORIGINAL_FILE_TYPES = (101, 0)
# Stems (see stems.py). Not in com.semantyca.core FileType yet: these codes are
# reserved for STEM_VOCALS, STEM_DRUMS, STEM_BASS and STEM_OTHER there.
STEM_FILE_TYPES = {"vocals": 103, "drums": 104, "bass": 105, "other": 106}


def _connect():
    return psycopg2.connect(
        host=DB_HOST, port=DB_PORT, dbname=DB_NAME, user=DB_USER, password=DB_PASSWORD
    )


def get_original_file(sound_fragment_id: str) -> tuple[str, str] | None:
    """(file_key, slug_name) of the original file of a SoundFragment in _files:
    never the opus encode or a stem; file_type 101 before legacy 0."""
    conn = _connect()
    try:
        with conn, conn.cursor() as cur:
            cur.execute(
                "SELECT file_key, slug_name FROM _files "
                "WHERE parent_id = %s AND archived = 0 AND file_type IN %s "
                "ORDER BY file_type DESC LIMIT 1",
                (sound_fragment_id, ORIGINAL_FILE_TYPES),
            )
            row = cur.fetchone()
            return (row[0], row[1]) if row else None
    finally:
        conn.close()


def get_original_file_key(sound_fragment_id: str) -> str | None:
    original = get_original_file(sound_fragment_id)
    return original[0] if original else None


def get_stem_files(sound_fragment_id: str) -> list[dict]:
    """The SoundFragment's stems in _files: {"stem", "file_key", "name"} each."""
    by_type = {code: name for name, code in STEM_FILE_TYPES.items()}
    conn = _connect()
    try:
        with conn, conn.cursor() as cur:
            cur.execute(
                "SELECT file_type, file_key, file_original_name FROM _files "
                "WHERE parent_table = %s AND parent_id = %s AND archived = 0 AND file_type IN %s",
                (SF_TABLE, sound_fragment_id, tuple(by_type)),
            )
            return [{"stem": by_type[t], "file_key": k, "name": n} for t, k, n in cur.fetchall()]
    finally:
        conn.close()


def insert_stem_files(sound_fragment_id: str, files: list[dict]) -> None:
    """Add stems to the SoundFragment, as datanest adds its opus encode: one
    _files row each, {"stem", "file_key", "name", "slug", "sha256"}; stems of
    the same name made before are archived."""
    conn = _connect()
    try:
        with conn, conn.cursor() as cur:
            for f in files:
                cur.execute(
                    "UPDATE _files SET archived = 1 WHERE parent_table = %s AND parent_id = %s AND slug_name = %s",
                    (SF_TABLE, sound_fragment_id, f["slug"]),
                )
                cur.execute(
                    "INSERT INTO _files (parent_table, parent_id, storage_type, mime_type, file_type, "
                    "file_original_name, file_key, slug_name, reg_date, last_mod_date, sha256) "
                    "VALUES (%s, %s, 'HETZNER', 'audio/ogg', %s, %s, %s, %s, now(), now(), %s)",
                    (SF_TABLE, sound_fragment_id, STEM_FILE_TYPES[f["stem"]], f["name"], f["file_key"],
                     f["slug"], f["sha256"]),
                )
    finally:
        conn.close()


# add_info as an object, whatever is stored there.
_ADD_INFO = "(CASE WHEN jsonb_typeof(add_info) = 'object' THEN add_info ELSE '{}'::jsonb END)"
# The song's pending analysis: {"token", "attempts"}, see mark_pending.
_PENDING_TOKEN = "add_info->'analysis_pending'->>'token'"


def _execute(sql: str, args: tuple) -> int:
    conn = _connect()
    try:
        with conn, conn.cursor() as cur:
            cur.execute(sql, args)
            return cur.rowcount
    finally:
        conn.close()


def save_analysis(sound_fragment_id: str, metadata: dict) -> int:
    """Merge the analysis result into the SoundFragment's `add_info` jsonb column;
    keys it doesn't carry (an earlier language, the pending mark) stay.
    Returns the number of rows updated (0 if the id doesn't exist)."""
    return _execute(
        f"UPDATE {SF_TABLE} SET add_info = {_ADD_INFO} || %s::jsonb WHERE id = %s",
        (json.dumps(metadata), sound_fragment_id),
    )


def mark_pending(sound_fragment_id: str) -> str | None:
    """Record that the song's analysis is due, so a restart doesn't lose it.
    Returns the mark's token; None if there is no such song. A newer mark
    replaces an older one."""
    token = uuid.uuid4().hex
    updated = _execute(
        f"UPDATE {SF_TABLE} SET add_info = {_ADD_INFO} || "
        "jsonb_build_object('analysis_pending', jsonb_build_object('token', %s::text, 'attempts', 0)) "
        "WHERE id = %s",
        (token, sound_fragment_id),
    )
    return token if updated else None


def pending_analyses() -> list[tuple[str, str]]:
    """(SoundFragment id, token) of every analysis still due."""
    conn = _connect()
    try:
        with conn, conn.cursor() as cur:
            cur.execute(f"SELECT id::text, {_PENDING_TOKEN} FROM {SF_TABLE} "
                        f"WHERE {_PENDING_TOKEN} IS NOT NULL")
            return cur.fetchall()
    finally:
        conn.close()


def claim_pending(sound_fragment_id: str, token: str, limit: int) -> bool:
    """Count one more try at a due analysis; False if it has had `limit` tries
    or the mark is no longer this one."""
    return _execute(
        f"UPDATE {SF_TABLE} SET add_info = jsonb_set(add_info, '{{analysis_pending,attempts}}', "
        "to_jsonb((add_info->'analysis_pending'->>'attempts')::int + 1)) "
        f"WHERE id = %s AND {_PENDING_TOKEN} = %s "
        "AND (add_info->'analysis_pending'->>'attempts')::int < %s",
        (sound_fragment_id, token, limit),
    ) == 1


def clear_pending(sound_fragment_id: str, token: str) -> None:
    _execute(f"UPDATE {SF_TABLE} SET add_info = add_info - 'analysis_pending' "
             f"WHERE id = %s AND {_PENDING_TOKEN} = %s", (sound_fragment_id, token))


# Whisper's language code -> identifier of its sound_fragment label in __labels.
LANGUAGE_LABELS = {
    "af": "afrikaans", "ar": "arabic", "de": "german", "el": "greek", "en": "english", "eo": "esperanto",
    "es": "spanish", "fr": "french", "hi": "hindi", "it": "italian", "ja": "japanese", "ka": "georgian",
    "kk": "kazakh", "ko": "korean", "lv": "latvian", "pl": "polish", "pt": "portuguese", "ro": "romanian",
    "ru": "russian", "tr": "turkish", "uk": "ukrainian", "zh": "chinese", "da": "danish", "no": "norwegian",
    "sv": "swedish", "fi": "finnish", "et": "estonian", "lt": "lithuanian", "nl": "dutch", "tl": "tagalog",
}


def add_language_label(sound_fragment_id: str, code: str) -> str | None:
    """Put the language's label on the SoundFragment, keeping its other labels.
    add_info.language_label remembers a label added here, so that one, and never
    a label someone else set, is removed when the language changes.
    Returns the label's identifier; None if the language has none in __labels
    (labels are not made here)."""
    identifier = LANGUAGE_LABELS.get(code)
    label_id = "SELECT id FROM __labels WHERE identifier = %s AND category = 'sound_fragment'"
    conn = _connect()
    try:
        with conn, conn.cursor() as cur:
            cur.execute(f"SELECT add_info->>'language_label' FROM {SF_TABLE} WHERE id = %s FOR UPDATE",
                        (sound_fragment_id,))
            row = cur.fetchone()
            if row is None:
                return None
            previous = row[0]
            if previous and previous != identifier:
                cur.execute("DELETE FROM mixpla__sound_fragment_labels WHERE id = %s "
                            f"AND label_id IN ({label_id})", (sound_fragment_id, previous))
                cur.execute(f"UPDATE {SF_TABLE} SET add_info = add_info - 'language_label' WHERE id = %s",
                            (sound_fragment_id,))
            if identifier is None:
                return None
            cur.execute(label_id, (identifier,))
            label = cur.fetchone()
            if label is None:
                return None
            cur.execute("INSERT INTO mixpla__sound_fragment_labels (id, label_id) VALUES (%s, %s) "
                        "ON CONFLICT DO NOTHING", (sound_fragment_id, label[0]))
            if cur.rowcount:
                cur.execute(f"UPDATE {SF_TABLE} SET add_info = {_ADD_INFO} || "
                            "jsonb_build_object('language_label', %s::text) WHERE id = %s",
                            (identifier, sound_fragment_id))
            return identifier
    finally:
        conn.close()


def get_song_tags(sound_fragment_id: str) -> dict:
    """What the playlist says about a SoundFragment for the player's pills, as
    aivox lists it: the genres and labels people gave it, by name (`genres`,
    `labels`) and with their colors (`genreTags`, `labelTags`), and what the
    analysis measured (`analysis`). Empty parts are left out."""
    conn = _connect()
    try:
        with conn, conn.cursor() as cur:
            cur.execute(
                "SELECT g.identifier, g.color, g.font_color FROM __genres g "
                "JOIN mixpla__sound_fragment_genres sfg ON g.id = sfg.genre_id "
                "WHERE sfg.sound_fragment_id = %s ORDER BY g.identifier",
                (sound_fragment_id,),
            )
            genres = _tags(cur.fetchall())
            cur.execute(
                "SELECT l.identifier, l.color, l.font_color FROM mixpla__sound_fragment_labels sfl "
                "JOIN __labels l ON l.id = sfl.label_id WHERE sfl.id = %s",
                (sound_fragment_id,),
            )
            labels = _tags(cur.fetchall())
            cur.execute(f"SELECT add_info FROM {SF_TABLE} WHERE id = %s", (sound_fragment_id,))
            row = cur.fetchone()
    finally:
        conn.close()
    found = {
        "genres": [t["identifier"] for t in genres],
        "labels": [t["identifier"] for t in labels],
        "genreTags": genres,
        "labelTags": labels,
        "analysis": _analysis_summary(row[0] if row else None),
    }
    return {key: value for key, value in found.items() if value}


def _tags(rows) -> list[dict]:
    return [
        {key: value for key, value in (("identifier", name), ("color", color), ("fontColor", font)) if value}
        for name, color, font in rows if name
    ]


def _analysis_summary(add_info) -> dict | None:
    """The part of the stored analysis the player draws as pills: tempo, key,
    the first guessed genre and the moods."""
    if not isinstance(add_info, dict):
        return None
    if not all(add_info.get(key) for key in ("bpm", "key", "scale", "top_genres", "moods")):
        return None
    return {
        "bpm": add_info["bpm"],
        "key": add_info["key"],
        "scale": add_info["scale"],
        "top_genres": [{"genre": add_info["top_genres"][0]["genre"]}],
        "moods": add_info["moods"],
    }
