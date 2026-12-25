import json
import os

import psycopg2
from dotenv import load_dotenv

load_dotenv()

# datanest's DB (moon). Spectra UPDATEs the analysis result onto an existing
# SoundFragment row, adds its stems as _files rows and its language label; it never
# deletes.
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


def save_analysis(sound_fragment_id: str, metadata: dict) -> int:
    """Write the analysis result into the SoundFragment's `add_info` jsonb column.
    Returns the number of rows updated (0 if the id doesn't exist)."""
    conn = _connect()
    try:
        with conn, conn.cursor() as cur:
            cur.execute(
                f"UPDATE {SF_TABLE} SET add_info = %s WHERE id = %s",
                (json.dumps(metadata), sound_fragment_id),
            )
            return cur.rowcount
    finally:
        conn.close()


# Genre and label names by id, as aivox's MetadataEnricher keeps them: names
# rarely change, so each is read once per process.
_tag_names: dict[str, dict[str, str]] = {"__genres": {}, "__labels": {}}


# Whisper's language code -> identifier of its sound_fragment label in __labels.
LANGUAGE_LABELS = {
    "af": "afrikaans", "ar": "arabic", "de": "german", "el": "greek", "en": "english", "eo": "esperanto",
    "es": "spanish", "fr": "french", "hi": "hindi", "it": "italian", "ja": "japanese", "ka": "georgian",
    "kk": "kazakh", "ko": "korean", "lv": "latvian", "pl": "polish", "pt": "portuguese", "ro": "romanian",
    "ru": "russian", "tr": "turkish", "uk": "ukrainian", "zh": "chinese", "da": "danish", "no": "norwegian",
    "sv": "swedish", "fi": "finnish", "et": "estonian", "lt": "lithuanian",
}


def add_language_label(sound_fragment_id: str, code: str) -> str | None:
    """Put the language's label on the SoundFragment, keeping its other labels.
    Returns the label's identifier; None if the language has none in __labels
    (labels are not made here)."""
    identifier = LANGUAGE_LABELS.get(code)
    if identifier is None:
        return None
    conn = _connect()
    try:
        with conn, conn.cursor() as cur:
            cur.execute("SELECT id FROM __labels WHERE identifier = %s AND category = 'sound_fragment'",
                        (identifier,))
            row = cur.fetchone()
            if row is None:
                return None
            cur.execute("INSERT INTO mixpla__sound_fragment_labels (id, label_id) VALUES (%s, %s) "
                        "ON CONFLICT DO NOTHING", (sound_fragment_id, row[0]))
            return identifier
    finally:
        conn.close()


def get_song_tags(sound_fragment_id: str) -> tuple[list[str], list[str]]:
    """(genres, labels) of a SoundFragment by name, as aivox lists them in its
    playlist: genre ids from mixpla__sound_fragment_genres ordered by genre
    identifier, label ids from mixpla__sound_fragment_labels, each named by
    the identifier in __genres / __labels; ids without a name are left out."""
    conn = _connect()
    try:
        with conn, conn.cursor() as cur:
            cur.execute(
                "SELECT g.id FROM __genres g JOIN mixpla__sound_fragment_genres sfg ON g.id = sfg.genre_id "
                "WHERE sfg.sound_fragment_id = %s ORDER BY g.identifier",
                (sound_fragment_id,),
            )
            genre_ids = [str(r[0]) for r in cur.fetchall()]
            cur.execute("SELECT label_id FROM mixpla__sound_fragment_labels WHERE id = %s", (sound_fragment_id,))
            label_ids = [str(r[0]) for r in cur.fetchall()]
            return _names(cur, "__genres", genre_ids), _names(cur, "__labels", label_ids)
    finally:
        conn.close()


def _names(cur, table: str, ids: list[str]) -> list[str]:
    cache = _tag_names[table]
    for i in ids:
        if i not in cache:
            cur.execute(f"SELECT identifier FROM {table} WHERE id = %s", (i,))
            row = cur.fetchone()
            if row and row[0]:
                cache[i] = row[0]
    return [cache[i] for i in ids if i in cache]
