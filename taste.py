"""What the AI models say about the two songs (analysis.edge_listen: genres,
moods, danceability and how each edge sounds), for the choice between the
strategies of strategies.py. The rules there decide what the songs allow; this
decides what suits the music among that:

- songs that sound far apart are not beat-matched into each other: one ends in
  an effect, the other starts on its own;
- songs that sound alike may blend even where the blend scores a little worse;
- a tempo ramp needs songs made to dance to (steady machine or club beats);
- each ending is weighted by how well it suits the genres and moods: a tape stop
  or beat roll for hip hop, drum & bass or a party, not for a ballad; a noise
  riser for trance or EDM; an echo for dub, reggae or house; a reverb for
  ambient, classical or a sad song;
- the drastic versions of the effects come more often between songs far apart.

Without the models' view (None) every weight is neutral."""

import numpy as np

# Cosine of the mean Discogs-EffNet embeddings of A's tail and C's head: the two
# edges of one song are about 0.85, house and techno about 0.6, rock and house
# about 0.2.
CLOSE_SIMILARITY = 0.5
FAR_SIMILARITY = 0.25
# A beat-matched blend between songs this alike may score this much worse.
CLOSE_SCORE_BONUS = 0.1
# A tempo ramp needs both songs at least this danceable.
RAMP_MIN_DANCEABILITY = 0.2
# Drastic effects: this much more often between songs far apart, less between alike ones.
FAR_DRASTIC = 2.0
CLOSE_DRASTIC = 0.5

# Per ending, (part of a genre label, weight): a song's score for the matching
# genres times the weight is added to 1; moods likewise.
# The labels are "Family---Style" (see models/genre_discogs400-discogs-effnet-1.json).
GENRE_FIT = {
    "tape_stop": [("Hip Hop---", 3.0), ("Drum n Bass", 3.0), ("Jungle", 3.0), ("Breakbeat", 2.0), ("Breaks", 2.0),
                  ("Dubstep", 2.0), ("Grime", 2.0), ("Electro", 1.5), ("Big Beat", 2.0), ("Funk", 1.5),
                  ("Reggaeton", 1.5), ("Classical---", -3.0), ("Ambient", -3.0), ("Easy Listening", -2.0),
                  ("Folk", -2.0), ("Ballad", -3.0), ("Soundtrack", -2.0),
                  ("Electronic---", 0.5)],
    "cut": [("Hip Hop---", 3.0), ("Electronic---", 1.0), ("Drum n Bass", 2.0), ("Jungle", 2.0), ("Pop---", 1.0),
            ("Classical---", -3.0), ("Ambient", -3.0), ("Ballad", -2.0), ("Soundtrack", -2.0)],
    "backspin": [("Hip Hop---", 3.0), ("Reggae", 2.0), ("Dancehall", 2.0), ("Drum n Bass", 2.0), ("Funk", 1.5),
                 ("Disco", 1.0), ("Electronic---", 0.5), ("Classical---", -3.0), ("Ambient", -3.0), ("Ballad", -3.0),
                 ("Soundtrack", -2.0), ("Folk", -2.0)],
    "echo": [("Dub", 3.0), ("Reggae", 2.0), ("Dancehall", 2.0), ("House", 1.5), ("Techno", 1.5), ("Trance", 1.5),
             ("Minimal", 1.5), ("Downtempo", 1.5), ("Trip Hop", 2.0)],
    "reverb": [("Ambient", 3.0), ("Classical---", 3.0), ("Ballad", 2.0), ("Soundtrack", 2.0), ("Downtempo", 1.5),
               ("Easy Listening", 1.5), ("Folk", 1.5), ("Shoegaze", 2.0), ("Post Rock", 2.0), ("Dream Pop", 2.0)],
    "filter": [("Electronic---", 1.0), ("House", 1.0), ("Techno", 1.0), ("Trance", 1.0), ("Disco", 1.0)],
    "beat_roll": [("Electronic---", 1.5), ("Hip Hop---", 2.0), ("Drum n Bass", 2.0), ("Breaks", 2.0),
                  ("Breakbeat", 2.0), ("Dubstep", 2.0), ("Classical---", -3.0), ("Ambient", -3.0), ("Ballad", -3.0),
                  ("Folk", -2.0), ("Easy Listening", -2.0)],
    "riser": [("Trance", 3.0), ("Progressive House", 2.0), ("Electro", 2.0), ("Hardstyle", 2.0), ("Dubstep", 2.0),
              ("Drum n Bass", 1.5), ("Techno", 1.5), ("Dance-pop", 1.5), ("Euro House", 1.5), ("Rock---", -1.5),
              ("Classical---", -3.0), ("Folk", -2.0), ("Ballad", -3.0), ("Jazz---", -2.0)],
}
MOOD_FIT = {
    "tape_stop": {"party": 1.0, "aggressive": 1.0, "relaxed": -1.0, "sad": -1.0},
    "cut": {"party": 1.0, "aggressive": 0.5, "relaxed": -0.5, "sad": -1.0},
    "backspin": {"party": 1.0, "aggressive": 0.5, "relaxed": -1.0, "sad": -1.0},
    "echo": {"party": 0.5, "relaxed": 0.5},
    "reverb": {"relaxed": 1.0, "sad": 1.0, "party": -0.5, "aggressive": -0.5},
    "filter": {"party": 1.0},
    "beat_roll": {"party": 1.0, "relaxed": -1.0, "sad": -1.0},
    "riser": {"party": 1.0, "aggressive": 0.5, "relaxed": -1.0, "sad": -1.0},
}
# The least weight an ending can get from the music: unlikely, never ruled out.
MIN_FIT = 0.1


class Taste:
    def __init__(self, music_a: dict | None, music_c: dict | None):
        self.a, self.c = music_a, music_c
        self.known = music_a is not None and music_c is not None
        if self.known:
            ea, ec = np.asarray(music_a["embedding"]), np.asarray(music_c["embedding"])
            self.similarity = float(ea @ ec / (np.linalg.norm(ea) * np.linalg.norm(ec) + 1e-12))
        else:
            self.similarity = None

    @property
    def far(self) -> bool:
        return self.known and self.similarity < FAR_SIMILARITY

    @property
    def close(self) -> bool:
        return self.known and self.similarity >= CLOSE_SIMILARITY

    def score_bonus(self) -> float:
        """How much worse a blend may score and still be used."""
        return CLOSE_SCORE_BONUS if self.close else 0.0

    def may_beat_match(self) -> bool:
        return not self.far

    def may_ramp(self) -> bool:
        return not self.far and (not self.known or min(self.a["danceability"], self.c["danceability"])
                                 >= RAMP_MIN_DANCEABILITY)

    def drastic_factor(self) -> float:
        return FAR_DRASTIC if self.far else CLOSE_DRASTIC if self.close else 1.0

    def fit(self, ending: str) -> float:
        """How well an ending suits the two songs: 1 is neutral. A's music counts
        most, it is the one that ends; C's counts half."""
        if not self.known:
            return 1.0
        return max(MIN_FIT, 1.0 + _fit(self.a, ending) + 0.5 * _fit(self.c, ending))

    def heard(self) -> str | None:
        """What the models heard, in words, e.g. "Deep House into Techno: both
        danceable, they sound alike"."""
        if not self.known:
            return None
        dance = [m["danceability"] >= RAMP_MIN_DANCEABILITY for m in (self.a, self.c)]
        moves = "both danceable" if all(dance) else "neither danceable" if not any(dance) else \
            f"only {'the first' if dance[0] else 'the second'} danceable"
        alike = "far apart" if self.far else "alike" if self.close else "somewhat alike"
        return f"{_style(self.a)} into {_style(self.c)}: {moves}, they sound {alike}"

    def summary(self) -> dict | None:
        """For the plan: what the models heard."""
        if not self.known:
            return None
        return {"similarity": round(self.similarity, 3),
                "a": _top_genre(self.a), "c": _top_genre(self.c),
                "danceability": [self.a["danceability"], self.c["danceability"]]}


def _fit(music: dict, ending: str) -> float:
    genres = music["genres"]
    total = sum(weight * sum(score for label, score in genres.items() if part in label)
                for part, weight in GENRE_FIT[ending])
    return total + sum(weight * music["moods"].get(mood, 0.0) for mood, weight in MOOD_FIT[ending].items())


def _top_genre(music: dict) -> str:
    return max(music["genres"], key=music["genres"].get)


def _style(music: dict) -> str:
    return _top_genre(music).split("---")[-1]
