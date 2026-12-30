"""Kick and bass swap: the glide, when the mix is chosen, and that the rendered
kicks of the two songs stay on one beat."""

import os
import tempfile
import unittest

import numpy as np
import soundfile as sf

import render
import stems as stem_store
import swap
from mixer import Strategy, Track

SR = swap.SR
SECONDS = 90


def kicks(bpm: float, seconds: float = SECONDS, first: float = 0.0) -> np.ndarray:
    n = int(0.25 * SR)
    t = np.arange(n) / SR
    hit = 0.6 * np.sin(2 * np.pi * 55 * t) * np.exp(-t * 18) * np.minimum(t / 0.002, 1)
    out = np.zeros((int(seconds * SR), 2))
    for at in np.arange(first, seconds - 0.3, 60 / bpm):
        i = int(round(at * SR))
        out[i:i + n] += hit[:, None]
    return out


def tone(freq: float, seconds: float = SECONDS) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return np.repeat((0.1 * np.sin(2 * np.pi * freq * t))[:, None], 2, axis=1)


def stems_of(drums: np.ndarray, bass: np.ndarray | None = None) -> stem_store.EdgeStems:
    none = np.zeros_like(drums)
    return stem_store.EdgeStems(0.0, {"drums": drums, "bass": none if bass is None else bass,
                                      "other": tone(880), "vocals": none})


def track(bpm: float, key: str = "A", scale: str = "minor") -> Track:
    times = np.arange(0, SECONDS, 0.1)
    return Track({"times": times.tolist(), "hop_sec": 0.1, "rms_db": [-12.0] * len(times), "beats": [], "bpm": bpm, "key": key,
                  "scale": scale, "bands": [{"name": name} for name in ("low", "mid", "high")],
                  "levels_db": {name: [-20.0] * len(times) for name in ("low", "mid", "high")}})


def plan(bpm_a: float, bpm_c: float, allowed=None, stems_a=None, stems_c=None, **tracks):
    return swap.plan(track(bpm_a), tracks.get("c", track(bpm_c)), stems_a or stems_of(kicks(bpm_a)),
                     stems_c or stems_of(kicks(bpm_c)), 0.0, allowed, lambda text: None, 0.9)


class GlideTest(unittest.TestCase):
    def test_a_bigger_difference_takes_longer_and_too_big_a_one_is_refused(self):
        beats = [swap.glide_beats(to) for to in (1.0, 1.03, 1.08, 1.2)]
        self.assertEqual(beats[0], 0)
        self.assertTrue(0 < beats[1] < beats[2] < beats[3])
        self.assertLessEqual(0.2 / beats[3], swap.GLIDE_PER_BEAT)
        self.assertIsNone(swap.glide_beats(1.4))
        self.assertIsNone(plan(100, 140))

    def test_no_room_for_the_glide(self):
        short = stems_of(kicks(120, 40))
        a = track(120)
        self.assertIsNone(swap.plan(a, track(140), short, stems_of(kicks(140)), 0.0, None, lambda text: None))

    def test_only_when_listed_and_only_where_a_kick_meets_a_kick(self):
        self.assertIsNone(plan(120, 124, allowed=frozenset(["crossfade", "stem_blend"])))
        self.assertEqual(plan(120, 124, allowed=frozenset(["kick_swap"]))["strategy"], Strategy.KICK_SWAP.value)
        quiet = stems_of(np.zeros((SECONDS * SR, 2)))
        self.assertIsNone(plan(120, 124, stems_c=quiet))

    def test_a_simple_bassline_in_a_fitting_key_is_carried(self):
        bass = tone(55)  # one held A
        a_stems = stems_of(kicks(120), bass)
        only = frozenset(["bass_swap"])
        c_stems = stems_of(kicks(120), bass)
        self.assertEqual(plan(120, 120, only, a_stems, c_stems)["strategy"], Strategy.BASS_SWAP.value)
        self.assertIsNone(plan(120, 120, only, a_stems, c_stems, c=track(120, "F#", "major")))  # keys clash
        self.assertIsNone(plan(120, 120, only, stems_of(kicks(120), 0.05 * bass), c_stems))  # hardly heard
        self.assertIsNone(plan(120, 120, only, a_stems, stems_of(kicks(120))))  # no bass to take over
        walking = np.concatenate([tone(f, 0.5) for f in (55, 65.4, 73.4, 82.4, 98, 61.7)] * 30)[:SECONDS * SR]
        self.assertIsNone(plan(120, 120, only, stems_of(kicks(120), walking), c_stems))
        unsure = swap.plan(track(120), track(120), a_stems, c_stems, 0.0, only, lambda text: None, 0.2)
        self.assertIsNone(unsure)


class RenderTest(unittest.TestCase):
    def test_a_held_bassline_keeps_its_speed_and_its_beat(self):
        notes = kicks(120, first=0.0)  # a bass hit on every beat, so its timing can be read
        a_stems, c_stems = stems_of(kicks(120), notes), stems_of(kicks(123), kicks(123))
        made = plan(120, 123, frozenset(["bass_swap"]), a_stems, c_stems)
        self.assertEqual(made["strategy"], Strategy.BASS_SWAP.value)
        found = swap.hits(swap._low(swap.held(made, a_stems)))
        beats = found / made["swap"]["beat_sec"]
        self.assertGreaterEqual(len(beats), made["swap"]["beats"] - 1)
        off = (beats - np.round(beats))[1:]  # the first is cut at the very start of the held part
        np.testing.assert_allclose(off, off[0], atol=0.02)

    def test_the_kicks_stay_on_one_beat_up_and_down(self):
        for bpm_a, bpm_c in ((120, 134), (130, 114), (124, 124)):
            a_stems, c_stems = stems_of(kicks(bpm_a, first=0.13)), stems_of(kicks(bpm_c, first=0.31))
            made = plan(bpm_a, bpm_c, frozenset(["kick_swap"]), a_stems, c_stems)
            with tempfile.TemporaryDirectory() as tmp:
                paths = []
                for name, s in (("a", a_stems), ("c", c_stems)):
                    paths.append(os.path.join(tmp, f"{name}.wav"))
                    sf.write(paths[-1], sum(s.parts.values()), SR, subtype="FLOAT")
                clip = render.transition_clip(made, *paths, stems={"a": a_stems, "c": c_stems})
            found = swap.hits(swap._low(clip))
            over = made["swap"]["beats"] * made["swap"]["beat_sec"]
            arrive = made["c"]["delay_sec"]
            # Through the glide's last beats, the landing, the swap and after it: A's song ends during
            # the overlap here, which must not move anything that came before.
            inside = found[(found > arrive - 8 * 60 / bpm_c) & (found < arrive + over + 1.0)]
            glide = found[(found > arrive - 8 * 60 / bpm_c) & (found < arrive - 0.02)]
            self.assertGreaterEqual(len(glide), 3)
            gaps = np.diff(inside)
            # A is still gliding in the last beats, by a quarter percent a beat.
            np.testing.assert_allclose(gaps, 60 / bpm_c, atol=0.025, err_msg=f"{bpm_a} to {bpm_c}")
            # One kick on each beat, through the swap.
            self.assertGreaterEqual(len(inside), made["swap"]["beats"])


if __name__ == "__main__":
    unittest.main()
