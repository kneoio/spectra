"""A live show limited to a list of mix types. No network, model downloads or database."""
import asyncio
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from fastapi import HTTPException

import analysis
import dj
import live
import mixer
import strategies
from chain import plan_bridge
from test_dj_blend import SR, edge, probe, rms

LIST = ["crossfade", "pad_hold", "dj_over_music"]


class ListTest(unittest.TestCase):
    def test_empty_list_is_no_list_and_bad_lists_are_errors(self):
        self.assertIsNone(mixer.mix_list(None))
        self.assertIsNone(mixer.mix_list([]))
        self.assertEqual(mixer.mix_list(LIST), frozenset(LIST))
        for names, error in ((LIST + ["scratch"], "unknown mix types: scratch"),
                             (["beat_match", "dj_bridge"], "crossfade"),
                             (["crossfade", "dj_blend"], "dj_over_music or dj_bridge")):
            with self.assertRaisesRegex(ValueError, error):
                mixer.mix_list(names)

    def test_session_refuses_a_bad_list(self):
        with self.assertRaises(HTTPException) as raised:
            asyncio.run(live.create_session("list-tests", live.SessionRequest(scene_mixes={"one": LIST, "two": ["scratch"]}), None))
        self.assertEqual(raised.exception.status_code, 400)

    @patch.object(strategies, "_groove_plan", lambda *_: None)
    @patch.object(strategies, "_snare_plan", lambda *_: None)
    def test_planner_uses_listed_strategies_only(self):
        a, c = mixer.Track(edge()), mixer.Track(edge())
        plan = strategies._transition(a, c, edge(), edge(), {}, {}, "beats", None, None, strategies.Taste(None, None),
                                      lambda _: None, frozenset(["beat_match"]))
        self.assertEqual(plan["strategy"], "beat_match")
        with self.assertRaisesRegex(mixer.NoFit, "no allowed mix"):
            strategies._transition(a, c, edge(), edge(), {}, {}, "beats", None, None, strategies.Taste(None, None),
                                   lambda _: None, frozenset(["tape_stop"]))


class UncertainBeatTest(unittest.TestCase):
    """Songs whose beat grid is not certain are never mixed to the beat."""

    @patch.object(strategies, "_groove_plan", lambda *_: None)
    @patch.object(strategies, "_snare_plan", lambda *_: None)
    def test_only_mixes_without_a_beat_are_planned(self):
        unsure = edge() | {"grid_trusted": False}
        for listed in (None, frozenset(["beat_match", "stem_blend", "tempo_ramp", "kick_hold", "echo_out",
                                        "chop_drop", "beat_roll", "crossfade", "dj_over_music"])):
            for a, c in ((unsure, edge()), (edge(), unsure)):
                plan = strategies.plan_transition(a, c, {}, {}, allowed=listed)
                self.assertIn(plan["strategy"], mixer.OFF_BEAT_TYPES)
                self.assertFalse(plan["tempo_matched"])
                self.assertEqual(plan["c"]["playback_rate"], 1.0)

    @patch.object(strategies, "_groove_plan", lambda *_: None)
    @patch.object(strategies, "_snare_plan", lambda *_: None)
    def test_songs_whose_hits_would_not_land_together_are_not_mixed_to_the_beat(self):
        kick = [1.0 if i < 4 else 0.0 for i in range(96)]
        off = kick[-48:] + kick[:-48]  # half a beat later
        a = edge() | {"beat_profile": kick}
        self.assertEqual(mixer.beat_lag(mixer.Track(a), mixer.Track(a)), 0.0)
        plan = strategies.plan_transition(a, edge() | {"beat_profile": off}, {}, {})
        self.assertIn(plan["strategy"], mixer.OFF_BEAT_TYPES)
        self.assertFalse(plan["tempo_matched"])

    def test_grid_is_fitted_to_the_kicks_or_not_trusted(self):
        rate, period = 44100, 60 / 127
        t = np.arange(int(.08 * rate)) / rate
        kick = np.sin(2 * np.pi * 60 * t) * np.exp(-t * 60)
        song = np.zeros(30 * rate, np.float32)
        for at in np.arange(.2, 29.8, period):
            song[int(at * rate):int(at * rate) + len(kick)] += kick
        # A tracker a little fast, and half a tenth of a second late.
        bpm, beats, _, trusted = analysis.fit_grid(song, rate, 128.4, np.arange(.3, 29, 60 / 128.4))
        self.assertTrue(trusted)
        self.assertEqual(bpm, 127.0)
        apart = (beats - .2 + period / 2) % period - period / 2
        self.assertLess(np.abs(apart).max(), .02)
        noise = np.random.default_rng(1).normal(0, .1, 30 * rate).astype(np.float32)
        self.assertFalse(analysis.fit_grid(noise, rate, 120, np.arange(0, 29, .5))[3])


class OverMusicTest(unittest.TestCase):
    def test_long_speech_keeps_the_music_audible(self):
        voice, tail = probe(20, 700), probe(2, 200)
        clip, info = dj.music_bridge(probe(40, 300), voice, tail)
        under = clip[5 * SR:15 * SR] - voice[round(4.5 * SR):round(14.5 * SR)]
        # 12 dB under the song's own level, never silent.
        self.assertAlmostEqual(20 * np.log10(rms(under) / rms(probe(1, 300))), dj.MUSIC_UNDER_DB, delta=.5)
        self.assertEqual(info["c_resume_sec"], info["duration_sec"])

    def test_voice_over_the_end_of_the_last_song(self):
        clip, start, info = dj.voice_over_end(probe(30, 300), probe(5, 700), None)
        self.assertEqual(start + len(clip), 30 * SR)
        self.assertGreater(rms(clip[2 * SR:3 * SR]), 0)
        self.assertEqual(info["voice"]["mode"], "over")


class LiveListTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.voice = str(Path(folder.name) / "voice.wav")
        sf.write(self.voice, probe(6, 700), SR)
        self.session = live.Session("list-tests", folder.name)
        self.song = live.Item("A", "a", None, None, False, 0, audio=live._int16(probe(90, 300)))

    async def test_unlisted_plan_becomes_a_plain_crossfade(self):
        c = live.Item("C", "c", None, None, True, 0, path="c", audio=self.song.audio, allowed=mixer.mix_list(LIST))
        self.session.produced = 40 * SR
        self.song.path = "a"
        with patch.object(live._hooks, "plan", return_value=({"strategy": "echo_out"}, None)):
            _, info = self.session._transition(self.song, c, 45, None)
        self.assertEqual(info["strategy"], "crossfade")

    async def test_goodbye_goes_over_the_last_song(self):
        s = self.session
        s._make_current(self.song)
        bye = live.Item("B", None, self.voice, None, False, 0, allowed=mixer.mix_list(LIST))
        s.pending.append(bye)
        s._advance()
        await asyncio.gather(*s.renders)
        self.assertEqual(bye.state, "ready")
        self.assertEqual(bye.from_item, "A")
        self.assertEqual(s.limit, bye.a_start)
        self.assertEqual(bye.a_start + len(bye.clip), len(self.song.audio))

    async def test_each_item_takes_the_list_of_its_scene(self):
        slug = "scene-list-tests"
        with patch.object(live, "LIVE_DIR", self.folder), patch.object(live.Session, "run", lambda self: asyncio.sleep(0)), \
                patch.object(live._hooks, "fragment_exists", return_value=True), \
                patch.object(live._hooks, "song_tags", return_value={}), patch.dict(live._sessions):
            await live.create_session(slug, live.SessionRequest(scene_mixes={"listed": LIST, "open": []}), None)
            for item_id, scene in (("1", "listed"), ("2", "open"), ("3", "listed")):
                await live.append_item(slug, live.ItemRequest(item_id=item_id, fragment_id="f", scene_id=scene), None)
            self.assertEqual([i.allowed for i in live._sessions[slug].items],
                             [mixer.mix_list(LIST), None, mixer.mix_list(LIST)])

    async def test_late_render_lets_the_song_go_on(self):
        for allowed, goes_on in ((None, False), (mixer.mix_list(LIST), True)):
            s = live.Session("list-tests", self.folder)
            song = live.Item("A", "a", None, None, False, 0, audio=self.song.audio)
            s._make_current(song)
            s.pos = s.limit
            s.pending.append(live.Item("C", "c", None, None, True, 0, state="rendering", from_item="A", allowed=allowed))
            s.produced, s.clock, s.fetched_end = 50 * SR, 47, 50
            self.assertEqual(s._take(SR) is not None, goes_on)

    async def test_mix_finished_too_late_still_plays_the_next_song(self):
        path = str(Path(self.folder) / "song.wav")
        sf.write(path, probe(90, 300), SR)
        for voice in (None, self.voice):
            s = live.Session("list-tests", self.folder)
            song = live.Item("A", "a", None, None, False, 0, path=path, audio=self.song.audio)
            s._make_current(song)
            c = live.Item("C", "c", voice, "over" if voice else None, True, 0, allowed=mixer.mix_list(LIST))
            s.pending.append(c)
            release = threading.Event()

            def slow_plan(*args):
                release.wait(20)
                return {**plan_bridge(90, 20), "strategy": "crossfade"}, None  # starts at 70 s of A

            with patch.object(live._hooks, "resolve_file", return_value=(path, False)), \
                    patch.object(live._hooks, "plan", side_effect=slow_plan):
                s.pos = s.limit = 60 * SR
                s.produced, s.clock, s.fetched_end = 60 * SR, 40, 200
                s._advance()
                await asyncio.sleep(.5)
                s.pos = s.limit = 80 * SR  # the song went on while the mix was being made
                s.produced, s.clock = 80 * SR, 74
                release.set()
                await asyncio.gather(*s.renders)
                self.assertEqual(c.state, "queued")
                s._advance()
                await asyncio.gather(*s.renders)
            self.assertEqual((c.state, s.errors), ("ready", []), c.error)
            self.assertEqual(c.from_item, "A")
            self.assertGreaterEqual(c.a_start, 80 * SR)

    def test_dj_is_not_covered_by_a_loud_part_after_a_quiet_intro(self):
        song = probe(40, 300, .4)
        song[:10 * SR] *= .05
        voice = probe(20, 700, .1)
        clip, _ = dj.music_bridge(song, voice)
        i = round(dj.DUCK_ATTACK_SEC * SR)
        loud = slice(15 * SR, 18 * SR)
        music = song[loud] * 10 ** (dj.MUSIC_UNDER_DB / 20)
        said = clip[loud] - music
        self.assertGreater(20 * np.log10(rms(said) / rms(music)), 6)


if __name__ == "__main__":
    unittest.main()
