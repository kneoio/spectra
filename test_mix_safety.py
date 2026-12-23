"""Playback deadlines, recovery and encoded peak regressions."""
import asyncio
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

import dj
import live
import render
import service
from chain import plan_bridge
from test_dj_blend import SR, probe


class TimelineTest(unittest.IsolatedAsyncioTestCase):
    async def test_short_first_song_and_long_announcement_share_one_hls_stream(self):
        with tempfile.TemporaryDirectory() as folder:
            song, voice = [str(Path(folder) / f"{n}.wav") for n in ("song", "voice")]
            sf.write(song, probe(3, 220), SR)
            sf.write(voice, probe(6, 880), SR)
            s = live.Session("timeline", folder)
            a = live.Item("A", "a", None, None, False, 0)
            c = live.Item("C", "c", voice, "over", True, 0)
            try:
                with patch.object(live._hooks, "resolve_file", return_value=(song, False)):
                    for item in (a, c):
                        s.items.append(item)
                        s.pending.append(item)
                        s._advance()
                        await asyncio.gather(*s.renders)
                        await s._tick(0)
                s.end_requested = True
                s.fetched_end = s.produced / SR
                await s._tick(s.fetched_end)
                self.assertEqual(s.state, "ended")
                self.assertEqual(s.errors, [])
                self.assertEqual(c.info["strategy"], "dj_bridge")
                self.assertEqual(s.marks, [(0, "A"), (1.5, "C")])
                self.assertAlmostEqual(s.listed_end, 3 + 6 + 3 - .3 - 1.5, delta=.06)
                playlist = s.tagged_playlist()
                self.assertIn("#EXT-X-ENDLIST", playlist)
                self.assertNotIn("#EXT-X-DISCONTINUITY\n", playlist)
            finally:
                await s.destroy()

    async def test_short_tracks_still_request_a_transition_after_encoder_startup(self):
        for seconds in (1, 3, 5, 7, 8, 15, 30, 47, 90):
            s = live.Session("timeline", "")
            item = live.Item("A", "a", None, None, False, 0,
                             audio=np.zeros((seconds * SR, 2), dtype=np.int16))
            s.items.append(item)
            s._make_current(item)

            async def write(block, _):
                s.produced += len(block)

            with patch.object(s, "_write", write):
                await s._tick(0)
                self.assertIsNotNone(s.status()["next_item_due_sec"], seconds)
                self.assertGreaterEqual(len(item.audio) - s.pos, min(2, seconds / 2) * SR)
                self.assertLessEqual(len(item.audio) - s.limit, min(40, seconds / 2) * SR)
                if seconds == 90:
                    self.assertEqual(s.limit, 50 * SR)
                # With no successor it must drain even if the song is short.
                s.fetched_end = seconds
                await s._tick(seconds)
                self.assertTrue(s._dry())
                self.assertEqual(s.produced, seconds * SR)

    async def test_sub_chunk_intro_drains_without_a_player_or_successor(self):
        s = live.Session("timeline", "")
        s._make_current(live.Item("A", "a", None, None, False, 0, audio=np.zeros((SR, 2), dtype=np.int16)))
        with patch.object(s, "_write"):
            await s._tick(0)
            self.assertEqual(s._due_sec(), 0)
            s.startup_wait -= live.PLAN_LEAD_SEC
            await s._tick(0)
            self.assertTrue(s._dry())

    async def test_late_append_after_the_preferred_deadline(self):
        s = live.Session("timeline", "")
        a = live.Item("A", "a", None, None, False, 0, audio=np.zeros((15 * SR, 2), dtype=np.int16))
        s._make_current(a)
        s.pos = s.produced = s.limit
        block, _ = s._take(SR)
        s.produced += len(block)
        s.clock = 10
        self.assertEqual(s._due_sec(), 0)
        c = live.Item("C", "c", None, None, True, 0, state="rendering", from_item="A")
        s.pending.append(c)
        with patch.object(live._hooks, "resolve_file", return_value=("c", False)), \
                patch.object(live, "load_audio", return_value=probe(3, 330)):
            await s._render(c, a, s.limit / SR)
        self.assertEqual(c.info["strategy"], "crossfade")
        self.assertEqual(c.a_start, 14 * SR)
        self.assertEqual(s._take(SR)[1], "C")
        self.assertEqual(s._take(SR)[1], "C")
        self.assertEqual(s.errors, [])


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.a, self.c, self.voice, self.out = [str(Path(tmp.name) / f"{n}.wav") for n in "acvo"]
        sf.write(self.a, probe(4, 220), SR)
        sf.write(self.c, probe(3, 330), SR)
        sf.write(self.voice, probe(6, 880), SR)
        self.session = live.Session("recovery", tmp.name, produced=10 * SR)
        self.previous = live.Item("A", "a", None, None, False, 0, path=self.a,
                                  audio=live._int16(render.load_audio(self.a)))
        self.item = live.Item("C", "c", self.voice, "over", True, 0)
        resolver = patch.object(live._hooks, "resolve_file", return_value=(self.c, False))
        resolver.start()
        self.addCleanup(resolver.stop)

    def test_bad_optional_analysis_or_invalid_resume_preserves_the_complete_recording(self):
        bad = dict(a_start_sec=2, c_resume_sec=10, duration_sec=1)
        for error in (OSError("model unavailable"), None):
            with patch.object(live._hooks, "plan", side_effect=error, return_value=(plan_bridge(4), None)), \
                    patch.object(live, "dj_clip", return_value=(probe(1, 200), bad)):
                self.session._render_sync(self.item, self.previous, 1)
            info = self.item.info
            self.assertEqual(info["strategy"], "dj_bridge")
            self.assertAlmostEqual(info["voice"]["end_sec"] - info["voice"]["start_sec"], 6)
            self.assertLessEqual(self.item.c_resume, 3 * SR)
            self.assertGreater(len(self.item.clip), info["voice"]["end_sec"] * SR)

    def test_invalid_optional_voice_keeps_song_but_missing_source_is_an_error(self):
        sf.write(self.voice, np.empty((0, 2)), SR)
        self.session._render_sync(self.item, None, 0)
        self.assertEqual(self.item.length_sec, 3)
        sf.write(self.c, np.empty((0, 2)), SR)
        with self.assertRaisesRegex(ValueError, "empty song"):
            self.session._render_sync(self.item, None, 0)

    def test_planning_that_uses_up_the_budget_skips_effects(self):
        with patch.object(live, "time") as clock, \
                patch.object(live._hooks, "plan", return_value=(plan_bridge(4), None)), \
                patch.object(live, "dj_clip") as effects:
            clock.monotonic.side_effect = [0, 9]
            self.session._render_sync(self.item, self.previous, 1)
        effects.assert_not_called()
        self.assertEqual(self.item.info["strategy"], "dj_bridge")

    def test_long_intro_decodes_once_and_keeps_the_final_word(self):
        sf.write(self.voice, probe(15, 880), SR)
        with patch.object(live, "load_audio", wraps=render.load_audio) as decode, \
                patch.object(dj, "load_audio") as reread:
            self.session._render_sync(self.item, None, 0)
        self.assertEqual(decode.call_count, 2)
        reread.assert_not_called()
        self.assertEqual(self.item.info["voice"]["end_sec"], 15)
        self.assertEqual(self.item.length_sec, 16.5)

    def test_two_announcements_and_short_songs_keep_timeline_after_retry(self):
        def voiced(plan, stems):
            return dj.render_voice(self.c, [self.voice] * 2, [1, 1], self.out, self.a, plan, stems)

        with patch.object(service, "_live_plan", return_value=(plan_bridge(4), None)):
            entry, strategy, *_ = service._render_pair(self.a, self.c, "a", "c", lambda _: None, voiced, "dj_bridge")
        self.assertEqual(strategy, "dj_bridge")
        output = render.load_audio(self.out)
        self.assertEqual(len(output), round(entry * SR) + 3 * SR)
        # Both recordings occupy six seconds, with a 2.2 s gap between them.
        self.assertAlmostEqual(entry, 6 + 4 - 1.5 - .3 + 6 - 1.5)
        for start in (0, entry + 1.5 - 6):
            i = round(start * SR)
            samples = output[i:i + 6 * SR, 0]
            carrier = probe(6, 880, 1)[:, 0]
            for j in (0, 5 * SR):
                self.assertGreater(np.mean((samples * carrier)[j:j + SR]), .03)

    def test_broadcast_crossfade_on_failed_analysis(self):
        def broadcast(plan, stems):
            return render.render_broadcast(plan, self.a, self.c, self.out, stems)

        with patch.object(service, "_live_plan", side_effect=ValueError("no beats")):
            entry, strategy, *_ = service._render_pair(self.a, self.c, "a", "c", lambda _: None, broadcast, "crossfade")
        self.assertEqual((entry, strategy), (2.5, "crossfade"))
        self.assertEqual(sf.info(self.out).frames, round(5.5 * SR))


class EncoderTest(unittest.TestCase):
    def test_peak_detector_crosses_processing_blocks(self):
        x = probe(2, 11025, .95)
        x[65535:65537] = .99
        up = render.signal.resample_poly(x, 4, 1, axis=0)
        np.testing.assert_allclose(render._oversampled_peaks(x), abs(up).reshape(len(x), -1).max(axis=1))

    def test_aac_and_opus_reconstruction(self):
        x = probe(2, 997, .99)
        x[SR:SR + 10] *= 2
        pcm = live._int16(x)
        self.assertLess(np.abs(pcm.astype(float)).max(), 32767)
        with tempfile.TemporaryDirectory() as folder:
            opus = str(Path(folder) / "probe.opus")
            render.write_audio(x, opus, "opus")
            decoded, sr = sf.read(opus, always_2d=True)
            self.assertEqual(len(decoded), 2 * sr)
            self.assertLess(render._oversampled_peaks(decoded).max(), 1)
            cmd = [render.FFMPEG_PATH, "-v", "error"]
            aac = subprocess.check_output(cmd + ["-f", "s16le", "-ar", str(SR), "-ac", "2", "-i", "-",
                                          "-af", live.AAC_FILTER, "-c:a", "aac", "-b:a", live.AAC_BITRATE,
                                          "-f", "adts", "-"], input=pcm.tobytes())
            raw = subprocess.check_output(cmd + ["-i", "-", "-f", "f32le", "-"], input=aac)
            decoded = np.frombuffer(raw, np.float32).reshape(-1, 2)
            self.assertLess(abs(len(decoded) - len(x)), 2048)
            self.assertLess(render._oversampled_peaks(decoded).max(), 1)
