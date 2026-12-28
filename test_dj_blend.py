"""Signal-level regression tests. No network, model downloads or live stream."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

import dj
import effects
import live
import mixer
import render
import service
import stems
import strategies

SR = render.RENDER_SR


def probe(seconds, hz, amplitude=0.1):
    samples = amplitude * np.sin(2 * np.pi * hz * np.arange(round(seconds * SR)) / SR)
    return np.repeat(samples[:, None], 2, axis=1)


def edge(bpm=120, seconds=15):
    times = np.arange(0, seconds, 0.02)
    levels = {name: np.full_like(times, -24.) for group in mixer.BAND_GROUPS.values() for name in group}
    return dict(times=times, hop_sec=.02, levels_db=levels, bands=[dict(name=k) for k in levels],
                rms_db=levels["bass"], bpm=bpm, beats=np.arange(.125, seconds, 60 / bpm),
                key="C", scale="major", file_duration_sec=seconds, segment_offset_sec=0.0)


def rms(x):
    return np.sqrt(np.mean(x ** 2))


class SpeechTest(unittest.TestCase):
    def test_quiet_dj_over_sudden_loud_music(self):
        music = probe(5, 800, .6)
        music[:2 * SR] *= .05
        voice = probe(2, 440, .001)
        out = dj._speech_mix(music, voice, 1)
        # No attenuation outside the attack and release. A loud chorus can't
        # drown out the recording even after the voice boost has hit its cap.
        np.testing.assert_array_equal(out[:SR // 2], music[:SR // 2])
        np.testing.assert_array_equal(out[-SR // 4:], music[-SR // 4:])
        residual = out[2*SR:3*SR] - voice[SR:]
        self.assertGreater(20 * np.log10(rms(voice) / rms(residual)), 16)

    def test_short_song_does_not_cut_off_speech(self):
        voice = probe(7, 440)
        clip, info = dj._over_intro(probe(1, 200), voice)
        self.assertEqual(info["voice"]["end_sec"], 7)
        self.assertGreater(len(clip), len(voice))
        self.assertLessEqual(info["c_resume_sec"], 1)
        self.assertGreater(rms(clip[len(voice) - SR // 4:len(voice)]), .04)

    def test_quieter_words_stay_above_the_bed_across_a_pause(self):
        voice = probe(3, 500)
        voice[SR:2*SR] = 0
        voice[2*SR:] *= .2
        mix = dj._speech_mix(probe(3, 90), voice, 0)
        bed = mix - voice
        self.assertAlmostEqual(rms(bed[SR:2*SR]), rms(bed[2*SR:]), delta=.0001)
        self.assertGreaterEqual(20 * np.log10(rms(voice[2*SR:]) / rms(bed[2*SR:])), 11.9)

    def test_instrumental_only_inside_dj_window(self):
        singing, backing = probe(4, 800), probe(4, 100)
        parts = dict(vocals=singing, drums=backing, bass=backing * 0, other=backing * 0)
        song = np.pad(singing + backing, ((5 * SR, 0), (0, 0)))
        render._instrumental_window(song, stems.EdgeStems(5, parts), 6, 2)
        np.testing.assert_allclose(song[6*SR:8*SR], backing[SR:3*SR])
        np.testing.assert_allclose(song[-SR // 2:], (singing + backing)[-SR // 2:])

    def test_plan_avoids_singing_during_the_dj_and_fits_the_voice(self):
        singing = [{"start": 0, "end": 4}]
        for seconds in (1, 4):
            plan = mixer.plan_mix(edge(), edge(), vocals_c=singing, dj_seconds=seconds)
            self.assertEqual(plan["strategy"], "dj_blend")
            self.assertEqual(plan["score"]["dj_vocal_overlap"], 0)
            start = plan["dj_start_sec"]
            self.assertGreaterEqual(start, dj.DUCK_ATTACK_SEC + dj.SEAM_SEC)
            self.assertGreaterEqual(plan["c"]["start_from_sec"] + start, 4)
            self.assertAlmostEqual(start + seconds + 2, plan["overlap_sec"])

    def test_bass_is_not_muted_at_the_swap(self):
        points = mixer.bass_swap(mixer.keyframer(0, 0, 1), 2, .0625, 4)
        gains = [render._band_gain(points, key, SR, 1, 2)[0] for key in ("a_db", "c_db")]
        self.assertAlmostEqual(sum(gains), 1, delta=.01)

    def test_stem_handoff_keeps_bass_and_drums(self):
        track = mixer.Track(edge())
        parts = stems.EdgeStems(0, dict.fromkeys(render.STEMS, probe(15, 60)))
        for loop in (None, {"from_sec": 0, "to_sec": 2, "repeats": 2}):
            plan = mixer.plan_mix(edge(), edge())
            plan["overlap_beats"] = 8
            plan["a"]["mix_start_sec"] = 10
            plan["c"]["start_from_sec"] = 0
            with patch.object(strategies, "_stem_blend_match", return_value=plan), \
                    patch.object(strategies, "_stem_loop", return_value=loop):
                result = strategies._stem_blend_plan(track, track, edge(), edge(), "beats", None, None,
                                                     None, lambda _: None, parts, parts, 0)
            for name in ("bass", "drums"):
                curves = result["stem_automation"]
                gain = sum(render._stem_gain(curves[k][name], 8000, 1000) for k in ("a", "c"))
                if loop:  # C's drums join A's on top
                    gain = np.minimum(gain, 1)
                # No stop anywhere: something is always playing.
                self.assertGreater(gain.min(), .93)
                self.assertAlmostEqual(gain[1000], 1, delta=.2)

    def test_mashup_is_as_voice_alone_over_c_until_the_drop(self):
        plan = mixer.plan_mix(edge(), edge())
        plan["overlap_beats"] = 16
        result = strategies._stem_drop_plan(plan, 16, 0.5, 0, False, lambda _: None, mashup=True)
        curves = result["stem_automation"]
        self.assertEqual(result["strategy"], "mashup")
        at = 2000  # two seconds in, ms
        for name in ("drums", "bass", "other"):
            self.assertLess(render._stem_gain(curves["a"][name], 8000, 1000)[at], .01)
            self.assertGreater(render._stem_gain(curves["c"][name], 8000, 1000)[at], .99)
        self.assertGreater(render._stem_gain(curves["a"]["vocals"], 8000, 1000)[at], .99)
        self.assertLess(render._stem_gain(curves["c"]["vocals"], 8000, 1000)[at], .01)

    def test_chop_drop_plays_right_up_to_the_drop(self):
        effect = {"beat_sec": 0.5, "pattern": strategies.CHOP, "run_sec": 4.0, "level": 0.8}
        out = effects.chop(probe(8, 300), SR, 2 * SR, effect)
        self.assertEqual(len(out), 4 * SR)
        self.assertGreater(np.abs(out[:3 * SR]).max(), 0.1)
        self.assertGreater(np.abs(out[int(3.5 * SR):]).max(), 0.1)

    def test_a_transition_is_never_louder_than_the_songs(self):
        song = probe(4, 300)
        mix = np.concatenate([song, song * 3, song])
        render.hold_level(mix, SR, [song, song * 0.5])
        for start in range(5 * SR, 7 * SR, SR // 2):
            self.assertLess(rms(mix[start:start + SR // 2]), rms(song) * 1.05)
        np.testing.assert_allclose(mix[:3 * SR], song[:3 * SR])
        np.testing.assert_allclose(mix[9 * SR:], song[1 * SR:])

    def test_handoff_matches_actual_rendered_samples(self):
        x = probe(24, 455)
        for bpm in (119.94, 119.5, 123):
            plan = mixer.plan_mix(edge(), edge(bpm, 24))
            for keylock in (True, False):
                bounds = render.transition_bounds(plan, keylock=keylock)
                y = render.build_c_output(x, SR, plan, keylock)
                end = round(bounds["duration_sec"] * SR)
                resume = round(bounds["c_resume_sec"] * SR)
                np.testing.assert_array_equal(y[end-100:end], x[resume-100:resume])


class LiveTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = str(Path(folder.name) / "song.wav")
        sf.write(self.path, probe(15, 310), SR)
        self.session = live.Session("dj-tests", folder.name)
        self.previous = live.Item("A", "a", None, None, False, 0,
                                  path=self.path, audio=live._int16(probe(15, 310)))
        self.item = live.Item("C", "c", None, "over", True, 0, path=self.path, audio=self.previous.audio)
        self.session.produced = 20 * SR

    def test_announcements_and_late_items_skip_expensive_work(self):
        with patch.object(live._hooks, "plan") as planner:
            for seconds, budget in [(13, 20), (3, 1)]:
                self.session.produced = budget * SR
                clip, info = self.session._transition(self.previous, self.item, 14, probe(seconds, 700))
                self.assertEqual(info["strategy"], "dj_bridge")
                self.assertEqual(info["a_start_sec"], 14)
                self.assertLess(info["voice"]["end_sec"], len(clip) / SR)
                self.assertLessEqual(np.abs(clip).max(), 10 ** (render.PEAK_TARGET_DBFS / 20) + 1e-8)
            planner.assert_not_called()

    def test_unplannable_music_is_an_error(self):
        self.item.voice_mode = None
        with patch.object(live._hooks, "plan", side_effect=ValueError("no beats")) as planner:
            with self.assertRaisesRegex(ValueError, "no beats"):
                self.session._transition(self.previous, self.item, 0, None)
        self.assertTrue(planner.call_args.args[2])

    def test_between_with_too_short_incoming_music_is_an_error(self):
        self.item.voice_mode = "between"
        self.item.path = str(Path(self.path).with_name("short.wav"))
        sf.write(self.item.path, probe(5, 800), SR)
        self.item.audio = live._int16(render.load_audio(self.item.path))
        plan = mixer.plan_mix(edge(), edge(seconds=5))
        with patch.object(live._hooks, "plan", return_value=(plan, None)):
            with self.assertRaisesRegex(ValueError, "too short"):
                self.session._transition(self.previous, self.item, 0, probe(7, 440))

    def test_dj_path_uses_voice_duration_without_effects_or_separation(self):
        heard = {"music": None, "vocals": [{"start": 0, "end": 15}]}
        with patch.object(service, "spectral_map", side_effect=[edge(), edge()]), \
                patch.object(service, "_listen", return_value=(heard, heard)), \
                patch.object(stems, "stored_edge", return_value=None) as stored, \
                patch.object(stems, "make_and_store") as separate, \
                patch.object(service, "plan_transition") as effects:
            clip, info = self.session._transition(self.previous, self.item, 0, probe(3, 440))
        self.assertEqual(info["strategy"], "dj_blend")
        self.assertAlmostEqual(info["voice"]["end_sec"] - info["voice"]["start_sec"], 3)
        self.assertGreater(len(clip), 3 * SR)
        stored.assert_called()
        separate.assert_not_called()
        effects.assert_not_called()
