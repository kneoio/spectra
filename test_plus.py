"""The plus versions of the mixes. No network, model downloads or database."""
import unittest
from types import SimpleNamespace

import numpy as np

import mixer
import plus
from test_dj_blend import SR, edge, probe, rms


def head(bass_from=0.0):
    """C's head as plus.choose reads it, its bass starting at bass_from."""
    times = np.arange(0, 30, 0.1)
    power = np.where(times >= bass_from, 1.0, 1e-4)
    return SimpleNamespace(downbeat=0.0, bpm=120.0, beats=np.arange(0, 30, 0.5), times=times,
                           group_power=lambda group, t: power[np.round(np.asarray(t) / 0.1).astype(int)])


C = head()


def plan(strategy="stem_blend", swap_beat=24, delay=0.0, **a):
    """16 s of 32 beats at 120 BPM, C's low end taking over at swap_beat."""
    kf = mixer.keyframer(0.0, 0.0, 1.0)
    return {"strategy": strategy, "a": {"mix_start_sec": 2.0, "stop_sec": 18.0, "bpm": 120.0, **a},
            "c": {"delay_sec": delay, "start_from_sec": 0.0, "playback_rate": 1.0}, "overlap_beats": 32,
            "automation": {"low": mixer.bass_swap(kf, swap_beat * 0.5, 0.0625, 16.0)}}


class ChoiceTest(unittest.TestCase):
    def test_every_plus_name_is_a_mix_type(self):
        for base in plus.LAYERS:
            self.assertIn(mixer.plus_name(base), mixer.MIX_TYPES)
        for no_plus in ("crossfade", "dj_blend", "dj_over_music", "dj_bridge"):
            self.assertNotIn(mixer.plus_name(no_plus), mixer.MIX_TYPES)

    def test_list_decides_and_half_the_time_without_one(self):
        self.assertTrue(plus.wants_plus(None, "stem_blend", 0.2))
        self.assertFalse(plus.wants_plus(None, "stem_blend", 0.7))
        self.assertFalse(plus.wants_plus(frozenset(["stem_blend"]), "stem_blend", 0.2))
        self.assertTrue(plus.wants_plus(frozenset(["stem_blend_plus"]), "stem_blend", 0.7))
        self.assertFalse(plus.wants_plus(None, "crossfade", 0.0))

    def test_drop_is_on_a_bar_line(self):
        chosen = plus.choose(plan(), C)
        self.assertEqual(chosen["strategy"], "stem_blend_plus")
        self.assertEqual(chosen["plus"]["drop_sec"], 12.0)  # beat 24 of 32 at 120 BPM

    def test_drop_waits_for_the_bass_and_lands_on_cs_bar(self):
        self.assertEqual(plus.choose(plan("kick_hold", swap_beat=28), C)["plus"]["drop_sec"], 14.0)
        self.assertEqual(plus.choose(plan("pad_hold", swap_beat=18), C)["plus"]["drop_sec"], 10.0)
        # After a tempo ramp C's bars count from its entry.
        self.assertEqual(plus.choose(plan("tempo_ramp", swap_beat=22, delay=3.0), C)["plus"]["drop_sec"], 11.0)

    def test_drop_reads_a_real_analysis_of_c(self):
        c = mixer.Track(edge())
        for base in plus.HOLDS:
            plus.choose(plan(base), c)

    def test_drop_waits_for_cs_own_bass(self):
        self.assertEqual(plus.choose(plan(swap_beat=16), head(bass_from=12.0))["plus"]["drop_sec"], 12.0)
        self.assertNotIn("drop", plus.choose(plan(), head(bass_from=20.0))["plus"]["layers"])

    def test_no_room_means_no_drop(self):
        chosen = plus.choose(plan("kick_hold", swap_beat=32), C)
        self.assertNotIn("drop", chosen["plus"]["layers"])


class RenderTest(unittest.TestCase):
    def test_c_low_end_waits_for_the_drop_and_the_seams_are_untouched(self):
        a, c = probe(18, 300), probe(20, 60)
        a_out, c_out = plus.apply(a, c, SR, plus.choose(plan(), C))
        np.testing.assert_allclose(a_out[:2 * SR], a[:2 * SR])
        self.assertLess(rms(c_out[2 * SR:10 * SR]), rms(c[2 * SR:10 * SR]) * 0.3)
        np.testing.assert_allclose(c_out[13 * SR:], c[13 * SR:])
        self.assertLess(rms(a_out[14 * SR:]), rms(a[14 * SR:]) * 0.5)

    def test_a_ring_out_gets_bigger_and_drops_c_in(self):
        effect = {"cut_sec": 4.0, "kind": "reverb", "decay_sec": 10.0, "level": 1.0, "open_sec": 6.0}
        base = plan("big_reverb_out", swap_beat=0, effect=effect)
        chosen = plus.choose(base, C)["a"]["effect"]
        self.assertGreater(chosen["level"], 1.0)
        self.assertGreater(chosen["decay_sec"], 10.0)
        self.assertNotIn("open_sec", chosen)
        self.assertEqual(base["a"]["effect"], effect)

    def test_a_plain_blend_filters_a_only_once_cs_bass_is_in(self):
        a, c = probe(18, 300), probe(20, 60)
        a_out, c_out = plus.apply(a, c, SR, plus.shape(plan()))
        np.testing.assert_allclose(a_out[:14 * SR], a[:14 * SR])
        self.assertLess(rms(a_out[17 * SR:]), rms(a[17 * SR:]) * 0.7)
        np.testing.assert_allclose(c_out, c)
        self.assertNotIn("plus", plus.shape(plan("filter_sweep")))

    def test_a_blend_with_its_own_drop_gets_a_chopped_last_bar(self):
        own = plan(swap_beat=16) | {"stem_drop_sec": 12.0, "stem_throw": {"level": 0.5}}
        chosen = plus.choose(own, C)
        self.assertEqual(chosen["plus"]["layers"], ["break"])
        a, c = probe(18, 300), probe(20, 500)
        a_out, c_out = plus.apply(a, c, SR, chosen)
        drop = 14 * SR  # 12 s after the mix starts at 2 s
        self.assertEqual(np.abs(a_out[drop - SR // 4:drop]).max(), 0.0)  # the stop
        self.assertLess(np.abs(c_out[10 * SR + SR // 2:12 * SR - SR // 100]).max(), 1e-9)
        np.testing.assert_allclose(c_out[12 * SR:], c[12 * SR:])

    def test_every_layer_renders_and_keeps_lengths(self):
        for base, layers in plus.LAYERS.items():
            effect = {"cut_sec": 12.0, "rise_sec": 4.0, "brake_sec": 1.0, "pattern": [[1, 2]], "beat_sec": 0.5,
                      "level": 0.4, "kind": "reverb", "decay_sec": 10.0, "run_sec": 4.0}
            a, c = probe(18, 300), probe(20, 500)
            a_out, c_out = plus.apply(a, c, SR, plus.choose(plan(base, effect=effect), C))
            self.assertEqual((len(a_out), len(c_out)), (len(a), len(c)), base)
            self.assertTrue(np.isfinite(a_out).all() and np.isfinite(c_out).all(), base)
            np.testing.assert_allclose(a_out[:SR], a[:SR], err_msg=base)

    def test_a_drop_layer_ends_where_the_drop_is_not_at_the_stop(self):
        # A riser plan goes on for beats into C after A ends.
        effect = {"cut_sec": 10.0, "rise_sec": 4.0, "beat_sec": 0.5, "level": 0.4}
        chosen = plus.choose(plan("noise_riser", effect=effect), C)
        self.assertEqual(chosen["plus"]["end_sec"], 12.0)
        a_out, _ = plus.apply(probe(18, 300), probe(20, 500), SR, chosen)
        self.assertEqual(len(a_out), 18 * SR)
