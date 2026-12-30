import unittest

import numpy as np

import mixlog
from effects import end_with_effect

SR = 44100


class VarietyTest(unittest.TestCase):
    def test_a_cut_leaves_a_as_it_was_up_to_the_cut(self):
        a = np.random.default_rng(1).normal(0, 0.1, (4 * SR, 2))
        out = end_with_effect(a, SR, {"kind": "cut", "cut_sec": 2.0, "drastic": False}, 1.0, 3.0)
        np.testing.assert_array_equal(out[:int(1.9 * SR)], a[:int(1.9 * SR)])
        self.assertEqual(np.abs(out[2 * SR:]).max(), 0)

    def test_a_backspin_goes_back_the_way_it_came_and_gets_no_louder(self):
        a = np.random.default_rng(2).normal(0, 0.1, (8 * SR, 2))
        out = end_with_effect(a, SR, {"kind": "backspin", "cut_sec": 4.0, "spin_sec": 1.0, "drastic": False}, 3.0, 6.0)
        self.assertLessEqual(np.abs(out).max(), np.abs(a).max())
        self.assertGreater(np.abs(out[4 * SR:int(4.5 * SR)]).max(), 0.05)
        self.assertEqual(np.abs(out[5 * SR:]).max(), 0)

    def test_a_logged_mix_says_what_it_was_and_what_blocked_the_others(self):
        plan = {"strategy": "filter_sweep_plus", "a": {"bpm": 120, "key": "A", "scale": "minor"}, "c": {},
                "decision": {"by": "rules", "reasons": ["r"]}}
        row = mixlog.row(plan, "mix", None, None, ["kick swap: tempos too far apart"], False)
        self.assertEqual((row["strategy"], row["plus"], row["key_a"], row["key_c"]), ("filter_sweep", True, "A minor", None))
        self.assertEqual(row["blocked"], ["kick swap: tempos too far apart"])


if __name__ == "__main__":
    unittest.main()
