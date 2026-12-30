import unittest

import numpy as np

from effects import SWEEP_EASE, auto_pan, sweep

SR = 44100


class SweepTest(unittest.TestCase):
    def test_a_ringing_sweep_starts_without_a_boom(self):
        noise = np.random.default_rng(1).normal(0, 0.1, (8 * SR, 2))
        out = sweep(noise, SR, np.linspace(0, 1, len(noise)) ** SWEEP_EASE * 0.95, "high", 5.0)
        hz = np.fft.rfftfreq(SR, 1 / SR)
        for second, limit in ((0, 1.0), (1, 2.0)):  # the loudest narrow band against the untouched sound, dB
            a, b = (np.abs(np.fft.rfft(x[second * SR:(second + 1) * SR, 0])) ** 2 for x in (noise, out))
            for centre in np.geomspace(50, 4000, 30):
                band = (hz >= centre / 1.06) & (hz < centre * 1.06)
                self.assertLess(10 * np.log10(b[band].sum() / a[band].sum()), limit, (second, centre))

    def test_panning_keeps_the_bass_in_the_middle_and_mono_as_it_was(self):
        t = np.arange(4 * SR) / SR
        tone = lambda hz: np.repeat(0.2 * np.sin(2 * np.pi * hz * t)[:, None], 2, axis=1)
        bass, high = auto_pan(tone(60), SR, 0.5, 2, 1.0), auto_pan(tone(2000), SR, 0.5, 2, 1.0)
        np.testing.assert_allclose(bass[:, 0], bass[:, 1], atol=0.005)
        self.assertGreater(np.abs(high[:, 0] - high[:, 1]).max(), 0.25)
        mono = high[SR // 10:-SR // 10].mean(axis=1) / 0.2
        self.assertGreater(np.sqrt(2 * np.mean(mono ** 2)), 10 ** (-3 / 20))
        self.assertLess(np.abs(mono).max(), 1.02)


if __name__ == "__main__":
    unittest.main()
