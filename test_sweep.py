import unittest

import numpy as np

from effects import SWEEP_EASE, sweep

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


if __name__ == "__main__":
    unittest.main()
