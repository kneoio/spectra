"""What a job leaves in memory: nothing, also when it fails."""

import gc
import threading
import time
import unittest
import weakref
from unittest.mock import patch

import numpy as np

import service
from effects import end_with_effect
from worker import run_in_threadpool

SR = 44100


class Songs(np.ndarray):
    """An array that can be watched."""


class FailedJobTest(unittest.IsolatedAsyncioTestCase):
    async def test_a_failed_job_lets_go_of_its_songs(self):
        watched = []

        def job():
            songs = np.zeros((1000, 2)).view(Songs)
            watched.append(weakref.ref(songs))
            try:
                {}["first"]
            except KeyError as e:
                raise ValueError("no mix") from e

        gc.disable()  # the collector may take its time in the service, so it must go without
        try:
            for _ in range(3):
                with self.assertRaisesRegex(ValueError, "no mix"):
                    await run_in_threadpool(job)
            self.assertEqual([ref() is None for ref in watched], [True] * 3)
        finally:
            gc.enable()


class ReverbEndingTest(unittest.TestCase):
    def test_a_reverb_ending_moves_along_its_path(self):
        a = np.random.default_rng(1).standard_normal((12 * SR, 2)) * 0.1
        effect = {"kind": "reverb", "drastic": False, "cut_sec": 6.0, "decay_sec": 3.0, "level": 0.5, "width": 0.5,
                  "pan_path": [[0.0, 0.0], [1.0, 1.0], [4.0, 1.0]]}
        out = end_with_effect(a, SR, effect, 2.0, 10.0)
        self.assertEqual(out.shape, (10 * SR, 2))
        left, right = np.sqrt(np.mean(out[int(7.2 * SR):8 * SR] ** 2, axis=0))
        self.assertGreater(right, 2 * left)


class AnalysisTest(unittest.TestCase):
    def test_analyses_run_one_at_a_time(self):
        now, most, done, lock = [0], [0], [], threading.Lock()

        def analyse(sound_fragment_id, path, token):
            with lock:
                now[0] += 1
                most[0] = max(most[0], now[0])
            time.sleep(0.02)
            with lock:
                now[0] -= 1
                done.append(sound_fragment_id)

        with patch.object(service, "_analyze_and_store", analyse), patch.object(service, "mark_pending", return_value="t"):
            for i in range(5):
                self.assertEqual(service.analyze_track(service.AnalyzeRequest(soundFragmentId=str(i)))["status"], "accepted")
            service._analyses.submit(lambda: None).result()
        self.assertEqual((most[0], done), (1, ["0", "1", "2", "3", "4"]))


if __name__ == "__main__":
    unittest.main()
