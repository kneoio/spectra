import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

import service
from chain import plan_bridge
from render import RENDER_SR


class BroadcastTest(unittest.IsolatedAsyncioTestCase):
    async def test_complete_wave_with_delayed_entry(self):
        with tempfile.TemporaryDirectory() as folder:
            a, c = uuid.uuid4(), uuid.uuid4()
            paths = {}
            for fragment, hz in ((a, 440), (c, 880)):
                path = str(Path(folder) / f"{fragment}.wav")
                sf.write(path, 0.1 * np.sin(2 * np.pi * hz * np.arange(4 * RENDER_SR) / RENDER_SR), RENDER_SR)
                paths[str(fragment)] = path
            plan = plan_bridge(4, 1)
            plan["c"]["delay_sec"] = 0.25
            with patch.object(service, "_resolve_file", side_effect=lambda key, _: (paths[key], False)), \
                    patch.object(service, "_plan_for", return_value=(plan, None)) as planner:
                response = await service.broadcast_mix(a, c, "test")
            try:
                self.assertTrue(planner.call_args.args[6])  # advanced strategies
                self.assertEqual(float(response.headers["X-Mix-C-Start-Sec"]), 3.25)
                audio, sr = sf.read(response.path)
                self.assertEqual(audio.shape, (round(7.25 * sr), 2))
                np.testing.assert_array_equal(audio[:sr, 0], sf.read(paths[str(a)])[0][:sr])
                np.testing.assert_array_equal(audio[-sr:, 0], sf.read(paths[str(c)])[0][-sr:])
            finally:
                await response.background()
            self.assertFalse(Path(response.path).exists())
            self.assertTrue(all(Path(path).exists() for path in paths.values()))

    async def test_voice_routes(self):
        from io import BytesIO
        from fastapi import UploadFile

        with tempfile.TemporaryDirectory() as folder:
            sr = RENDER_SR
            song = str(Path(folder) / "song.wav")
            sf.write(song, 0.1 * np.sin(2 * np.pi * 220 * np.arange(10 * sr) / sr), sr)
            for pair in (False, True):
                for count in (1, 2):
                    uploads = []
                    for hz in (440, 880)[:count]:
                        data = BytesIO()
                        sf.write(data, 0.1 * np.sin(2 * np.pi * hz * np.arange(sr) / sr), sr, format="WAV")
                        data.seek(0)
                        uploads.append(UploadFile(data, filename="voice.wav"))
                    with patch.object(service, "_resolve_file", return_value=(song, False)), \
                            patch.object(service, "_live_plan", return_value=(plan_bridge(10, 2), None)):
                        response = await service.voice_mix(uuid.uuid4(), uploads, [0.5, 1][:count],
                                                           uuid.uuid4() if pair else None, "test")
                    try:
                        audio, _ = sf.read(response.path)
                        entry = float(response.headers["X-Mix-C-Start-Sec"])
                        self.assertAlmostEqual(len(audio) / sr, entry + 10, places=3)
                        if not pair or count == 2:
                            self.assertAlmostEqual(np.max(audio[:sr // 4]), 0.05, delta=0.005)
                        np.testing.assert_array_equal(audio[-sr:, 0], sf.read(song)[0][-sr:])
                    finally:
                        await response.background()

    async def test_jingle_sequences(self):
        from io import BytesIO
        from fastapi import UploadFile

        with tempfile.TemporaryDirectory() as folder:
            sr = RENDER_SR
            ids = [uuid.uuid4() for _ in range(4)]
            paths = {}
            for key, hz, frames in zip(ids, [220, 330, 440, 550], [sr, 4*sr, sr, sr//2]):
                path = str(Path(folder) / f"{key}.wav")
                sf.write(path, 0.1 * np.cos(2*np.pi*hz*np.arange(frames)/sr), sr)
                paths[str(key)] = path
            for bulletin, bed, intro in [(False, False, False), (False, False, True),
                                          (True, False, False), (True, True, False), (True, True, True)]:
                data = BytesIO()
                sf.write(data, 0.1*np.cos(2*np.pi*660*np.arange(sr)/sr), sr, format="WAV")
                data.seek(0)
                upload = UploadFile(data, filename="opening.wav") if intro else None
                with patch.object(service, "_resolve_file", side_effect=lambda key, _: (paths[key], False)):
                    response = await service.jingle_mix(ids[0], ids[1], ids[2] if bulletin else None,
                                                        ids[3] if bed else None, upload, 0.5, "test")
                try:
                    audio, rate = sf.read(response.path)
                    self.assertEqual(rate, sr)
                    offset = sr if bulletin and intro else 0
                    np.testing.assert_array_equal(audio[offset:offset+sr, 0], sf.read(paths[str(ids[0])])[0])
                    if bulletin:
                        self.assertEqual(len(audio), offset + 6*sr)
                        middle = audio[offset+2*sr:offset+3*sr, 0]
                        spectrum = np.abs(np.fft.rfft(middle)) * 2 / sr
                        self.assertAlmostEqual(spectrum[330], 0.1, delta=0.001)
                        self.assertAlmostEqual(spectrum[550], 0.032 if bed else 0, delta=0.003)
                        if intro:
                            self.assertAlmostEqual(audio[0, 0], 0.05, delta=0.001)
                    last = ids[2] if bulletin else ids[1]
                    np.testing.assert_array_equal(audio[-sr:, 0], sf.read(paths[str(last)])[0][-sr:])
                finally:
                    await response.background()
                self.assertFalse(Path(response.path).exists())
