"""Run with python -m unittest -v. No microphone or audio driver needed."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from sonar import AirSonarSystem, samples_to_distance


class RangingTests(unittest.TestCase):
    def setUp(self):
        self.s = AirSonarSystem()
        self.p = self.s.generate_ping_signal()

    def test_delayed_echo(self):
        for target in (0.30, 0.60, 1.20):
            with self.subTest(target=target):
                frame = self.s.synthetic_echo(self.p, target)
                measured = self.s.calculate_distance(frame, self.p)
                self.assertAlmostEqual(measured, target, delta=samples_to_distance(1, 44100))

    def test_silence(self):
        self.assertIsNone(self.s.calculate_distance(np.zeros(15435), self.p))
        self.assertFalse(self.s.calibrate_to_known_distance(.30)[0])

    def test_latency_correction(self):
        frame = self.s.synthetic_echo(self.p, .60, offset=45)
        self.s.calculate_distance(frame, self.p)
        self.assertTrue(self.s.calibrate_to_known_distance(.60)[0])
        self.assertAlmostEqual(self.s.calculate_distance(frame, self.p), .60, delta=.004)

    def test_demo_does_not_open_audio(self):
        with patch.dict('sys.modules', {'sounddevice': None}):
            self.assertEqual(self.s.play_and_record(self.p).shape, (int(self.s.sample_rate * self.s.record_duration),))

    def test_live_interface_with_mock_device(self):
        self.s.live = True
        def loopback(playback, **kwargs):
            self.assertEqual(kwargs['samplerate'], 44100)
            return np.roll(playback, 154)[:, None]
        device = SimpleNamespace(playrec=loopback, stop=lambda: None)
        with patch.dict('sys.modules', {'sounddevice': device}):
            frame = self.s.play_and_record(self.p)
            self.assertAlmostEqual(self.s.calculate_distance(frame, self.p), .60, delta=.004)
