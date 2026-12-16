"""Network-free tests. Run with python -m unittest discover -s tests."""

import unittest
from concurrent.futures import Future

import numpy as np

from anecho import ProcessorConfig
from anecho.adaptive import AdaptiveMix, file_overlap, from_scores


def zeros(n):
    return np.zeros(n, dtype=np.float32)


class ManualWorker:
    def __init__(self):
        self.jobs = []

    def submit(self, *args):
        job = Future()
        self.jobs.append(job)
        return job


class AdaptiveTests(unittest.TestCase):
    def test_opt_in_and_rate(self):
        self.assertIsNone(ProcessorConfig(16000, 240).overlap_detector)
        with self.assertRaises(ValueError):
            AdaptiveMix(lambda x, live: True, 8000, 120)
        with self.assertRaises(TypeError):
            file_overlap(zeros(100), lambda x, live: 1)

    def test_short_file_and_last_window(self):
        windows = []

        def check(x, live):
            self.assertFalse(live)
            windows.append(len(x))
            return x[-1] > 0

        self.assertFalse(file_overlap(zeros(0), check))
        self.assertFalse(file_overlap(zeros(40), check))
        clip = zeros(80001)
        clip[-1] = 1
        self.assertTrue(file_overlap(clip, check))
        self.assertEqual(windows, [40, 80000, 80000])

    def test_recent_frames_exclude_old_and_zero_padding(self):
        scores = np.zeros((20, 3))
        scores[:15, :2] = 0.5
        self.assertTrue(from_scores(scores, False, 80000))
        self.assertFalse(from_scores(scores, False, 20000))
        self.assertFalse(from_scores(scores, True, 24000))
        scores[15, :2] = 0.7
        self.assertTrue(from_scores(scores, True, 24000))

    def test_variable_calls(self):
        x = np.arange(1, 59001, dtype=np.float32)

        def run(size):
            times = iter(range(12000, 40000, 4000))

            def detect(w, stream):
                t = next(times)
                self.assertTrue(stream)
                np.testing.assert_array_equal(w, np.pad(x[:t], (24000, 0))[-24000:])
                return t == 12000 or t >= 32000

            mix = AdaptiveMix(detect, 16000, 240)
            y = []
            for j in range(0, len(x), size):
                z = x[j : j + size]
                y.append(mix.mix(mix.observe(z), zeros(len(z)), np.ones_like(z)))
            self.assertEqual(mix.switch, 36480)
            return np.concatenate(y)

        y = run(len(x))
        self.assertEqual(y[36479], 0.5)
        self.assertEqual(y[38479], 0.75)
        self.assertEqual(y[40479], 1.0)
        for size in (107, 240, 1600):
            np.testing.assert_array_equal(y, run(size))

    def test_late_jobs_are_discarded(self):
        pool = ManualWorker()
        mix = AdaptiveMix(lambda *_: True, 16000, 240, pool)
        mix.observe(zeros(16000))
        self.assertEqual(len(pool.jobs), 1)
        pool.jobs[-1].set_result(True)
        mix.observe(zeros(4000))
        pool.jobs[-1].set_result(True)
        mix.observe(zeros(4000))
        self.assertIsNone(mix.switch)
        pool.jobs[-1].set_result(True)
        mix.observe(zeros(240))
        self.assertEqual(mix.switch, 24480)

    def test_cancel_pending(self):
        pool = ManualWorker()
        mix = AdaptiveMix(lambda *_: True, 16000, 240, pool)
        mix.observe(zeros(12000))
        mix.cancel()
        self.assertTrue(pool.jobs[0].cancelled())
