"""Network-free tests with a real analysis/synthesis graph and no weights."""

import unittest
from unittest.mock import patch

import numpy as np

from anecho import Model, Processor, ProcessorConfig, ProcessorParameter
from anecho.graph import Graph, Node


def processor(detector=None):
    graph = Graph(["wav"], {"wav": "out"}, [
        Node("analysis", "stft", ["wav"], ["spec"]),
        Node("synthesis", "istft", ["spec", "wav"], ["out"]),
    ])
    model = Model({}, {}, graph, {"sr": 16000})
    config = ProcessorConfig.optimal(model)
    config.overlap_detector = detector
    return Processor(model, "", config, verify_key=b"")


class ProcessorTests(unittest.TestCase):
    def test_short_audio(self):
        p = processor()
        for n in (0, 1, 160, 240, 479, 480, 481, 719):
            with self.subTest(samples=n):
                x = (0.3 * np.cos(np.arange(n) * 0.1)).astype(np.float32)
                y = p.enhance(x)
                self.assertEqual(y.shape, x.shape)
                np.testing.assert_allclose(y, x, atol=1e-5)
                self.assertEqual(p.take_processed_ms(), round(n / 16))

    def test_meter_combines_stream_and_files_once(self):
        for detector in (None, lambda *_: False, lambda *_: True):
            p = processor(detector)
            p.process(np.zeros(240))
            p.enhance(np.zeros(21600))
            p.enhance(np.zeros(241))
            self.assertEqual(p.take_processed_ms(), 1380)
            self.assertEqual(p.take_processed_ms(), 0)

    def test_failed_file_does_not_count(self):
        p = processor()
        with patch.object(p._ex, "run", side_effect=RuntimeError("failed")):
            with self.assertRaises(RuntimeError):
                p.enhance(np.zeros(960))
        self.assertEqual(p.take_processed_ms(), 0)

    def test_explicit_file_bypass(self):
        p = processor(lambda *_: self.fail("unexpected detection"))
        p.get_context().set_parameter(ProcessorParameter.Bypass, True)
        x = np.full(960, 0.25, dtype=np.float32)
        np.testing.assert_array_equal(p.enhance(x), x)
        self.assertEqual(p.take_processed_ms(), 0)
