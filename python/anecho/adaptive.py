"""Optional adaptive mixing for mono, 16 kHz Focus processors.

A detector takes (PCM, streaming) and must synchronously return a boolean.
It sees only the input, never a transcript or future streaming samples.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Executor

import numpy as np

Detector = Callable[[np.ndarray, bool], bool]
STEP = 4000
HISTORY = 6 * STEP
FILE_WINDOW = 80000


def pyannote_detector(model) -> Detector:
    """Wrap a local, preloaded multi-label speaker segmentation model (eval mode)."""
    import torch

    if model.training or getattr(model.specifications, "powerset_max_classes", None) is not None:
        raise ValueError("Expected a multi-label segmentation model in eval mode")
    device = next(model.parameters()).device

    @torch.inference_mode()
    def detect(audio, streaming):
        x = audio if streaming else np.pad(audio, (0, FILE_WINDOW - len(audio)))
        scores = model(torch.from_numpy(x)[None, None].to(device))[0].cpu().numpy()
        return from_scores(scores, streaming, len(audio))

    return detect


def from_scores(scores, streaming, length):
    if scores.ndim != 2 or scores.shape[1] < 2:
        raise ValueError("Expected independent per-speaker probabilities")
    recent = (
        scores[len(scores) // 2 :]
        if streaming
        else scores[: round(len(scores) * length / FILE_WINDOW)]
    )
    both = np.count_nonzero(recent >= 0.5, axis=1) >= 2
    return len(both) >= 6 and bool(np.any(np.convolve(both, np.ones(6), "valid") == 6))


def check(detector, samples, streaming):
    result = detector(samples, streaming)
    if not isinstance(result, (bool, np.bool_)):
        raise TypeError("overlap_detector must return a boolean")
    return bool(result)


def file_overlap(x, detector):
    for start in range(0, len(x), FILE_WINDOW):
        end = min(start + FILE_WINDOW, len(x))
        if check(detector, x[max(0, end - FILE_WINDOW) : end].copy(), False):
            return True
    return False


class AdaptiveMix:
    def __init__(self, detector: Detector, rate: int, delay: int, executor: Executor | None = None):
        if rate != 16000 or not callable(detector):
            raise ValueError("Adaptive mode requires 16 kHz and a callable overlap_detector")
        self.detector = detector
        self.executor = executor
        self.pending = None
        self.delay = delay
        self.history = np.zeros(HISTORY, dtype=np.float32)
        self.position = 0
        self.next_check = 3 * STEP
        self.previous = False
        self.switch = None

    def cancel(self):
        if self.pending is not None:
            self.pending.cancel()
            self.pending = None

    def _accept(self, hit, when):
        if hit and self.previous:
            self.switch = max(self.position, when + 2 * self.delay)
        self.previous = hit

    def _poll(self):
        if self.pending is None or not self.pending.done():
            return
        future, self.pending = self.pending, None
        # A check that missed the next interval cannot confirm adjacent hits.
        hit = future.result()
        if self.next_check == self.submitted + STEP:
            self._accept(hit, self.submitted)

    def observe(self, x):
        self._poll()
        start = self.position
        end = start + len(x)
        while self.position < end and self.switch is None:
            stop = min(end, self.next_check)
            i = self.position % HISTORY
            chunk = x[self.position - start : stop - start]
            n = min(len(chunk), HISTORY - i)
            self.history[i : i + n] = chunk[:n]
            self.history[: len(chunk) - n] = chunk[n:]
            self.position = stop
            if stop == self.next_check:
                window = np.roll(self.history, -(stop % HISTORY))
                self.next_check += STEP
                if self.executor is None:
                    self._accept(check(self.detector, window, True), stop)
                elif self.pending is None:
                    self.submitted = stop
                    self.pending = self.executor.submit(check, self.detector, window, True)
                else:
                    # No queue of stale decisions on an overloaded worker.
                    self.previous = False
        self.position = end
        return start

    def mix(self, start, dry, wet):
        if self.switch is not None and start >= self.switch + STEP:
            return wet
        result = 0.5 * wet + 0.5 * dry
        if self.switch is not None:
            a = max(0, self.switch - start)
            b = min(len(wet), self.switch + STEP - start)
            if a < b:
                alpha = (
                    np.arange(start + a - self.switch + 1, start + b - self.switch + 1, dtype=np.float32)
                    / STEP
                )
                result[a:b] = (1 - alpha) * result[a:b] + alpha * wet[a:b]
                result[b:] = wet[b:]
        return result
