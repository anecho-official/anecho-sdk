'use strict';
// Mono 16 kHz. A detector gets input PCM only, and returns a boolean. Streaming also accepts a worker Promise.
const STEP = 4000, HISTORY = 6 * STEP, FILE_WINDOW = 80000;

function check(result) {
  if (typeof result !== 'boolean') throw new TypeError('overlapDetector must return a boolean');
  return result;
}

function* fileWindows(x) {
  for (let start = 0; start < x.length; start += FILE_WINDOW) {
    const end = Math.min(start + FILE_WINDOW, x.length);
    yield x.slice(Math.max(0, end - FILE_WINDOW), end);
  }
}

function fileOverlap(x, detector) {
  for (const window of fileWindows(x)) {
    const value = detector(window, false);
    if (value && typeof value.then === 'function') {
      Promise.resolve(value).catch(() => {});
      throw new TypeError('Use enhanceAsync for an asynchronous detector');
    }
    if (check(value)) return true;
  }
  return false;
}

async function fileOverlapAsync(x, detector) {
  for (const window of fileWindows(x)) {
    if (check(await detector(window, false))) return true;
  }
  return false;
}

// Adapter for synchronous local segmentation returning one array of independent
// speaker probabilities per frame, at about 59 frames per second.
function segmentationDetector(predict) {
  return (audio, streaming) => {
    const input = new Float32Array(streaming ? HISTORY : FILE_WINDOW);
    input.set(audio);
    const scores = predict(input);
    if (!Array.isArray(scores) || !scores.length || !(scores[0].length >= 2)) {
      throw new TypeError('Expected independent per-speaker probabilities');
    }
    const start = streaming ? Math.floor(scores.length / 2) : 0;
    const end = streaming ? scores.length : Math.round(scores.length * audio.length / FILE_WINDOW);
    let count = 0;
    for (let i = start; i < end; i++) {
      let active = 0;
      for (const p of scores[i]) if (p >= 0.5) active++;
      count = active >= 2 ? count + 1 : 0;
      if (count >= 6) return true;
    }
    return false;
  };
}

class AdaptiveMix {
  constructor(detector, rate, delay) {
    if (rate !== 16000 || typeof detector !== 'function') {
      throw new TypeError('Adaptive mode requires 16 kHz and a callable overlapDetector');
    }
    this.detector = detector;
    this.delay = delay;
    this.history = new Float32Array(HISTORY);
    this.position = 0;
    this.nextCheck = 3 * STEP;
    this.previous = false;
    this.switchAt = null;
    this.pending = null;
  }

  accept(hit, when) {
    if (hit && this.previous) this.switchAt = Math.max(this.position, when + 2 * this.delay);
    this.previous = hit;
  }

  detect(window, stop) {
    if (this.pending) {
      this.previous = false;
      return;
    }
    const value = this.detector(window, true);
    if (!value || typeof value.then !== 'function') {
      this.accept(check(value), stop);
      return;
    }
    // A worker can return a Promise. Consume it only between audio callbacks.
    const job = { stop, done: false };
    this.pending = job;
    Promise.resolve(value).then(
      result => { job.result = result; job.done = true; },
      error => { job.error = error; job.done = true; }
    );
  }

  observe(x) {
    if (this.pending?.done) {
      const job = this.pending;
      this.pending = null;
      if ('error' in job) throw job.error;
      if (this.nextCheck === job.stop + STEP) this.accept(check(job.result), job.stop);
    }
    const start = this.position;
    const end = start + x.length;
    while (this.position < end && this.switchAt === null) {
      const stop = Math.min(end, this.nextCheck);
      const i = this.position % HISTORY;
      const chunk = x.subarray(this.position - start, stop - start);
      const n = Math.min(chunk.length, HISTORY - i);
      this.history.set(chunk.subarray(0, n), i);
      this.history.set(chunk.subarray(n));
      this.position = stop;
      if (stop === this.nextCheck) {
        const offset = stop % HISTORY;
        const window = new Float32Array(HISTORY);
        window.set(this.history.subarray(offset));
        window.set(this.history.subarray(0, offset), HISTORY - offset);
        this.nextCheck += STEP;
        this.detect(window, stop);
      }
    }
    this.position = end;
    return start;
  }

  mix(start, dry, output) {
    const switchAt = this.switchAt ?? Infinity;
    for (let i = 0; i < output.length && start + i < switchAt + STEP; i++) {
      const alpha = Math.max(0, start + i - switchAt + 1) / STEP;
      const soft = 0.5 * (output[i] + dry[i]);
      output[i] = (1 - alpha) * soft + alpha * output[i];
    }
    return output;
  }
}

module.exports = { AdaptiveMix, fileOverlap, fileOverlapAsync, segmentationDetector };
