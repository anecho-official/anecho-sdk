'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { AdaptiveMix, fileOverlap, segmentationDetector } = require('../src/adaptive');
const { Processor, ProcessorConfig } = require('../src');
const zeros = n => new Float32Array(n);

test('file routing covers the end without feeding padding to a custom detector', () => {
  const x = zeros(80001);
  x[80000] = 1;
  let windows = 0;
  assert.ok(fileOverlap(x, (w, live) => {
    windows++;
    assert.equal(w.length, 80000);
    assert.equal(live, false);
    return w.at(-1) > 0;
  }));
  assert.equal(windows, 2);
  assert.throws(() => fileOverlap(x, () => 1), /boolean/);
  assert.equal(fileOverlap(zeros(0), () => true), false);
});

test('streaming requires six simultaneous frames in the recent half', () => {
  const frames = Array.from({length: 20}, () => [0.6, 0.1]);
  const detect = segmentationDetector(() => frames);
  for (let i=0; i<15; ++i) frames[i][1] = 0.9;
  assert.equal(detect(zeros(24000), true), false);
  assert.equal(detect(zeros(80000), false), true);
  frames[15][1] = 0.8;
  assert.equal(detect(zeros(24000), true), true);
});

function replay(size) {
  const x = Float32Array.from({ length: 59000 }, (_,i) => i+1);
  let t = 8000;
  const mix = new AdaptiveMix((samples, live) => {
    t += 4000;
    assert.equal(live, true);
    assert.equal(samples.at(-1), t);
    assert.equal(samples[0], Math.max(0, t-23999));
    return t === 12000 || t >= 32000;
  },16000,240);
  const out = zeros(x.length);
  for (let i=0; i<x.length; i+=size) {
    const chunk = x.subarray(i,i+size);
    const start = mix.observe(chunk);
    out.set(mix.mix(start, zeros(chunk.length), zeros(chunk.length).fill(1)),i);
  }
  assert.equal(mix.switchAt,36480);
  assert.equal(out[36479],0.5);
  assert.equal(out[38479],0.75);
  assert.equal(out[40479],1);
  return out;
}

test('streaming is independent of chunk sizes including across history wrap', () => {
  assert.deepEqual(replay(59000),replay(107));
  assert.deepEqual(replay(240),replay(1600));
});

test('worker Promise does not block or carry stale decisions forward', async () => {
  let complete;
  let calls = 0;
  const mix = new AdaptiveMix(() => {
    calls++;
    return new Promise(resolve => { complete=resolve; });
  },16000,240);
  mix.observe(zeros(16000));
  assert.equal(calls,1);
  complete(true);
  await Promise.resolve();
  mix.observe(zeros(4000));
  complete(true);
  await Promise.resolve();
  mix.observe(zeros(4000));
  assert.equal(mix.switchAt,null);
  complete(true);
  await Promise.resolve();
  mix.observe(zeros(240));
  assert.equal(mix.switchAt,24480);
});

test('configuration is opt-in and limited to 16 kHz', () => {
  assert.equal(new ProcessorConfig(16000,240).overlapDetector,null);
  assert.throws(() => new AdaptiveMix(() => true,8000,120),/16 kHz/);
  assert.equal(typeof Processor.prototype.enhance,'function');
});

test('async file detector supports the final window and rejects invalid output', async () => {
  const { fileOverlapAsync } = require('../src/adaptive');
  const x = zeros(80001);
  x[80000] = 1;
  assert.equal(await fileOverlapAsync(x, async w => w.at(-1) > 0), true);
  await assert.rejects(fileOverlapAsync(x, async () => 1), /boolean/);
  assert.throws(() => fileOverlap(x, async () => true), /enhanceAsync/);
});
