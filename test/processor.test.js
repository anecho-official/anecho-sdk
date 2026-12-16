'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { generateKeyPairSync, sign } = require('node:crypto');
const { Model, Processor, ProcessorConfig, ProcessorParameter } = require('../src');
const { enhanceSignal } = require('../src/cli');

// A real analysis/synthesis graph without proprietary weights.
const model = new Model({}, new Map(), {
  inputs: ['wav'], outputs: { wav: 'out' },
  numerics: { stft: { n_fft: 480, hop: 240, center: false } },
  nodes: [
    { name: 'analysis', op: 'stft', inputs: ['wav'], outputs: ['spec'], attrs: {} },
    { name: 'synthesis', op: 'istft', inputs: ['spec', 'wav'], outputs: ['out'], attrs: {} },
  ],
});
function processor(detector = null) {
  const config = ProcessorConfig.optimal(model);
  config.overlapDetector = detector;
  return new Processor(model, '', config, { verifyKey: Buffer.alloc(0) });
}

test('verified licence claims survive construction, tampering is rejected', () => {
  const { publicKey, privateKey } = generateKeyPairSync('ed25519');
  const verifyKey = Buffer.from(publicKey.export({ format: 'jwk' }).x, 'base64url');
  const claims = { alg: 'ed25519', product: 'test', licensee: 'fixture',
    features: ['enhance'], expires: Date.now() / 1000 + 60 };
  const payload = Buffer.from(JSON.stringify(claims));
  const signature = sign(null, payload, privateKey).toString('base64url');
  const open = data => new Processor(model, data.toString('base64url') + '.' + signature,
    null, { verifyKey, product: 'test' });
  assert.deepEqual(open(payload).claims, claims);
  assert.throws(() => open(Buffer.from(JSON.stringify({ ...claims, licensee: 'changed' }))), /signature/);
});

test('one-shot enhancement preserves short audio inside the complete analysis window', () => {
  const p = processor();
  for (const n of [0, 1, 160, 240, 479, 480, 481, 719]) {
    const x = Float32Array.from({ length: n }, (_, i) => 0.3 * Math.cos(i * 0.1));
    const y = p.enhance(x);
    assert.equal(y.length, n);
    assert.ok(y.every((v, i) => Math.abs(v - x[i]) < 1e-5));
    assert.equal(p.takeProcessedMs(), Math.round(n / 16));
  }
});

test('file and stream durations accumulate exactly once, including async routing', async () => {
  for (const detector of [null, () => false, () => true]) {
    const p = processor(detector);
    p.process(new Float32Array(240));
    p.enhance(new Float32Array(21600));
    await p.enhanceAsync(new Float32Array(241));
    assert.equal(p.takeProcessedMs(), 1380);
    assert.equal(p.takeProcessedMs(), 0);
  }
  const p = processor(async () => { throw new Error('detection failed'); });
  await assert.rejects(p.enhanceAsync(new Float32Array(480)), /detection failed/);
  assert.equal(p.takeProcessedMs(), 0);
});

test('CLI drains the tail without reporting alignment or delay padding', () => {
  for (const [n, rate] of [[0, 16000], [5760, 16000], [5808, 16000], [17280, 48000]]) {
    const p = processor();
    p.getContext().setParameter(ProcessorParameter.EnhancementLevel, 0);
    const y = enhanceSignal(model, p, new Float32Array(n).fill(0.25), rate);
    assert.equal(y.length, n);
    if (n) assert.equal(y.at(-1), 0.25);
    assert.equal(p.takeProcessedMs(), Math.round(n * 1000 / rate));
  }
});

test('explicit file bypass skips analysis and usage', async () => {
  const p = processor(() => assert.fail('unexpected detection'));
  p.getContext().setParameter(ProcessorParameter.Bypass, true);
  const x = new Float32Array(960).fill(0.25);
  assert.deepEqual(p.enhance(x), x);
  assert.deepEqual(await p.enhanceAsync(x), x);
  assert.equal(p.takeProcessedMs(), 0);
});
