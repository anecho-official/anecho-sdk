'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { spawnSync } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { readWav, writeWav } = require('../src/wav');

const cli = path.resolve(__dirname, '../src/cli.js');
function run(args, env = {}) {
  const result = spawnSync(process.execPath, [cli, ...args], {
    encoding: 'utf8',
    env: { ...process.env, ANECHO_LICENSE: '', ANECHO_API_KEY: '', ...env },
  });
  assert.ifError(result.error);
  return result;
}

test('help explains automatic licensing', () => {
  const result = run(['--help']);
  assert.equal(result.status, 0);
  assert.match(result.stdout, /ANECHO_API_KEY.*process and mic/);
});

test('missing credentials and missing model give actionable instructions', () => {
  const args = ['process', 'missing.anecho', __filename, 'out.wav'];
  const missingKey = run(args);
  assert.equal(missingKey.status, 1);
  assert.match(missingKey.stderr, /ANECHO_API_KEY/);
  const missingModel = run(args, { ANECHO_API_KEY: 'example' });
  assert.equal(missingModel.status, 1);
  assert.match(missingModel.stderr, /anecho fetch/);
});

// Opt in with ANECHO_TEST_MODEL and a test key. No model or secret in fixtures.
const model = process.env.ANECHO_TEST_MODEL;
const key = process.env.ANECHO_API_KEY;
test('API key alone processes the tail and bypass preserves the whole WAV', {
  skip: !model || !key,
}, (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'anecho-test-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const input = path.join(dir, 'input.wav');
  const output = path.join(dir, 'output.wav');
  const env = { HOME: dir, ANECHO_API_KEY: key };
  const args = ['process', model, input, output];
  // Dry mix makes the expected last sample deterministic, even on a hop boundary.
  writeWav(input, new Float32Array(960).fill(0.25), 16000);
  const processed = run([...args, '--level', '0'], env);
  assert.equal(processed.status, 0, processed.stderr);
  const { samples } = readWav(output);
  assert.equal(samples.length, 960);
  assert.equal(samples.at(-1), 0.25);
  const bypass = run([...args, '--bypass'], env);
  assert.equal(bypass.status, 0, bypass.stderr);
  assert.deepEqual(fs.readFileSync(output), fs.readFileSync(input));
});
