'use strict';
// Optional local adapter for a trusted multi-label checkpoint. One worker per call.
// The Python environment needs anecho, torch and pyannote.audio.
const { spawn } = require('node:child_process');
const { createInterface } = require('node:readline');
const path = require('node:path');
const os = require('node:os');

async function overlapWorker({ checkpoint, device = 'cpu', python = 'python3' }) {
  if (os.endianness() !== 'LE') throw new Error('Expected little-endian PCM');
  if (!checkpoint || !path.isAbsolute(checkpoint)) {
    throw new TypeError('Provide an absolute path to a local segmentation checkpoint');
  }
  const env = { ...process.env };
  delete env.ANECHO_API_KEY;
  delete env.ANECHO_LICENSE;
  const child = spawn(python, [path.join(__dirname, 'overlap_worker.py'), checkpoint, device],
    { env, stdio: ['pipe', 'pipe', 'inherit'] });
  let active, error;
  const fail = err => {
    error = err;
    active?.reject(err);
    active = null;
    if (child.exitCode === null) child.kill();
  };
  child.on('error', fail);
  child.stdin.on('error', fail);
  child.on('exit', code => fail(new Error('Segmentation worker exited (' + code + ')')));
  const ready = new Promise((resolve, reject) => { active = { resolve, reject, init: true }; });
  createInterface({ input: child.stdout }).on('line', line => {
    if (!active || (active.init ? line !== 'ready' : !['0', '1'].includes(line))) {
      fail(new Error('Unexpected segmentation response'));
      return;
    }
    active.resolve(line === '1');
    active = null;
  });
  await ready;
  return {
    detect(samples, live) {
      if (error) throw error;
      if (active) throw new Error('Use one worker per call');
      const header = Buffer.alloc(5);
      header.writeUInt8(Number(live), 0);
      header.writeUInt32LE(samples.length, 1);
      const pcm = Buffer.from(samples.buffer, samples.byteOffset, samples.byteLength);
      return new Promise((resolve, reject) => {
        active = { resolve, reject };
        child.stdin.write(Buffer.concat([header, pcm]));
      });
    },
    close() { child.stdin.end(); },
  };
}

module.exports = { overlapWorker };
