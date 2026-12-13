#!/usr/bin/env node
'use strict';
// anecho CLI: process a file, or record from the Mac microphone and play both back.
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { execFileSync, spawnSync } = require('child_process');
const os = require('os');
const { Model, Processor, ProcessorParameter, align } = require('./processor');
const { UsageReporter } = require('./telemetry');
const { readWav, writeWav } = require('./wav');

const USAGE = `anecho — voice-focus runtime

  anecho process <model.anecho> <in.wav> <out.wav> [options]
  anecho mic     <model.anecho> [--seconds 15] [--device N] [--list] [--keep DIR]
  anecho inspect <model.anecho>
  anecho fetch   [alias]       download your model file into the current directory
  anecho fetch   --list        show every model version your key can download

options
  --level 0.8     dry/wet, 0..1        --gain -6    dB on the enhanced path
  --key KEY       or env ANECHO_API_KEY   fetch, process and mic (automatic licensing)
  --license TOKEN or env ANECHO_LICENSE   use an existing token for process or mic
  --bypass        copy the input       --no-play    mic: do not play back

Get a key at https://app.anecho.ai/onboarding. Start with "anecho fetch".
fetch talks to https://app.anecho.ai (env ANECHO_API_BASE overrides), saves the
file under the server's name (anecho_<alias>.anecho) and verifies its sha256.
`;

const TAKES_VALUE = new Set(['--level', '--gain', '--seconds', '--device', '--keep', '--license', '--key']);

/** Split flags from positionals, so `mic --list` is not read as a model path. */
function parse(argv) {
  const f = { level: 1.0, gain: 0.0, bypass: false, seconds: 15, play: true,
              keep: null, device: null, list: false, args: [],
              // A licence travels either way; the env var keeps it out of shell history.
              license: process.env.ANECHO_LICENSE || '',
              key: process.env.ANECHO_API_KEY || '' };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (!a.startsWith('--')) { f.args.push(a); continue; }
    const v = TAKES_VALUE.has(a) ? argv[++i] : null;
    if (TAKES_VALUE.has(a) && v === undefined) throw new Error(`${a} needs a value`);
    if (a === '--level') f.level = Number(v);
    else if (a === '--gain') f.gain = Number(v);
    else if (a === '--seconds') f.seconds = Number(v);
    else if (a === '--device') f.device = Number(v);
    else if (a === '--keep') f.keep = v;
    else if (a === '--key') f.key = v;
    else if (a === '--license') f.license = v;
    else if (a === '--bypass') f.bypass = true;
    else if (a === '--no-play') f.play = false;
    else if (a === '--list') f.list = true;
    else throw new Error(`unknown option ${a}`);
  }
  return f;
}

function resample(x, from, to) {
  if (from === to) return x;
  const n = Math.round((x.length * to) / from);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const p = (i * (x.length - 1)) / Math.max(n - 1, 1);
    const j = Math.floor(p), frac = p - j;
    out[i] = x[j] * (1 - frac) + x[Math.min(j + 1, x.length - 1)] * frac;
  }
  return out;
}

function enhanceSignal(model, proc, samples, rate) {
  const sig = resample(samples, rate, model.sampleRate);
  const B = proc.config.blockSize;
  // Drain the delayed samples, even if the input ends exactly on a hop.
  const padded = new Float32Array(Math.ceil((sig.length + model.audioDelay) / B) * B);
  padded.set(sig);
  const chunks = [];
  for (let i = 0; i < padded.length; i += B) chunks.push(proc.process(padded.subarray(i, i + B)));
  const streamed = new Float32Array(chunks.length * B);
  chunks.forEach((c, k) => streamed.set(c, k * B));
  const aligned = align(streamed, model.audioDelay, sig.length);
  return resample(aligned, model.sampleRate, rate).subarray(0, samples.length);
}

const rms = (x) => 10 * Math.log10(x.reduce((a, v) => a + v * v, 0) / Math.max(x.length, 1) + 1e-12);

async function withProcessor(modelPath, f, run) {
  if (!f.license && !f.key) {
    throw new Error('Set ANECHO_API_KEY to your dashboard key (https://app.anecho.ai/onboarding) or provide ANECHO_LICENSE.');
  }
  if (!fs.existsSync(modelPath)) {
    throw new Error(`No model at ${modelPath}. Run "anecho fetch" and use the filename it prints.`);
  }
  const model = Model.fromFile(modelPath);
  let reporter, token = f.license;
  if (!token) {
    // Switching accounts or API hosts must never reuse another licence.
    const host = apiBase();
    const id = crypto.createHash('sha256').update(host).update(f.key).digest('hex');
    reporter = new UsageReporter(f.key, {
      endpoint: host + '/api/v1/license/refresh',
      stateDir: path.join(os.homedir(), '.anecho', 'cli', id),
    });
    try {
      token = await reporter.ensureLicense();
    } catch {
      throw new Error('Could not obtain a licence. Check ANECHO_API_KEY and your network connection.');
    }
  }
  const proc = new Processor(model, token);
  const ctx = proc.getContext();
  ctx.setParameter(ProcessorParameter.EnhancementLevel, f.level);
  ctx.setParameter(ProcessorParameter.VoiceGain, f.gain);
  reporter?.attach(proc);
  reporter?.start();
  try {
    await run(model, proc);
  } finally {
    await reporter?.stop();
  }
}

function cmdProcess(argv) {
  const f = parse(argv);
  const [modelPath, inPath, outPath] = f.args;
  if (!outPath) throw new Error(USAGE);
  if (!fs.existsSync(inPath)) {
    const dir = path.dirname(inPath) || '.';
    const wavs = fs.existsSync(dir) ? fs.readdirSync(dir).filter((f) => f.toLowerCase().endsWith('.wav')) : [];
    throw new Error(`no such file: ${inPath}` + (wavs.length ? `\n  WAVs there: ${wavs.slice(0, 8).join(', ')}` : ''));
  }
  return withProcessor(modelPath, f, (model, proc) => {
    const w = readWav(inPath);
    if (f.bypass) {
      // Preserve every sample, channel and WAV header without delay compensation.
      fs.copyFileSync(inPath, outPath);
      console.log(`written ${outPath} (bypass)`);
      return;
    }
    console.log(`${inPath}: ${(w.samples.length / w.rate).toFixed(1)} s, ${w.rate} Hz, ${w.channels} ch`);
    console.log(`model ${model.id} at ${model.sampleRate} Hz, delay ${model.audioDelay} samples ` +
                `(${Math.round((model.audioDelay * 1000) / model.sampleRate)} ms)`);
    const t0 = Date.now();
    const out = enhanceSignal(model, proc, w.samples, w.rate);
    const secs = w.samples.length / w.rate;
    console.log(`level: in ${rms(w.samples).toFixed(1)} dBFS -> out ${rms(out).toFixed(1)} dBFS ` +
                `(${(secs / ((Date.now() - t0) / 1000)).toFixed(1)}x real time)`);
    writeWav(outPath, out, w.rate, w.bits === 8 ? 8 : 16);
    console.log(`written ${outPath}`);
  });
}

function listDevices() {
  const r = spawnSync('ffmpeg', ['-hide_banner', '-f', 'avfoundation', '-list_devices', 'true', '-i', ''],
                      { encoding: 'utf8' });
  const out = [];
  let audio = false;
  for (const line of (r.stderr || '').split('\n')) {
    if (line.includes('audio devices')) { audio = true; continue; }
    if (audio && line.includes('] [')) {
      const idx = Number(line.split('] [')[1].split(']')[0]);
      const name = line.split('] ').pop().trim();
      if (!Number.isNaN(idx)) out.push([idx, name]);
    } else if (audio && line.includes('devices')) break;
  }
  return out;
}

function cmdMic(argv) {
  const f = parse(argv);
  const modelPath = f.args[0];
  const devices = listDevices();
  if (f.list || !modelPath) {
    console.log('audio inputs:');
    for (const [i, n] of devices) console.log(`  [${i}] ${n}`);
    return;
  }
  return withProcessor(modelPath, f, (model, proc) => recordAndPlay(f, devices, model, proc));
}

function recordAndPlay(f, devices, model, proc) {
  const prefer = ['микрофон', 'microphone', 'macbook', 'built-in'];
  const avoid = ['zoom', 'ndi', 'blackhole', 'loopback', 'virtual'];
  const device = f.device ?? (devices.find(([, n]) => prefer.some((k) => n.toLowerCase().includes(k)) &&
                              !avoid.some((k) => n.toLowerCase().includes(k))) || devices[0] || [0])[0];
  const dir = f.keep || fs.mkdtempSync(path.join(os.tmpdir(), 'anecho_mic_'));
  fs.mkdirSync(dir, { recursive: true });
  const raw = path.join(dir, 'recorded.wav'), enh = path.join(dir, 'enhanced.wav');

  console.log(`model ${model.id}  |  input [${device}] ${(devices.find(([i]) => i === device) || [, '?'])[1]}`);
  console.log(`recording ${f.seconds} s — speak now`);
  try {
    execFileSync('ffmpeg', ['-hide_banner', '-loglevel', 'error', '-f', 'avfoundation', '-i', `:${device}`,
                            '-t', String(f.seconds), '-ac', '1', '-ar', String(model.sampleRate),
                            '-c:a', 'pcm_s16le', '-y', raw]);
  } catch (e) {
    throw new Error('Microphone capture requires macOS, ffmpeg and microphone permission for your terminal.');
  }
  const w = readWav(raw);
  const out = f.bypass ? w.samples : enhanceSignal(model, proc, w.samples, w.rate);
  console.log(`level: recorded ${rms(w.samples).toFixed(1)} dBFS -> enhanced ${rms(out).toFixed(1)} dBFS`);
  if (f.bypass) fs.copyFileSync(raw, enh);
  else writeWav(enh, out, w.rate);
  if (f.play) {
    for (const [p, label] of [[raw, 'the recording'], [enh, 'the enhanced version']]) {
      console.log(`  playing ${label} …`);
      spawnSync('afplay', [p], { stdio: 'ignore' });
    }
  }
  console.log(`\nfiles: ${raw}\n       ${enh}`);
}

function cmdInspect(argv) {
  const model = Model.fromFile(parse(argv).args[0]);
  console.log(model.describe());
}

/* ── fetch: download a model file from the dashboard ─────────────────────────
 * GET /api/v1/models        — what this key may download (--list)
 * GET /api/v1/models/<alias> — the file itself; "default" is always valid.
 * The server names the file (Content-Disposition, anecho_<alias>.anecho) and
 * states its sha256 (X-Anecho-Sha256); we verify before trusting the bytes.
 * Node >= 18 global fetch, no dependencies. */

function apiBase() {
  return (process.env.ANECHO_API_BASE || 'https://app.anecho.ai').replace(/\/+$/, '');
}

async function apiGet(pathname, key) {
  const res = await fetch(apiBase() + pathname, { headers: {
    authorization: `Bearer ${key}`,
    // The edge bot-filters anonymous agents; identify as ourselves.
    'user-agent': `anecho-cli/${require('../package.json').version}`,
  } });
  if (!res.ok) {
    let msg = '';
    try { msg = (await res.json()).error || ''; } catch { /* not JSON */ }
    throw new Error(`${msg || 'request failed'} (HTTP ${res.status}, ${apiBase()})`);
  }
  return res;
}

async function cmdFetch(argv) {
  const f = parse(argv);
  if (!f.key) {
    console.error('no API key. Set ANECHO_API_KEY or pass --key <key> — keys live in your dashboard at https://app.anecho.ai');
    process.exit(1);
  }

  if (f.list) {
    const { models } = await (await apiGet('/api/v1/models', f.key)).json();
    const rows = [['ALIAS', 'DEFAULT', 'BYTES', 'SHA256'],
      ...models.map((m) => [m.alias, m.default ? 'yes' : '', String(m.bytes), m.sha256.slice(0, 12) + '…'])];
    const w = rows[0].map((_, c) => Math.max(...rows.map((r) => r[c].length)));
    for (const r of rows) console.log(r.map((cell, c) => cell.padEnd(w[c])).join('  ').trimEnd());
    console.log('\nanecho fetch <alias> downloads one; plain `anecho fetch` takes the default.');
    return;
  }

  const alias = f.args[0] || 'default';
  const res = await apiGet(`/api/v1/models/${encodeURIComponent(alias)}`, f.key);
  const cd = /filename="?([^";]+)"?/i.exec(res.headers.get('content-disposition') || '');
  const name = path.basename(cd ? cd[1] : `anecho_${alias}.anecho`);
  const buf = Buffer.from(await res.arrayBuffer());
  const sha = crypto.createHash('sha256').update(buf).digest('hex');
  const dest = path.join(process.cwd(), name);
  fs.writeFileSync(dest, buf);

  const expected = (res.headers.get('x-anecho-sha256') || '').toLowerCase();
  if (expected && expected !== sha) {
    fs.unlinkSync(dest);
    console.error(`sha256 mismatch — server said ${expected}, file hashed to ${sha}. ${name} deleted; try again.`);
    process.exit(1);
  }
  console.log(`${name}  ${buf.length} bytes  sha256 ${sha}${expected ? '  (verified)' : ''}`);
}

async function main([cmd, ...rest]) {
  if (cmd === 'process') return cmdProcess(rest);
  if (cmd === 'mic') return cmdMic(rest);
  if (cmd === 'inspect') return cmdInspect(rest);
  if (cmd === 'fetch') return cmdFetch(rest);
  if (cmd && cmd !== '--help' && cmd !== '-h') throw new Error(USAGE);
  console.log(USAGE);
}

main(process.argv.slice(2)).catch((error) => {
  console.error(error.message || String(error));
  process.exitCode = 1;
});
