'use strict';
// The same API shape as the Python SDK: Model / ProcessorConfig / Processor, with a
// context for delay, parameters and reset. Streaming is exact — every stateful node
// carries its own history — so block-wise output equals one-shot, which the tests
// assert against the Python runtime rather than assume.
const { AdaptiveMix, fileOverlap, fileOverlapAsync } = require('./adaptive');
const { readModel } = require('./container');
const { Executor, State } = require('./executor');
const { verifyLicense } = require('./license');

// Set at build time, exactly like the Python runtime's VERIFY_KEY: empty disables
// enforcement (dev), a 32-byte ed25519 public key requires a valid token. The key is
// public — embedding it gives an attacker nothing to sign with.
const PRODUCT = 'anecho-openspace';
const VERIFY_KEY = Buffer.from('ab05f6c1aaabe66c7527c9a24b90c861450e6cfe95467e46adb0b36be4731b3f', 'hex');

const ProcessorParameter = Object.freeze({
  Bypass: 'bypass',
  EnhancementLevel: 'enhancement_level',
  VoiceGain: 'voice_gain',
});

class Model {
  constructor(header, tensors, graph) {
    this.header = header; this.tensors = tensors; this.graph = graph;
    this.config = header.config || {};
  }

  static fromFile(path, { secret = null } = {}) {
    const { header, tensors, graph } = readModel(path, { secret, requireGraph: true });
    return new Model(header, tensors, graph);
  }

  get id() { return this.header.model_id || 'anecho'; }
  get sampleRate() { return this.config.sr || 16000; }
  get nFft() { return this.graph.numerics.stft.n_fft; }
  get hop() { return this.graph.numerics.stft.hop; }
  get blockSize() { return this.hop; }

  /** Frames of future context the graph needs; 0 means streaming is exact. */
  get lookahead() {
    const axes = this.graph.numerics.conv_kernel_axes || ['time', 'freq'];
    const ti = axes.indexOf('time') >= 0 ? axes.indexOf('time') : 1;
    let total = 0;
    for (const n of this.graph.nodes) {
      if ((n.op !== 'conv1d' && n.op !== 'conv2d') || n.attrs.causal) continue;
      const pad = n.attrs.padding ?? 0;
      total += Array.isArray(pad) ? (pad[ti] ?? 0) : pad;
    }
    return total;
  }

  /** Output delay in samples, derived from the graph rather than asserted. */
  get audioDelay() {
    // A centred STFT contributes half a window: frame t is centred on sample
    // t*hop, so reconstructing it needs n_fft/2 samples from beyond it.
    const center = this.graph.numerics.stft.center ? this.nFft >> 1 : 0;
    return this.nFft - this.hop + this.lookahead * this.hop + center;
  }

  describe() {
    const lines = [`${this.id} [${this.header.format}]`,
      `  tensors ${this.tensors.size}, nodes ${this.graph.nodes.length}`,
      `  delay ${this.audioDelay} samples, block ${this.blockSize}, ${this.sampleRate} Hz`];
    for (const n of this.graph.nodes) lines.push(`    ${n.name.padEnd(16)} ${n.op}`);
    return lines.join('\n');
  }
}

class ProcessorConfig {
  constructor(sampleRate, blockSize, variableBlockSize = false, overlapDetector = null) {
    this.sampleRate = sampleRate; this.blockSize = blockSize;
    this.variableBlockSize = variableBlockSize;
    this.overlapDetector = overlapDetector;
  }
  static optimal(model) { return new ProcessorConfig(model.sampleRate, model.blockSize); }
}

class ProcessorContext {
  constructor(p) { this._p = p; }
  getAudioDelay() { return this._p.model.audioDelay; }
  reset() { this._p._reset(); }
  setParameter(name, value) { this._p._setParameter(name, value); }
  getParameter(name) { return this._p._params[name]; }
  parameters() { return { ...this._p._params }; }
}

class Processor {
  constructor(model, licenseKey = '', config = null,
              { verifyKey = null, product = PRODUCT } = {}) {
    this.model = model;
    const vk = verifyKey !== null ? verifyKey : VERIFY_KEY;
    this.claims = vk.length ? verifyLicense(licenseKey, vk, product, 'enhance')
                            : { dev: true };
    this.config = config || ProcessorConfig.optimal(model);
    if (this.config.sampleRate !== model.sampleRate) {
      throw new Error(`model is ${model.sampleRate} Hz, got ${this.config.sampleRate}`);
    }
    if (!this.config.variableBlockSize && this.config.blockSize % model.hop !== 0) {
      throw new Error(`block size ${this.config.blockSize} is not a multiple of the ` +
                      `${model.hop}-sample hop`);
    }
    this._ex = new Executor(model.graph, model.tensors);
    this._params = { bypass: false, enhancement_level: 1.0, voice_gain: 0.0 };
    this._reset();
  }

  getContext() { return new ProcessorContext(this); }
  initialize(config) { if (config) this.config = config; this._reset(); }
  terminateSession() { this._reset(); }

  _reset() {
    this._state = new State();
    this._pending = new Float32Array(0);
    // Metering counter — drained by telemetry.UsageReporter.
    this._processedSamples = 0;
    const delay = this.model.audioDelay;
    // Both paths start primed with the delay, so after N input samples exactly N are
    // available on each and the output never depends on the block size.
    this._out = new Float32Array(delay);
    this._dry = new Float32Array(delay);
    this._adaptive = this.config.overlapDetector == null ? null :
      new AdaptiveMix(this.config.overlapDetector, this.model.sampleRate, delay);
  }

  _setParameter(name, value) {
    if (!(name in this._params)) throw new Error(`unknown parameter '${name}'`);
    if (name === ProcessorParameter.EnhancementLevel && (value < 0 || value > 1)) {
      throw new Error('EnhancementLevel must be in [0, 1]');
    }
    this._params[name] = name === ProcessorParameter.Bypass ? Boolean(value) : Number(value);
  }

  /** Milliseconds processed since the last call, and reset the counter. */
  takeProcessedMs() {
    const n = this._processedSamples;
    this._processedSamples = 0;
    return Math.round((n * 1000) / this.config.sampleRate);
  }

  /** Enhance one block; returns the same number of samples. */
  process(block) {
    return this._processWithPadding(block, 0);
  }

  // CLI alignment and delay compensation require silence, not extra usage.
  _processWithPadding(block, padding) {
    const x = padding ? new Float32Array(block.length + padding) : Float32Array.from(block);
    if (padding) x.set(block);
    this._processedSamples += x.length - padding;
    if (this._params.bypass) return x;

    const start = this._adaptive?.observe(x);
    const merged = new Float32Array(this._pending.length + x.length);
    merged.set(this._pending); merged.set(x, this._pending.length);
    const hop = this.model.hop;
    const n = Math.floor(merged.length / hop) * hop;
    this._pending = merged.subarray(n).slice();
    if (n > 0) {
      const chunk = merged.subarray(0, n);
      const y = this._ex.run({ wav: { d: chunk, s: [1, n] } }, this._state).wav;
      const grown = new Float32Array(this._out.length + y.d.length);
      grown.set(this._out); grown.set(y.d, this._out.length);
      this._out = grown;
    }

    const dry = new Float32Array(this._dry.length + x.length);
    dry.set(this._dry); dry.set(x, this._dry.length);
    this._dry = dry;

    const want = x.length;
    if (this._out.length < want) {
      const padded = new Float32Array(want);
      padded.set(this._out);
      this._out = padded;
    }
    const wet = this._out.subarray(0, want);
    this._out = this._out.subarray(want).slice();
    const dryOut = this._dry.subarray(0, want);
    this._dry = this._dry.subarray(want).slice();

    const gain = Math.pow(10, this._params.voice_gain / 20);
    const level = this._params.enhancement_level;
    const out = new Float32Array(want);
    for (let i = 0; i < want; i++) out[i] = level * gain * wet[i] + (1 - level) * dryOut[i];
    return this._adaptive ? this._adaptive.mix(start, dryOut, out) : out;
  }

  /** Use a local async detector to choose the file route before processing. */
  async enhanceAsync(signal, { nativeBlocks = !!this._adaptive } = {}) {
    if (!this._adaptive) return this.enhance(signal, { nativeBlocks });
    const x = Float32Array.from(signal);
    if (!x.length || this._params.bypass) return x;
    const wet = await fileOverlapAsync(x, this._adaptive.detector);
    return this._finishFile(x, wet, nativeBlocks);
  }

  /** Offline, with a separate state from any live call. */
  enhance(signal, { nativeBlocks = !!this._adaptive } = {}) {
    if (nativeBlocks && !this._adaptive) throw new Error("nativeBlocks requires an overlapDetector");
    const x = Float32Array.from(signal);
    if (!x.length || this._params.bypass) return x;
    const wet = !this._adaptive || fileOverlap(x, this._adaptive.detector);
    return this._finishFile(x, wet, nativeBlocks);
  }

  _finishFile(x, wet, nativeBlocks) {
    const result = wet ? this._enhanceSelected(x, nativeBlocks) : x;
    // Count successful inputs once, including a detector's decision to pass through.
    this._processedSamples += x.length;
    return result;
  }

  _enhanceSelected(x, nativeBlocks) {
    const { hop, nFft } = this.model;
    if (nativeBlocks) {
      const local = Object.assign(Object.create(Processor.prototype), this);
      local.config = { ...this.config, overlapDetector: null };
      local._reset();
      const padded = new Float32Array(Math.ceil(x.length / hop) * hop);
      padded.set(x);
      const out = new Float32Array(padded.length);
      for (let i = 0; i < padded.length; i += hop) {
        out.set(local.process(padded.subarray(i, i + hop)), i);
      }
      return out.subarray(0, x.length);
    }
    // A single uncentred frame has no fully overlapped samples. Put a short
    // clip between complete windows, then discard both synthetic edges.
    const short = !this.model.graph.numerics.stft.center && x.length < nFft + hop;
    const offset = short ? nFft - hop : 0;
    let input = x;
    if (short || this._adaptive) {
      input = new Float32Array(offset + Math.ceil(x.length / hop) * hop + nFft - hop);
      input.set(x, offset);
    }
    const result = this._ex.run({ wav: { d: input, s: [1, input.length] } }).wav.d;
    const y = result.subarray(offset, offset + x.length);
    const gain = Math.pow(10, this._params.voice_gain / 20);
    const level = this._params.enhancement_level;
    const out = new Float32Array(y.length);
    for (let i = 0; i < y.length; i++) out[i] = level * gain * y[i] + (1 - level) * x[i];
    return out;
  }

  /** Like process, but also returns intermediate activations by node name. */
  processInspect(block, nodes = null) {
    const x = Float32Array.from(block);
    const res = this._ex.run({ wav: { d: x, s: [1, x.length] } }, this._state, true);
    const values = nodes ? new Map(nodes.filter((n) => res.values.has(n)).map((n) => [n, res.values.get(n)]))
                         : res.values;
    return { wav: res.wav, values };
  }
}

/** Shift the output back by the algorithmic delay and fade the wind-up in. */
function align(y, delay, length) {
  const out = new Float32Array(length);
  const avail = Math.max(0, Math.min(length, y.length - delay));
  out.set(y.subarray(delay, delay + avail));
  for (let i = 0; i < Math.min(delay, length); i++) out[i] *= i / delay;
  return out;
}

module.exports = { Model, Processor, ProcessorConfig, ProcessorContext, ProcessorParameter, align };
