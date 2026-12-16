# Anecho SDK

Primary-speaker isolation that runs in **your** process. 16 kHz, 15 ms of
algorithmic delay, real-time on one CPU core, no network in the audio path.

- **Node** (this repo root): pure JavaScript, zero dependencies, Node ≥ 18, CLI included
- **Python** (`python/`): numpy, torch and cryptography, Python ≥ 3.10
- The two runtimes execute the same model file and are cross-tested to −58 dB
  against each other

Audio processing stays on your machine. The optional Node detector passes PCM
windows to a local Python worker. Usage reports contain metering information
such as duration and model ID. They contain no audio.

## Quick start with a WAV file

Create a **Test** key in the [dashboard](https://app.anecho.ai/onboarding).
Keep the dashboard open. In a new project directory with Node.js 18+,
npm, Git and curl, run these lines in Bash or Zsh. At the prompt, paste
the full key and press Enter. The input stays hidden.

```bash
npm install github:anecho-official/anecho-sdk
printf 'Anecho API key: ' && read -rs ANECHO_API_KEY && export ANECHO_API_KEY && echo
```

In the same terminal, download the model and process a short café recording.

```bash
npx anecho fetch
curl -fsSL https://anecho.ai/audio/cafe-raw.wav -o in.wav
npx anecho process anecho_v8_2.anecho in.wav out.wav
```

Compare `in.wav` and `out.wav`. To try your own recording, replace `in.wav`
with a PCM WAV path. Keep the key and the downloaded model out of version control.

`fetch` prints the filename and checks the SHA-256 digest. If your default
version differs, use the filename it prints in every example below.
`process` and `mic` use the same API key to obtain a licence and report usage.
The first run needs internet access. Audio stays on your computer.

```bash
npx anecho fetch --list
npx anecho inspect anecho_v8_2.anecho
npx anecho process anecho_v8_2.anecho in.wav enhanced.wav --level 0.8 --gain 3
npx anecho process anecho_v8_2.anecho in.wav control.wav --bypass

# Optional on macOS with ffmpeg and microphone permission
npx anecho mic anecho_v8_2.anecho --seconds 10
```

If an older CLI reports `malformed license token`, update the SDK from GitHub.
Check that `ANECHO_API_KEY` is set in this shell and unset any stale
`ANECHO_LICENSE`. The latter accepts a signed token only.

## Node.js

Save as `example.mjs` and run `node example.mjs` from the same directory.
Replace the silent block with your own mono float32 audio at 16 kHz.

```js
import { Model, Processor, UsageReporter } from "@anecho-official/sdk";

const reporter = new UsageReporter(process.env.ANECHO_API_KEY);
const model = Model.fromFile("anecho_v8_2.anecho");
const proc = new Processor(model, await reporter.ensureLicense());
reporter.attach(proc);
reporter.start();
try {
  const block = new Float32Array(model.blockSize);
  const enhanced = proc.process(block);
  console.log(enhanced.length, "samples");
} finally {
  await reporter.stop();
}
```

## Python

With Python 3.10+ and `ANECHO_API_KEY` set in the same shell, install the
package and download the model if you skipped the Node.js steps.

```bash
pip install "git+https://github.com/anecho-official/anecho-sdk.git#subdirectory=python"
curl -fsS -H "Authorization: Bearer $ANECHO_API_KEY" -OJ https://app.anecho.ai/api/v1/models/default
```

```python
import os
import numpy as np
from anecho import Model, Processor, UsageReporter

reporter = UsageReporter(os.environ["ANECHO_API_KEY"])
model = Model.from_file("anecho_v8_2.anecho")
proc = Processor(model, reporter.ensure_license())
reporter.attach(proc)
reporter.start()
try:
    block = np.zeros(model.optimal_block_size(), dtype=np.float32)
    enhanced = proc.process(block)
    print(len(enhanced), "samples")
finally:
    reporter.stop()
```

## Adaptive Focus (experimental, 16 kHz mono)

Streaming already works with `process()`. To enable automatic mixing, provide a
local overlap detector in the processor configuration. Without a detector,
the usual fixed enhancement level and file path are unchanged. The SDK ships
no segmentation weights and downloads nothing for this option.

- **Calls** use `process(block)`. The first mix is half delay-aligned input,
  half output at the requested enhancement level. Beginning at 750 ms, the
  detector examines the last 1.5 s every 250 ms, with zeros for missing history.
  Two consecutive detections trigger a 250 ms fade to the requested level.
  That level holds until reset. Use a fresh processor per call and drain
  metering before reset. Overlap detection cannot identify a lone background
  speaker or decide when an agent should interrupt.
- **Files** use `enhance(pcm)`. Five-second windows cover the whole recording.
  If overlap occurs anywhere, Focus processes the entire file in its native
  blocks, with independent state. This preserves the streaming delay, so
  the first 240 samples are silence and the final 240 input samples fall
  outside the same-length result. Append silence first if the ending matters.
  Files without overlap pass through unchanged, with zero delay.
  For an independent, single-pass graph evaluation set `native_blocks=False`
  or `{nativeBlocks:false}`. Its timing and recognition results can differ.

The detector is an extra computation. For calls, use a background worker,
warm it before accepting audio, and measure callback times on your deployment
hardware. The model's 15 ms algorithmic delay excludes detector processing.
There is at most one outstanding detection per processor. Delayed jobs that
miss the next interval cannot trigger a switch. Use synchronous detection for
faster-than-real-time replay.

### Python

Use a trusted local multi-label segmentation checkpoint with independent
speaker probabilities at about 59 frames per second. Install `pyannote.audio`
in the application environment. Set `checkpoint_path` to an absolute path to a trusted local
segmentation model and `device` to `"cpu"`, `"mps"` or `"cuda"` as available.
This example replaces construction in the
Python quick start. Keep its licence and usage reporting lifecycle.

```python
from concurrent.futures import ThreadPoolExecutor
from pyannote.audio import Model as Segmentation
from anecho import ProcessorConfig
from anecho.adaptive import pyannote_detector

segmenter = Segmentation.from_pretrained(checkpoint_path).eval().to(device)
config = ProcessorConfig.optimal(model)
config.overlap_detector = pyannote_detector(segmenter)
with ThreadPoolExecutor(max_workers=1) as worker:
    config.detection_executor = worker
    proc = Processor(model, reporter.ensure_license(), config)
    reporter.attach(proc)
    reporter.start()
    try:
        for block in incoming_blocks:
            send_audio(proc.process(block))
    finally:
        reporter.detach(proc)
        reporter.stop()
```

For files, keep the same setup and replace the block loop with
`result = proc.enhance(pcm)`. A custom detector accepts a float32 PCM window
and a streaming boolean and returns a boolean. It must be safe to run on
the configured worker.

### Node.js

The optional [worker example](https://github.com/anecho-official/anecho-sdk/tree/main/examples)
uses a local Python subprocess with the Python SDK and pyannote.audio
installed. Only PCM windows and decisions cross the local pipe. The worker ships with
the Node package. Pass an absolute path to a trusted local checkpoint. Use one
worker per call. This example uses a GPU on Apple Silicon.

```js
const { Processor, ProcessorConfig } = require('@anecho-official/sdk');
const { overlapWorker } = require('@anecho-official/sdk/examples/overlap_worker.js');
const worker = await overlapWorker({ checkpoint, device: 'mps' });
try {
  const config = ProcessorConfig.optimal(model);
  config.overlapDetector = worker.detect;
  const proc = new Processor(model, await reporter.ensureLicense(), config);
  reporter.attach(proc);
  reporter.start();
  try {
    for await (const block of incomingBlocks) sendAudio(proc.process(block));
  } finally {
    reporter.detach(proc);
    await reporter.stop();
  }
} finally {
  worker.close();
}
```

Run the snippet inside an async CommonJS function. Set the worker option
`python` if the Python environment uses an executable other than `python3`. For a file, replace the block loop
with `const result = await proc.enhanceAsync(pcm)`. A synchronous detector
can also use `proc.enhance(pcm)`. A custom `overlapDetector(samples, live)`
receives a Float32Array and returns a boolean or a Promise of a boolean.
The exported `segmentationDetector(predict)` accepts a synchronous predictor
returning per-frame arrays of independent speaker probabilities.

## Model version

One container is currently issued from the dashboard: `v8_2` — what the live demo,
the agent and the [public benchmark](https://anecho.ai/benchmark) run. The SDK
loads whichever file you pass to `Model.fromFile` / `Model.from_file`.

## CPU: one core, on purpose

The Python runtime pins torch to a single thread. Measured on v8_2 (10-core Mac,
under load): the default thread pool runs at RTF ~0.43 with every core busy; one
thread runs at RTF ~0.18 — over twice as fast on a tenth of the CPU (tiny per-hop ops drown in pool
synchronisation). `ANECHO_TORCH_THREADS` overrides if your host knows better.
One stream ≈ one fifth of one core; plan capacity accordingly.

## Sample rates, explicitly

- **The engine is natively 16 kHz** — that is what the model computes at.
- **The SDK expects 16 kHz in and returns 16 kHz out.** It does not resample;
  feed it your rate and you get garbage, not an error. Resample at your edge
  (soxr/libsamplerate class, stateful across blocks for streaming).
- **The hosted API accepts and returns any rate** — 8 kHz telephony, 24, 44.1,
  48 kHz — via a stateful polyphase resampler on both directions (`?sr=` on the
  stream socket; file rate is read from the WAV header on /enhance).
- The voice-agent path speaks Gemini Live's contract: 16 kHz uplink, 24 kHz
  downlink.

## The streaming contract

- Feed float32 mono at the model's rate (`model.sampleRate` / `model.sample_rate`,
  16 000 Hz). `process()` returns exactly as many samples as you fed.
- The first `model.audioDelay` / `model.audio_delay()` samples of output are the
  algorithmic delay and come back as silence — exactly as the delay says.
- The natural block is one hop: `model.blockSize` / `model.optimal_block_size()`
  (240 samples = 15 ms). Any multiple of it works identically.
- Use complete hops for predictable latency. For a finite recording, pad
  with silence to drain the delay, then trim the leading delay and keep
  the original sample count. The CLI handles this for WAV files.
- One `Processor` = one stream. For a new stream call `getContext().reset()` or
  make a new instance.

## Runtime API

| | Node | Python |
|---|---|---|
| Load a model | `Model.fromFile(path)` | `Model.from_file(path)` |
| Model facts | `id`, `sampleRate`, `audioDelay`, `describe()` | `model_id`, `sample_rate`, `audio_delay()`, `describe()` |
| Create | `new Processor(model, licenseToken[, config])` | `Processor(model, license_token, config=None)` |
| Process | `proc.process(Float32Array) → Float32Array` | `proc.process(ndarray) → ndarray` |
| Metering | `proc.takeProcessedMs()` | `proc.take_processed_ms()` |
| Controls | `proc.getContext()` | `proc.get_context()` |

Live controls via the context — safe mid-stream, no reconnect:

```js
const ctx = proc.getContext();
ctx.setParameter(ProcessorParameter.EnhancementLevel, 0.8); // 0..1 dry/wet
ctx.setParameter(ProcessorParameter.VoiceGain, 3.0);        // dB on the enhanced path
ctx.setParameter(ProcessorParameter.Bypass, true);          // exact passthrough
```

## Licensing and usage reporting — one mechanism

`UsageReporter` is the heartbeat: it counts processed milliseconds from every
attached processor, reports them to your account on an interval, and receives a
fresh short-lived licence token in the same round trip.

File processing counts the original audio duration once per successful call to
`enhance()` or `enhanceAsync()`, including files Adaptive inspects and passes
through. Explicit file bypass, empty files and silence added by the CLI for
delay compensation do not add usage.

```js
const reporter = new UsageReporter(apiKey, {
  intervalMs: 300_000,          // report/refresh cadence
});
const token = await reporter.ensureLicense();  // cached when fresh, network when not
reporter.attach(proc);
reporter.start();               // unref'd timer; never keeps your process alive
reporter.detach(proc);          // stream over: banks the tail milliseconds exactly
await reporter.stop();          // final flush on shutdown
```

- **Offline grace = token TTL** (72 h). A network outage shorter than that is
  invisible; the cache at `stateDir` covers restarts.
- Failed reports are retried with idempotency keys — minutes are neither lost
  nor double-billed.
- What leaves the process: durations (ms), model id, SDK name/version, random
  idempotency keys. Never audio, never text, never anything derived from the
  signal.

## Error handling

Both runtimes throw the same taxonomy:

| Error | Meaning |
|---|---|
| `ModelInvalidError` (py) / load throw (js) | file corrupt, tampered, or HMAC stripped |
| `LicenseFormatInvalidError` | token malformed or signature does not verify |
| `LicenseExpiredError` | token outside its validity window — refresh it |
| `ProcessingNotAllowedError` | wrong product or feature not licensed |
| `AudioConfigUnsupportedError` (py) / config throw (js) | rate/block mismatch with the model |

```python
from anecho import errors
try:
    proc = Processor(model, token)
except errors.LicenseExpiredError:
    proc = Processor(model, reporter.ensure_license())
```

## CLI

```
anecho fetch   [alias] [--list]
anecho process <model.anecho> <in.wav> <out.wav> [--level 0..1] [--gain dB] [--bypass]
anecho mic     <model.anecho> [--seconds N] [--device N] [--list] [--keep DIR]
anecho inspect <model.anecho>
```

Set `ANECHO_API_KEY` for `fetch`, `process` and `mic`. The CLI also accepts
`--key KEY`. If you supply a signed licence through `--license TOKEN` or
`ANECHO_LICENSE`, it takes precedence for processing and disables automatic
refresh. `inspect` and `mic --list` require no credentials.

## Voice agents — a working example

The engine's natural seat is the input path of a voice agent: the model hears the
room, the agent hears only the speaker. The block loop is the whole integration —
feed the same `proc.process(block)` output to your agent's audio uplink instead of
a file. A complete working instance (Gemini Live with the engine on its input,
filter toggleable mid-conversation) runs at
[anecho.ai/#agent](https://anecho.ai/#agent) — talk to it, flip the filter, and
hear what the model takes away.

The same integration as a runnable script:
[`examples/agent_gemini.py`](examples/agent_gemini.py) — your microphone,
Anecho on the uplink, Gemini Live (Vertex AI) answering out of your speakers.

### Run it

```bash
pip install google-genai sounddevice

export ANECHO_LICENSE=...                        # token from app.anecho.ai
export GOOGLE_CLOUD_PROJECT=your-project         # Vertex AI, aiplatform API enabled
export GOOGLE_CLOUD_LOCATION=us-central1         # optional; this is the default
export GOOGLE_APPLICATION_CREDENTIALS=sa.json    # service account, roles/aiplatform.user

python examples/agent_gemini.py                  # first arg: your .anecho model file
python examples/agent_gemini.py --no-filter      # A/B: the agent hears the raw mic
```

## Documentation

- Quickstart: https://anecho.ai/docs
- SDK reference: https://anecho.ai/docs/sdk
- Benchmark data (CC-BY-4.0): https://anecho.ai/benchmark.json
- Dashboard, keys and model files: https://app.anecho.ai

## License

Source-available, all rights reserved — see [LICENSE](LICENSE). Using the SDK
requires an active Anecho subscription; model files are licensed per customer
and may not be redistributed.
