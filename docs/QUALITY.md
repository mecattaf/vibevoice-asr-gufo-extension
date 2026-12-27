# Quality

Every number on this page comes from a JSON file in `docs/artifacts/`. Host
paths in those files are replaced with `<bench>`, `<models>`, `<nix-store>`,
`<user-profile>` and `<host>`. Nothing else is changed.

## Three models

This extension serves three models. Everything below this section was
measured on VibeVoice-ASR (`vibevoice-asr`) with extension 0.1.x. Results for
the other two, and for 0.2.0, are not in yet: every `TODO-RESULTS` below is
an empty slot, not a number.

| Model | Architecture | Weights | Accuracy | Speed and memory |
|---|---|---|---|---|
| `vibevoice-asr` | Qwen2.5 decoder, two causal audio encoders | `microsoft/VibeVoice-ASR-HF` `f22241c2`, BF16 | below (0.1.2) | TODO-RESULTS |
| `dots-scribe-mini` | Qwen3-ASR-1.7B | `dots-studio/dots.scribe-mini` `425a4694`, BF16 | TODO-RESULTS | TODO-RESULTS |
| `dots-scribe` | Qwen3-Omni-MoE thinker, audio and text only | `dots-studio/dots.scribe` `da006c31`, BF16 | TODO-RESULTS | TODO-RESULTS |

Host and Gufo for the 0.2.0 runs: Gufo v0.45.0 (`3b440f2445c2901626220821dc0f0ebb7b6a52c1`,
extension API 0.3.138), one AMD Radeon 8060S (Strix Halo, gfx1151). The
manifest declares extension API `>= 0.3.110` only, with no upper bound, and the
sources include no experimental or family header and link no
`gufo::qwen_family`.

### Benchmarks (0.2.0)

Source: `docs/<model>/benchmarks.json`, measured with Gufo's `model-bench` from
the `bench.json` beside it. Counts: 3 timed requests after 1 warm-up for the
single-request suite, 1 timed burst after 1 warm-up at each of 1, 2, 4 and 8
concurrent requests, and 1 cold load for the loading suite. The clip is the 10 s
English fixture of Gufo's tests. With one sample the standard deviation is not
reported.

| Model | Cold load | Request, 10 s clip | Real-time speed | Peak device memory |
|---|---|---|---|---|
| `vibevoice-asr` (with draft) | TODO-RESULTS | TODO-RESULTS | TODO-RESULTS | TODO-RESULTS |
| `dots-scribe-mini` | TODO-RESULTS | TODO-RESULTS | TODO-RESULTS | TODO-RESULTS |
| `dots-scribe` | TODO-RESULTS | TODO-RESULTS | TODO-RESULTS | TODO-RESULTS |

### dots models: transcription and diarization (0.2.0)

Fixtures, scorers and scoring rules are those of the sections below.

| Model | DER (zero / ±250 ms) | cpWER | Whole-recording time |
|---|---|---|---|
| `dots-scribe-mini` (ES2004a, 1,049 s) | TODO-RESULTS | TODO-RESULTS | TODO-RESULTS |
| `dots-scribe` (ES2004a, 1,049 s) | TODO-RESULTS | TODO-RESULTS | TODO-RESULTS |

## What was measured, and with which version

| Results | Code | Gufo |
|---|---|---|
| [0.1.2 on the GPU](#012-on-the-gpu) and the 0.1.2 row of [Draft exactness and speed](#draft-exactness-and-speed) | this repository's 0.1.2 source | gufo-org/gufo main at `e7b6c36e`, extension API 0.3.110 |
| Everything labelled "before 0.1.0" | the same provider inside the combined `call_diarization` module that preceded this repository | 0.41.0 with local patches |

0.1.0 and 0.1.1 were compiled and CPU-tested, never run on a GPU.

All runs used one AMD Radeon 8060S (Strix Halo, gfx1151) and, unless a table
says otherwise, the production configuration:

- `microsoft/VibeVoice-ASR-HF` at `f22241c2`, original BF16 weights;
- context 73728;
- mean encoder noise and AOTriton attention, which are this extension's
  defaults;
- seed 0;
- the DFlash2 draft (`Ar4ikov/VibeVoice-ASR-DFlash2-Drafter` at `795e2a5d`).

## 0.1.2 on the GPU

Source: `artifacts/release-gpu-check.json`.

The module was installed from this repository with `gufo extension install`
and served by the pinned Gufo on a private loopback port. Three AMI fixtures
were sent with the post-call client's request: its default English
business-call prompt, `verbose_json` and its own `max_tokens`.

| Run | DER (zero collar / ±250 ms) | cpWER | Output tokens | Request time |
|---|---|---|---|---|
| Overlap (ES2004a, 300 s) | 37.89% / 29.43% | 20.70% (147 / 710 words) | 2,596 | 86 s |
| Whole (ES2004a, 1,049 s) | 28.61% / 18.30% | 20.58% (546 / 2,653) | 7,425 | 446 s |
| Holdout IS1009a (600 s) | 31.40% / 21.24% | 25.59% (345 / 1,348) | 4,049 | 180 s |

- **GPU execution.** Both encoders and the decoder report
  `execution_verified: true` and `cpu_fallback: false`.
- **Same output as before.** Text, raw model text, segments, token counts and
  scores equal the production check below, field for field. Only the
  provenance string, which names the module, and the new segment `id`
  differ.
- **Without `max_tokens`.** The whole recording gives the same response as
  with it. The overlap crop streamed without it ends in a
  `transcript.text.done` event equal to the buffered response.
- **Speakers.** The model labels four speakers in each recording, as the
  reference does. The scorer counts five streams for the whole recording and
  the holdout, because it puts speech without a speaker label in a stream of
  its own.
- **Segments without a speaker.** Events such as `[Human Sounds]` and
  `[Music]` have none: 12 of 72 segments in the overlap crop, 25 of 177 in the
  whole recording and 11 of 100 in the holdout. One `[Unintelligible Speech]`
  segment has none either in the whole recording (477.79 to 480.41 s) and in
  the holdout (238.40 to 242.96 s). The post-call client flags those two
  responses for review.
- **Request shapes**, on clips of 30 s: `json`, `text`, `verbose_json`, a
  budget that cuts the output, two requests at once, a cancelled request, a
  48 kHz stereo file, and a committed realtime buffer.
- **`gufo transcribe`** completes a 30 s clip with no options, at its default
  context of 1024, and a 75 s clip with `--context 2048`.
- **Audio rate.** In a diagnostic build that logs its input, every upload and
  the realtime buffer arrived as 24 kHz mono float32 WAV.

Scoring details:

- **Reference:** AMI manual annotations 1.6.2, as a words-only RTTM over the
  whole-audio UEM.
- **Speaker mapping:** one speaker mapping per fixture, with overlap
  included.
- **Tools:** cpWER from meeteval 0.4.3; DER from pyannote.metrics 4.3.0.
- **Normalization:** text is lowercased and reduced to ASCII alphanumerics
  and internal apostrophes.
- **tcpWER is not reported.** VibeVoice-ASR returns segment timestamps, not
  word timestamps.

Each score records the SHA-256 of its scorer, reference and hypothesis. The
production check below was scored the same way.

## Production check (before 0.1.0)

Source: `artifacts/production-check.json`.

The production check ran the same three fixtures through the deployed client
(call-diarize 2.0.0) and the deployed llama-swap route to Gufo. Both
components reported HIP execution on the GPU (`execution_verified: true`,
`cpu_fallback: false`), and the draft was active.

| Run | DER (zero collar / ±250 ms) | cpWER | Notes |
|---|---|---|---|
| Overlap (ES2004a, 300 s) | 37.89% / 29.43% | 20.70% (147 / 710 words) | 2,596 tokens, 97 s |
| Whole (ES2004a, 1,049 s) | 28.61% / 18.30% | 20.58% (546 / 2,653) | 7,425 tokens, 444 s |
| Holdout IS1009a (600 s) | 31.40% / 21.24% | 25.59% (345 / 1,348) | 4,049 tokens, 178 s |

The times are the HTTP request time for the whole recording.

## Plain and drafted responses are equal (before 0.1.0)

Source: `artifacts/reproduction.json`.

For all three fixtures, the responses of the production check equal those of
an earlier qualification field for field: text, raw model text, segments,
generated token count and duration. That qualification ran with context 32768
and no draft. Its request times were 243 s, 676 s and 385 s, against 97 s,
444 s and 178 s with the draft.

## Draft exactness and speed

Sources: `artifacts/release-gpu-check.json` (0.1.2) and
`artifacts/dflash-parity.json` (before 0.1.0).

The draft proposes 8 tokens. The BF16 target verifies them with the
arithmetic of its own one-token step, so the output must not change.

The parity check ran the provider's component trace tool
(`tests/vibevoice/component_trace.cpp`) with and without the draft. It used
the same waveform and prompt, at context 73728 with AOTriton attention.

| Version | Input | Tokens | Identical IDs | Decode, plain / drafted | Speed-up |
|---|---|---|---|---|---|
| 0.1.2 | 300 s (overlap, mean noise) | 2,596 | yes | 194.21 s / 77.78 s | 2.50× |
| before 0.1.0 | 300 s (overlap, mean noise) | 2,596 | yes | 183.89 s / 89.65 s | 2.05× |
| before 0.1.0 | 75 s (mean noise) | 609 | yes | 40.39 s / 14.63 s | 2.76× |
| before 0.1.0 | 3 s (sampled noise) | 26 | yes | 2.27 s / 0.78 s | 2.90× |

- On the 300 s input, the draft cycles accepted 2,150 of the 2,596 tokens in
  445 cycles, and the token IDs of both versions are the same.
- In every row, verifying 1, 2, 4 or 8 rows at once gave rows bitwise equal to
  the one-row decode.
- On the 300 s input, the plain decoder's raw text equals the HTTP response
  byte for byte.

## Ablations (overlap fixture, 300 s, before 0.1.0)

Source: `artifacts/ablations.json`.

| Configuration | DER (zero / ±250 ms) | cpWER |
|---|---|---|
| Native, mean noise (default; same as production) | 37.89% / 29.43% | 20.70% |
| Native, sampled noise, seed 0 | 37.71% / 29.44% | 21.27% |
| Original Transformers, mean noise, SDPA attention | 37.51% / 29.42% | 21.41% |

- Both native rows used context 73728 and the draft.
- The Transformers row is Hugging Face Transformers 5.28.0.dev0
  `VibeVoiceAsrForConditionalGeneration` on the same checkpoint. It used the
  exact waveform the native HTTP path received.
- Two more Transformers controls appear in the artifact but are not scored:
  sampled noise with SDPA (complete, not scored) and eager attention (did not
  complete).

The differences between rows are a fraction of a point. Mean noise is the
default because it is deterministic and matches the official encoder mean.
On this one fixture it is not better or worse than the original
implementation by any margin that matters.

## Compared with NVIDIA Nemotron 3.5 Transcribe (before 0.1.0)

Source: `artifacts/comparison-nemotron.json`, copied from the `call_diarization`
extension's production check (mecattaf/call-diarization-gufo-extension). It
used the same whole ES2004a fixture, client, prompt and scorer.

| Model | DER (zero / ±250 ms) | cpWER | tcpWER | Time |
|---|---|---|---|---|
| nemotron-transcribe | 21.47% / 13.74% | 11.08% | 13.80% | 78 s |
| vibevoice-asr (this extension) | 28.61% / 18.30% | 20.58% | not scored | 444 s |

On this meeting, Nemotron is more accurate and about 5.7× faster, and it gives
word timestamps. VibeVoice-ASR's advantages are an MIT model licence (against
OpenMDW-1.1) and original BF16 weights (against an IQ4_NL GGUF).

## Fixtures and scope

The fixtures come from two AMI Meeting Corpus meetings (CC BY 4.0), as 16 kHz
audio:

- the 1,049 s ES2004a recording;
- a 300 s crop of ES2004a with overlapping speech;
- 600 s of IS1009a, which was held out while the implementation was being
  developed.

This is two meetings in one domain and one language. It is not a general
accuracy claim. Gufo delivers audio to this provider at 24 kHz, but 16 kHz
recordings cannot show what the band above 8 kHz adds.
