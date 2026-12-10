# Quality

Every number on this page comes from a JSON file in `docs/artifacts/`. Host
paths in those files are replaced with `<bench>`, `<models>`, `<nix-store>`,
`<user-profile>` and `<host>`. Nothing else is changed.

## What was measured, and what was not

These runs used this provider's code, inside the combined `call_diarization`
module that preceded this repository. The host was the deployed Gufo 0.41.0
with local patches, on one AMD Radeon 8060S (Strix Halo, gfx1151). The
production configuration was:

- `microsoft/VibeVoice-ASR-HF` at `f22241c2`, original BF16 weights;
- context 73728;
- mean encoder noise and AOTriton attention, which are this extension's
  defaults;
- seed 0;
- the DFlash2 draft (`Ar4ikov/VibeVoice-ASR-DFlash2-Drafter` at `795e2a5d`).

This repository is a cut of that code. It drops the streaming model and its
session API, and it targets Gufo extension API 0.3.84 (gufo-org/gufo#1869
plus the input sample rate PR) instead of the patched 0.41.0. The offline
arithmetic is meant to be unchanged.

**This exact tree has not yet been run on a GPU.** It has been compiled and
its CPU tests run. Re-running the production check below against a build of
this repository is a pending release step (`docs/RELEASING.md`).

## Production check

Source: `artifacts/production-check.json`.

The production check ran three AMI fixtures through the deployed client
(call-diarize 2.0.0), its default English business-call prompt, and the
deployed llama-swap route to Gufo. Both components reported HIP execution on
the GPU (`execution_verified: true`, `cpu_fallback: false`), and the draft
was active.

| Run | DER (zero collar / ±250 ms) | cpWER | Notes |
|---|---|---|---|
| Overlap (ES2004a, 300 s) | 37.89% / 29.43% | 20.70% (147 / 710 words) | 2,596 tokens, 97 s |
| Whole (ES2004a, 1,049 s) | 28.61% / 18.30% | 20.58% (546 / 2,653) | 7,425 tokens, 444 s; one speakerless segment |
| Holdout IS1009a (600 s) | 31.40% / 21.24% | 25.59% (345 / 1,348) | 4,049 tokens, 178 s; one speakerless segment |

- The times are the HTTP request time for the whole recording.
- In the whole and holdout runs, the model labelled 5 speakers where the
  reference has 4.
- Each of those runs has one segment without a speaker:
  - whole, 477.79 to 480.41 s;
  - holdout, 238.40 to 242.96 s.

  Both segments read `[Unintelligible Speech]`. The client flags such output
  for review rather than publishing it as canonical.
- **tcpWER is not reported.** VibeVoice-ASR returns segment timestamps, not
  word timestamps. The scorer records "no native or forced-aligned word
  timestamps" and leaves tcpWER unscored.

Scoring details:

- **Reference:** AMI manual annotations 1.6.2, as a words-only RTTM over the
  whole-audio UEM.
- **Speaker mapping:** one speaker mapping per fixture, with overlap
  included.
- **Tools:** cpWER from meeteval 0.4.3; DER from pyannote.metrics 4.3.0.
- **Normalization:** text is lowercased and reduced to ASCII alphanumerics
  and internal apostrophes.

Each score records the SHA-256 of its scorer, reference and hypothesis.

## The results reproduce the pre-deployment qualification

Source: `artifacts/reproduction.json`.

For all three fixtures, the production responses equal the pre-deployment
qualification responses field for field: text, raw model text, segments,
generated token count and duration. The qualification ran with context 32768
and no draft. Its request times were 243 s, 676 s and 385 s, against 97 s,
444 s and 178 s with the draft.

## Draft exactness and speed

Source: `artifacts/dflash-parity.json`.

The draft proposes 8 tokens. The BF16 target verifies them with the
arithmetic of its own one-token step, so the output must not change.

The parity check ran the provider's component trace tool
(`tests/vibevoice/component_trace.cpp`) with and without the draft. It used
the same waveform and prompt, at context 73728 with AOTriton attention.

| Input | Tokens | Identical IDs | Decode, plain / drafted | Speed-up |
|---|---|---|---|---|
| 300 s (overlap, mean noise) | 2,596 | yes | 183.89 s / 89.65 s | 2.05× |
| 75 s (mean noise) | 609 | yes | 40.39 s / 14.63 s | 2.76× |
| 3 s (sampled noise) | 26 | yes | 2.27 s / 0.78 s | 2.90× |

- On the 300 s input, the draft cycles accepted 2,150 of the 2,596 tokens in
  445 cycles.
- At every length, verifying 1, 2, 4 or 8 rows at once gave rows bitwise
  equal to the one-row decode.
- On the 300 s input, the plain decoder's raw text equals the qualified HTTP
  response byte for byte.

## Ablations (overlap fixture, 300 s)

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

## Compared with NVIDIA Nemotron 3.5 Transcribe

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
accuracy claim. The 16 kHz recordings also cannot show what the 8–12 kHz band
adds, which the input sample rate PR now delivers to the 24 kHz encoders.
