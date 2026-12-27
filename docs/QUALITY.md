# Quality

The VibeVoice-ASR numbers on this page come from JSON files in
`docs/artifacts/`. Host paths in those files are replaced with `<bench>`,
`<models>`, `<nix-store>`, `<user-profile>` and `<host>`. Nothing else is
changed.

The 0.2.0 numbers for the dots models (the sections "Three models",
"Benchmarks (0.2.0)" and "dots models" below) are written in this file only.
The code was frozen before they were measured, and after a freeze only
Markdown, benchmark files and the manifest version may change, so no
artifact JSON was added for them. The receipts of those runs are kept outside
this repository.

## Three models

This extension serves three models. The sections from "What was measured, and
with which version" on were measured on VibeVoice-ASR (`vibevoice-asr`) with
extension 0.1.x. The dots models were measured with 0.2.0, and VibeVoice-ASR
was run once more with 0.2.0 to check that its output did not change.

| Model | Architecture | Weights | Accuracy | Speed and memory |
|---|---|---|---|---|
| `vibevoice-asr` | Qwen2.5 decoder, two causal audio encoders | `microsoft/VibeVoice-ASR-HF` `f22241c2`, BF16 | below (0.1.2); 0.2.0 output on the 300 s crop is unchanged | 96.5 s for the 300 s crop with the draft (see Benchmarks) |
| `dots-scribe-mini` | Qwen3-ASR-1.7B | `dots-studio/dots.scribe-mini` `425a4694`, BF16 | [dots models](#dots-models-transcription-and-diarization-020) | faster than real time (0.32 to 0.53 of the audio length) |
| `dots-scribe` | Qwen3-Omni-MoE thinker, audio and text only | `dots-studio/dots.scribe` `da006c31`, BF16 | [dots models](#dots-models-transcription-and-diarization-020) | slower than real time on 10 minutes and more (0.94 to 1.18 of the audio length); 57.6 GiB of weights resident |

Host and Gufo for the 0.2.0 runs: Gufo v0.45.0 (`3b440f2445c2901626220821dc0f0ebb7b6a52c1`,
extension API 0.3.138), one AMD Radeon 8060S (Strix Halo, gfx1151), shared
with other work, so request times carry some noise. The manifest declares
extension API `>= 0.3.110` only, with no upper bound, and the sources include
no experimental or family header and link no `gufo::qwen_family`.

### Benchmarks (0.2.0)

Source: `docs/<model>/benchmarks.json`, measured with Gufo's `model-bench` from
the `bench.json` beside it. Counts: 3 timed requests after 1 warm-up for the
single-request suite, 1 timed burst after 1 warm-up at each of 1, 2, 4 and 8
concurrent requests, and 1 cold load for the loading suite. The clip is the 10 s
English fixture of Gufo's tests. With one sample the standard deviation is not
reported.

Measured at `0b4fdae470041a61cba3f20b8dcb1dd2497cc1d4`. Requests run one at a
time, so concurrent requests queue and total speed stays flat. The cold loads of
`vibevoice-asr` and `dots-scribe-mini` read a local NVMe drive. The one of
`dots-scribe` read its 63.5 GB over a network mount, which bounds it: it is not
a local load time.

#### vibevoice-asr (with draft)

| Cold load | 10 s clip, one request | First streamed text | Audio encoder | Text generation | 8 at once, each | 8 at once, together | Peak device memory |
|---|---|---|---|---|---|---|---|
| 11.3 s | 1.67 s (6.0x real time) | 1.57 s | 0.33 s | 1.33 s | 7.53 s | 6.0x real time | 25.4 GB |

#### dots-scribe-mini

| Cold load | 10 s clip, one request | First streamed text | Audio encoder | Text generation | 8 at once, each | 8 at once, together | Peak device memory |
|---|---|---|---|---|---|---|---|
| 3.7 s | 1.46 s (6.9x real time) | 1.46 s | 0.03 s | 1.42 s | 6.55 s | 6.9x real time | 7.4 GB |

#### dots-scribe

| Cold load (network mount) | 10 s clip, one request | First streamed text | Audio encoder | Text generation | 8 at once, each | 8 at once, together | Peak device memory |
|---|---|---|---|---|---|---|---|
| 454.3 s | 4.24 s (2.4x real time) | 4.24 s | 0.06 s | 4.18 s | 19.11 s | 2.4x real time | 65.0 GB |

### dots models: transcription and diarization (0.2.0)

Fixtures, scorers and scoring rules are those of the sections below: the three
AMI recordings, cpWER from meeteval, DER from pyannote.metrics with overlap
included, one speaker mapping per recording. The dots requests sent no
`language` and no prompt, and no `max_tokens`. Mini ran with `--context
40960`, the 30B with `--context 49152`, each as one server process and one
request per recording. The reference speakers number four in each recording.

| Model | Recording | cpWER | DER (zero / ±250 ms) | JER (zero / ±250 ms) | Speakers | Output tokens | Request time |
|---|---|---|---|---|---|---|---|
| `dots-scribe-mini` | Overlap (ES2004a, 300 s) | 12.82% | 22.05% / 18.95% | 21.65% / 18.87% | 4 | 3,706 | 99.6 s |
| `dots-scribe-mini` | Whole (ES2004a, 1,049 s) | 12.36% | 14.11% / 9.93% | 17.32% / 13.11% | 5 | 11,493 | 556.8 s |
| `dots-scribe-mini` | Holdout IS1009a (600 s) | 21.81% | 19.49% / 14.44% | 34.99% / 32.31% | 4 | 5,452 | 189.5 s |
| `dots-scribe` | Overlap (ES2004a, 300 s) | 14.23% | 26.84% / 23.58% | 27.44% / 23.72% | 4 | 4,293 | 281.8 s |
| `dots-scribe` | Whole (ES2004a, 1,049 s) | 13.27% | 17.46% / 8.96% | 20.18% / 12.08% | 4 | 11,363 | 1,240.4 s |
| `dots-scribe` | Holdout IS1009a (600 s) | 14.54% | 17.87% / 12.79% | 22.34% / 15.43% | 4 | 8,061 | 679.4 s |

- **Speed.** Request time over audio length: Mini 0.33, 0.53 and 0.32; the 30B
  0.94, 1.18 and 1.13 (overlap, whole, holdout). Output tokens per second of
  request time: Mini 37, 21 and 29; the 30B 15, 9 and 12. Times include audio
  decoding, encoding, prefill and decoding; requests ran one at a time.
- **Speakers.** Mini named five speakers on the whole meeting, which has four.
- **One request each.** Nothing here was repeated, so the scores carry no
  spread.

#### Compared with the recorded baselines

The Nemotron 3.5 Transcribe row is the call-diarization extension's recorded
check of the same three recordings, scorer and speaker mapping (its
`docs/QUALITY.md`; IQ4_NL decoder, Vulkan). Its whole-meeting cpWER is
11.12% there, 11.08% in the older table further down; the difference is the
order effect that extension documents. The VibeVoice-ASR row is the 0.1.2
table below, which the 0.2.0 build reproduced on the overlap crop.

| Model | Overlap cpWER | Whole cpWER | Holdout cpWER | Whole DER (zero / ±250 ms) | Whole request time |
|---|---|---|---|---|---|
| `nemotron-transcribe` | 16.76% | 11.12% | 21.88% | 21.47% / 13.74% | 84 s |
| `vibevoice-asr` (draft) | 20.70% | 20.58% | 25.59% | 28.61% / 18.30% | 446 s |
| `dots-scribe-mini` | 12.82% | 12.36% | 21.81% | 14.11% / 9.93% | 557 s |
| `dots-scribe` | 14.23% | 13.27% | 14.54% | 17.46% / 8.96% | 1,240 s |

Where each baseline wins:

- **Nemotron** has the lower cpWER on the whole meeting (11.12% against 12.36%
  and 13.27%), the same cpWER as Mini on the holdout (21.88% against 21.81%, a
  difference of 0.07 points on 1,348 words, which is not a result), and the
  lower DER with a 250 ms collar on the overlap crop against the 30B
  (22.73% against 23.58%). It is far faster (84 s for the whole meeting) and
  gives word times, which the dots models and VibeVoice-ASR do not.
- **VibeVoice-ASR** is beaten on every cpWER and DER cell above. It keeps the
  MIT model licence and the exact draft, and its output on the overlap crop
  was unchanged between 0.1.2 and 0.2.0; the dots models' licence is Apache-2.0.
- Mini and the 30B against each other: the 30B is much better on the holdout
  (14.54% against 21.81%), Mini is better on the other two recordings and
  more than twice as fast. The holdout was the recording Mini did worst on.

These are three recordings from two meetings. They are not a general accuracy
claim.

#### Windowed and full audio attention

Upstream's Transformers code attends over the whole recording in the audio
encoder. Its vLLM path attends inside windows of 104 tokens, and so does this
extension, because that is what the model code intends and the only practical
choice at 20 minutes (the full-attention encoder took 39.7 s for 20 minutes
of audio against 2.2 s windowed).

| Mini, overlap crop, 300 s | cpWER | DER (zero / ±250 ms) | Output tokens |
|---|---|---|---|
| Windowed (served) | 12.82% | 22.05% / 18.95% | 3,706 |
| Full attention (temporary experiment, not in the release) | 25.92% | 22.03% / 17.26% | 3,536 |

Full attention was run on this one recording only, with a temporary switch
that was removed before the release. The 30B was scored windowed only. Do not
read the Mini figures as showing windowed attention to be better in general:
one recording was tried.

#### How close the output is to upstream

The reference is upstream's Transformers 4.57.6 on the CPU in BF16 with sdpa
attention and greedy decoding, on clips cut from the same AMI audio.

| Model | Clip | Prompt tokens | Generated tokens (reference) | Text |
|---|---|---|---|---|
| Mini | 10 s | 712, as reference | 97 (97) | differs in timestamps (0.05 to 0.7 s) and in one punctuation mark |
| Mini | 30 s | 992, as reference | 278 (278) | same kind of differences |
| 30B | 10 s | not recorded | 96 (97) | close, not identical |
| 30B | 30 s | not recorded | 332 (332) | close, not identical |

- **Why it is not identical.** BF16 arithmetic on the GPU differs from the
  CPU's. In the decoder, Mini's greedy path first diverges at token 28 of 97
  on the 10 s clip, where the two candidates were one BF16 step apart (logits
  21.750 and 21.625). Bit-exact greedy parity would need an eager-attention
  path that was not built. The audio attention is also windowed, which the
  reference's is not: the encoder's features agree with a windowed CPU
  reference at cosine 0.9996 to 0.9999 and with the full-attention reference
  at 0.957 to 0.977 for Mini and 0.952 to 0.965 for the 30B.
- **Components.** Mel features agree with the reference at cosine 1.000000.
  The first-token logits of Mini agree in argmax with a maximum absolute
  difference of 0.75 on the text-only prompt and 1.02 on the 10 s clip.
- **Not compared:** raw audio features or logits through the server, and
  anything in the 30B against a float32 reference.

#### Checks that ran

- **CPU tests**, built outside the SDK's build with a JSON stand-in:
  `dots_config`, `dots_tokenizer`, `dots_prompt`, `dots_selector` and
  `dots_transcript` passed at the release commit, against the headers of both
  Gufo v0.45.0 and main `80fa31892f3c`. Inside the real Gufo host,
  `dots_prompt`, `dots_selector`, `dots_transcript` and the VibeVoice DFlash
  test passed on both; the other tests aborted there, on the previous commit
  too, so that harness does not check them. The VibeVoice contract, model-file
  and tokenizer tests were not run to a result.
- **Mini on the GPU** (v0.45.0, Mini only; the 30B was not loaded). On the
  tree just before the last review fixes, a request with `language` and
  `prompt` gave the same response as one without, closing the connection after
  the first stream event cancelled the request and the next one matched the
  baseline, a recording over 20 minutes got HTTP 400 `invalid_audio_input`, and
  a context too small for the prompt got HTTP 400
  `invalid_transcription_request`. At the release commit, `stream=true` gave
  incremental `transcript.text.delta` events whose join equals the final text,
  which equals the non-streamed text, and clips of 192 samples or fewer got
  HTTP 400 `invalid_audio_input`.
- **Regression at the release commit.** The Mini overlap crop returned a
  response byte-identical to the one behind the table above (cpWER 12.82%,
  3,706 tokens). The VibeVoice-ASR overlap crop with the draft again compared
  as `OUTPUT_IDENTICAL_PROVENANCE_DIFFERS` against the recorded 0.1.2
  response, and its response is byte-identical to the 0.2.0 run described next.
- **Final checks on the benchmarked module** (`0b4fdae4`, v0.45.0 unless
  noted). On the 30B, a request with `language` and `prompt` gave the same
  output as one without, the joined stream equals the plain response, and a
  request after a cancelled one was unchanged. The 30B overlap crop took 280.6 s
  and its DER is that of the table above. The same hint and stream checks
  passed on main `80fa31892f3c` for both dots models, on the 30 s clip.
  VibeVoice-ASR with the draft compared as
  `OUTPUT_IDENTICAL_PROVENANCE_DIFFERS` on all three recordings.
- **Differential checks against upstream's code** (CPU, Python, 4.57.6 with
  XGrammar 0.1.33): 33,600 time-marker layouts, 1,100 prompts by token ID,
  63,000 transcript documents and 910 selector cases (about 118,000 greedy
  steps) with no mismatch. The 30B's selector is plain greedy decoding, as in
  upstream, because upstream applies no guard or grammar to it; no
  comparison was possible there.
- **Gufo builds.** The module built and installed on v0.45.0, and on main
  `80fa31892f3c` (API 0.3.147), where `gufo diagnose` lists it. A Mini 10 s clip
  on main gave output byte-identical to v0.45.0.
- **VibeVoice-ASR on 0.2.0.** The overlap crop with the draft gave the same
  response as the recorded 0.1.2 one: only the provenance string differs, by
  design (cpWER 20.70%, 2,596 tokens, 96.5 s).

#### Not verified

- Recordings longer than 1,049 s. The 20-minute limit and the prompt length at
  20 minutes (18,020 tokens) follow from the code and arithmetic in the
  README, not from a run. The audio encoder was timed at 20 minutes (2.2 s
  Mini, 4.1 s 30B) with finiteness checked and no reference tensors.
- Decoding speed beyond 4,096 tokens of context in isolation, and memory
  headroom at larger contexts.
- Languages other than English, and any recording outside the two AMI
  meetings.
- The model revisions in the table above come from the lock file, not from
  inspecting the weights again.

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
