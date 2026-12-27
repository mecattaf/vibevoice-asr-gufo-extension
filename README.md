# vibevoice_asr

Three speech-recognition models as one Gufo extension. They run natively on
AMD GPUs through HIP, inside the Gufo process, without Python or Torch:

- Microsoft [VibeVoice-ASR](https://huggingface.co/microsoft/VibeVoice-ASR-HF),
  the original BF16 checkpoint, with both causal audio encoders, the Qwen2.5
  decoder with AOTriton FlashAttention and an optional exact DFlash2 draft;
- dots.scribe-mini (1.7B), built on the Qwen3-ASR-1.7B architecture;
- dots.scribe (30B), the audio and text path of a Qwen3-Omni-MoE thinker. It
  has no vision or audio output.

| Provider | Model ID | Output |
|---|---|---|
| `vibevoice-asr` | `vibevoice-asr` | Timestamped utterances, anonymous speaker labels (`0`, `1`, ...), inline events such as `[Unintelligible Speech]`, and the raw model text |
| `dots-scribe-mini` | `dots-scribe-mini` | Compact JSON segments with start and end times and speaker labels, and the raw model text |
| `dots-scribe` | `dots-scribe` | The same output as `dots-scribe-mini`, from the larger model |

The two dots models are transcription and diarization models. Their prompt
carries TM2S time markers: plain integer text tokens (`0`, `2`, `4`, ...)
inside the run of `<|audio_pad|>` tokens, and the model answers with compact
JSON segments.

What to expect from the dots models, in short (numbers and sources in
`docs/QUALITY.md`):

- **Close to upstream, not identical.** Output is close to what upstream's
  Transformers run gives for the same audio, but not the same. On the 10 s and
  30 s reference clips, Mini generated the same number of tokens as the
  reference and differed in timestamps (by 0.05 to 0.7 s) and one punctuation
  mark; the 30B differed in a few words and, on the 10 s clip, by one token.
  The reference was run in BF16 on the CPU and this extension on the GPU.
- **Windowed audio attention.** The audio encoder attends inside windows of
  104 tokens, as upstream's vLLM path does. Upstream's Transformers
  reference attends over the whole recording. On the one recording where
  both were tried (a 300 s crop), dots.scribe-mini scored 25.92% cpWER with
  full attention and 12.82% windowed, so windowed is the default and the only
  mode served. dots.scribe (30B) was scored windowed only.
- **Speed.** dots.scribe-mini runs faster than real time on the recordings
  tested. dots.scribe (30B) runs slower than real time on the two longer
  recordings (1.13 and 1.18 times the audio length) and about at real time on
  the 300 s crop (0.94).
- **Hints are ignored.** `language` and `prompt` fields are accepted and
  ignored: upstream's prompt has no place for them.
- **At most 20 minutes per request**, and at most 22,000 output tokens.
- **Compared with the recorded baselines** (Nemotron 3.5 Transcribe and
  VibeVoice-ASR, same three recordings and scorer), both dots models score a
  lower cpWER and a lower DER than VibeVoice-ASR on all three. Against
  Nemotron they win on cpWER except on the whole 1,049 s meeting, where
  Nemotron scores 11.12% against 12.36% (Mini) and 13.27% (30B); on the
  held-out meeting Mini and Nemotron are level (21.81% and 21.88%); and
  Nemotron's DER with a 250 ms collar on the 300 s crop (22.73%) is below the
  30B's (23.58%). Nemotron is also much faster (84 s for the whole meeting,
  against 557 s for Mini and 1,240 s for the 30B) and gives word times.

One VibeVoice request transcribes one whole recording, up to an hour, in a
single decoder context. Speaker labels are therefore consistent across the
recording. Gufo invents no times or speakers; every segment comes from the
model.

## Gufo compatibility

Version 0.2.0 declares extension API `>= 0.3.110`. That is a floor: the
manifest sets no upper bound, so later 0.3 Gufo revisions accept it. Use a
Gufo build with HIP enabled.

The extension includes only public extension headers
(`<gufo/ext/registry.hpp>`, `asr.hpp`, `audio.hpp`, `json.hpp`,
`safetensors.hpp`, `platform/prefault.hpp`, `platform/mapped_file.hpp` and the
generated constants). It includes nothing from `<gufo/ext/experimental/...>`
or `<gufo/ext/families/...>` and links no `gufo::qwen_family`. The byte-level
BPE tokenizer is the extension's own (`src/common/qwen_tokenizer.*`, derived
from Gufo's, MIT), so a Gufo update cannot break the build through an
experimental header.

Gufo builds this release was checked against:

| Gufo | Extension API | Built and installed | Provider available |
|---|---|---|---|
| v0.45.0 (`3b440f2445c2901626220821dc0f0ebb7b6a52c1`) | 0.3.138 | yes | yes; all three models served on it |
| main `80fa31892f3c` | 0.3.147 | yes | both dots models transcribed a 30 s clip, with hints and streaming; VibeVoice-ASR was built but not run there |

dots.scribe (30B) and VibeVoice-ASR were not run on main, and VibeVoice-ASR was
run only on v0.45.0.

The VibeVoice provider uses two changes that are merged in Gufo:

- gufo-org/gufo#1869: timed, speaker-attributed transcription results, and
  provider limits on duration and tokens;
- gufo-org/gufo#1870: the provider input sample rate, so the server delivers
  uploads and realtime audio at the model's 24 kHz.

## Install

```sh
SRC=https://github.com/mecattaf/vibevoice-asr-gufo-extension
AOTRITON=$(nix build --no-link --print-out-paths "git+$SRC?rev=<commit>#aotriton")
PKG_CONFIG_LIBDIR=$AOTRITON/lib/pkgconfig gufo extension install $SRC@<commit> --yes
gufo model install vibevoice-asr
```

The `gufo extension install` step builds the extension as a module for your
installed Gufo, which must meet the build requirements below. AOTriton can
come from elsewhere, provided it has the same files.

`gufo model install vibevoice-asr` fetches the files pinned in
`models.lock.json`:

- the BF16 checkpoint, about 17 GB;
- by default, the 1.7 GB DFlash2 draft.

It prints the draft's path. Gufo resolves only `--model` from a model ID, so
pass the draft's path yourself.

`gufo model install dots-scribe-mini` (about 4.4 GB) and
`gufo model install dots-scribe` (about 61 GB, 13 BF16 shards) fetch the dots
checkpoints pinned in `models.lock.json`; they have no draft.

With Nix, `nix build .#default` builds the pinned Gufo with this extension
loaded as a module. `nix build .#modules` builds just the module store.
`nix flake check` builds both and confirms, without a GPU, that the module
loads and the provider is available.

## Build requirements

The provider builds only into a Gufo built with HIP, on Linux. Against a Gufo
without HIP, its target is skipped and the provider is not available.

- **Gufo SDK** with extension API 0.3.110 or later.
  Configure stops with a message naming the missing target unless the SDK
  exports `hip::host`, `roc::hipblas` and `roc::hipblaslt`.
- **The same compilers and ROCm** that built your Gufo: the HIP runtime,
  hipBLAS and hipBLASLt.
- **AOTriton 0.14.50 with gfx115x attention images**, found as the pkg-config
  module `granite-aotriton`. Configure checks:
  - the module's version;
  - `include/aotriton/flash.h`;
  - `lib/libaotriton_v2.so.0.14.50`;
  - `lib/aotriton.images/amd-gfx115x/flash/attn_fwd.zip`.

  `nix build .#aotriton` builds it from pinned sources
  (`nix/aotriton-source.nix`, adapted from mecattaf/granite-gufo-extension).
  Point `PKG_CONFIG_LIBDIR` at its `lib/pkgconfig` for `gufo extension
  install`. `PKG_CONFIG_PATH` does not work here, because the Gufo SDK
  replaces it with the value from Gufo's own build. AOTriton is MIT; its licence is in
  `LICENSE.aotriton`.
- **pkg-config**, CMake 3.27 or newer, and Ninja.

No weights are fetched at build time. The default model install includes
a third-party community draft published by Ar4ikov, independent of Microsoft.
The [pinned repository](https://huggingface.co/Ar4ikov/VibeVoice-ASR-DFlash2-Drafter/tree/795e2a5df698ecf54b99bd629aca50758d062be9)
has no LICENSE file. Its model card declares MIT. The draft is used only
when explicitly selected with `--vibevoice-draft`. See [third-party notices](THIRD_PARTY_NOTICES.md).

## Run

The three models share the `asr` service and are told apart by the checkpoint
given to `--model`. For the dots models:

```sh
gufo serve --port 8080 asr --model dots-scribe-mini --context 40960
gufo serve --port 8080 asr --model dots-scribe --context 49152
```

These are the contexts of the measured runs (Mini at 40960, the 30B at
49152). Those runs also passed `--max-request-bytes 268435456`; the default
limit of 128 MiB already fits 20 minutes of 16 kHz mono 16-bit WAV (38 MB).

```sh
curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@meeting.wav -F model=dots-scribe-mini \
  -F response_format=verbose_json
```

The dots models take no draft and none of the `--vibevoice-*` options. A
`language` or `prompt` field in the request is accepted and ignored.

What the context must hold for the dots models:

- the prompt is about 575 tokens, plus 13 per second of audio, plus the time
  markers (one every two seconds, a token per digit): 712 tokens for 10 s,
  992 for 30 s and about 15,800 for 1,049 s and 18,020 for 20 minutes;
- a request that names no budget gets half of `--context`, at most 22,000
  tokens, which is also the most a request may ask for;
- the measured recordings produced 9.1 to 14.3 output tokens per second of
  audio, so 20 minutes needs about 11,000 to 17,200 tokens;
- at `--context 40960` the default budget is 20,480 and 20 minutes of audio
  fits (18,020 + 20,480 = 38,500); at 49152 the budget is 22,000
  (18,020 + 22,000 = 40,020);
- `--context 16384` gives a budget of 8,192 and fits recordings of up to
  about 525 s (8 minutes 45 s), which is also what the benchmark
  configurations need for their 10 s clip. A longer recording is rejected
  with a message naming the three numbers.

The `gufo transcribe` default `--context` of 1024 is too small for any dots
request (a 10 s clip alone has 712 prompt tokens); pass `--context`. This
follows from the arithmetic above and was not run.

The VibeVoice configuration measured in `docs/QUALITY.md`:

```sh
gufo serve --port 8080 asr --model vibevoice-asr --context 73728 \
  --vibevoice-draft ~/.local/share/gufo/models/vibevoice-asr/model.safetensors
```

```sh
curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@call.wav -F model=vibevoice-asr \
  -F response_format=verbose_json
```

The same provider serves `stream=true`, the realtime transcription session
(`/v1/realtime?intent=transcription`) and the command line:

```sh
gufo transcribe --model vibevoice-asr clip.wav                      # up to about a minute
gufo transcribe --model vibevoice-asr --context 73728 recording.wav # up to an hour
```

`gufo transcribe` reads WAV files of at most 256 MiB. The server also takes
FLAC, MP3, Ogg, WebM and M4A. Its default request limit is 128 MiB, which an
hour of 16 kHz mono WAV fits; raise `--max-request-bytes` for larger files.

For VibeVoice-ASR the prompt and language hint are plain text. The runner
rejects tokenizer control strings in either field and checks that the prompt
has one contiguous run of audio slots of exactly the expected length before GPU
encoding. The dots models accept both fields and ignore them.
A rejected request leaves the loaded runner available for the next recording.

On hosts with `TranscriptionResult::invalid_request`, a rejected prompt,
language hint (VibeVoice-ASR) or combined prompt and output budget returns
HTTP 400 with
code `invalid_transcription_request`. Streaming clients receive that code
in an error event. Older hosts retain their original status mapping.

The [0.1.3 recovery test](docs/artifacts/review-0.1.3.json) covers both
plain and drafted inference. Gufo API 0.3.114 reports these provider
rejections as `invalid_request_error` with HTTP 500 and code
`transcription_failed`. Correct the submitted text before retrying.

The prompt and the output budget must fit in `--context` together:

- the prompt is 7.5 tokens per second of audio, plus about 60, plus your
  `prompt` text;
- the measured meetings produced 6.7 to 8.7 output tokens per second of
  audio;
- a request that names no budget (`max_tokens`, or `--max-tokens` on the
  command line) gets half of `--context`, at most 32,768 tokens.

At context 73728 that default is 32,768, enough for an hour at the measured
rate. `gufo transcribe` has a default `--context` of 1024, which gives 512
tokens and room for about a minute. A request that does not fit fails with a
message that names the three numbers.

`verbose_json` carries `segments`, each with `id`, `start`, `end`, `text` and,
when the model gave one, `speaker`, plus `raw_model_text`. If the output
budget ends first, the response has `incomplete: true`, the text of the
utterances that were finished, and no segments; `raw_model_text` keeps
everything the model wrote.

| Option | Default | Meaning |
|---|---|---|
| `--vibevoice-noise-mode` | `mean` | Acoustic encoder features: `mean` (deterministic encoder mean) or `sample` (the original VAE sampling) |
| `--vibevoice-noise-seed` | `0` | Seed for `sample` |
| `--vibevoice-attention-mode` | `aotriton` | Decoder attention. `eager` (BF16 intermediates) and `math` (FP32 scores) are diagnostic comparison paths. |
| `--vibevoice-draft` | off | Path to the DFlash2 draft. It needs `aotriton`. The target verifies every token, so the output is unchanged. Decoding was 2 to 3 times faster in `docs/QUALITY.md`. |

## Limits

- **English-centric.** Every measurement here is of English meetings. A
  `language` field is passed to VibeVoice-ASR as a text hint (the dots models
  ignore it); other languages are untested here.
- **Duration and tokens.** VibeVoice-ASR takes at most 3,600 s of audio and,
  over HTTP, 65,536 output tokens per request. The dots models take at most
  1,200 s (20 minutes) and 22,000 output tokens. The prompt plus the output budget must also fit
  in `--context`. A longer recording is rejected, not split.
- **dots models: no hints, not exact.** `language` and `prompt` are accepted
  and ignored. Output is close to upstream's Transformers run but not
  identical, because the audio attention is windowed (as in upstream's vLLM
  path, not as in the Transformers reference). Mini scored 12.82% cpWER
  windowed and 25.92% with full attention on the one recording where both
  were tried; the 30B was scored windowed only. Mini named five speakers on
  the whole meeting, which has four.
- **dots.scribe (30B) is slower than real time** on recordings of 10 minutes
  and longer. It decoded at about 9 to 15 tokens per second, and its prefill
  is untuned. A 20-minute request can take over 20 minutes; set client
  timeouts accordingly. It keeps 57.6 GiB of weights resident.
- **The dots models are English-tested only**, on the same meetings as
  VibeVoice-ASR, and give utterance-level times, not word times.
- **AMD HIP only.** There is no CPU or Vulkan path. The AOTriton images are
  built for gfx115x, and the measurements in `docs/QUALITY.md` are all on
  gfx1151 (Strix Halo).
- **Segments without a speaker.** The model gives no speaker for events such
  as `[Human Sounds]` or `[Music]`, and sometimes none for
  `[Unintelligible Speech]`: one such segment in each of two of the three
  fixtures. The provider invents none, so those segments have no `speaker`,
  and clients must handle that.
- **No word timestamps.** Times are per utterance, so tcpWER cannot be scored.
- **Accuracy is measured on two meetings.** See `docs/QUALITY.md`.

## Quality

VibeVoice-ASR 0.1.2, served by Gufo `e7b6c36e` on a Strix Halo GPU
(`docs/QUALITY.md`):

- **AMI ES2004a whole:** 28.61% DER without a collar, 18.30% with ±250 ms,
  and 20.58% cpWER.
- **Held-out IS1009a:** 31.40% / 21.24% DER and 25.59% cpWER.

The responses equal those recorded with this provider's earlier builds, with
and without the draft, field for field. Every number traces to
`docs/artifacts/`.

dots.scribe-mini and dots.scribe, 0.2.0, served by Gufo v0.45.0 on the same
GPU, scored as above on the same three recordings (cpWER; DER with no collar
and with a 250 ms collar):

| Recording | Mini cpWER | Mini DER | 30B cpWER | 30B DER |
|---|---|---|---|---|
| Overlap crop, 300 s | 12.82% | 22.05% / 18.95% | 14.23% | 26.84% / 23.58% |
| Whole ES2004a, 1,049 s | 12.36% | 14.11% / 9.93% | 13.27% | 17.46% / 8.96% |
| Holdout IS1009a, 600 s | 21.81% | 19.49% / 14.44% | 14.54% | 17.87% / 12.79% |

Request times were 99.6, 556.8 and 189.5 s for Mini and 281.8, 1,240.4 and
679.4 s for the 30B, in the same order. VibeVoice-ASR with the draft, rerun on
0.2.0, gave the overlap crop's earlier output unchanged (20.70% cpWER, 2,596
tokens, 96.5 s). Nemotron 3.5 Transcribe's recorded scores are 16.76%, 11.12%
and 21.88% cpWER. The numbers come from one request per recording; the
comparison with those baselines, the windowed and full-attention experiment
and what was not verified are in `docs/QUALITY.md`.

## Benchmarks

Each model has a `bench.json` for Gufo's `model-bench` (suites
`single-request`, `multi-request` with 1, 2, 4 and 8 concurrent requests,
`loading` and `memory`) in `docs/<model>/`:

| Model | File | Results |
|---|---|---|
| `vibevoice-asr` | `docs/vibevoice-asr/benchmarks.json` | 10 s clip in 1.67 s (6.0x real time), cold load 11.3 s, 25.4 GB peak; [details](docs/QUALITY.md#benchmarks-020) |
| `dots-scribe-mini` | `docs/dots-scribe-mini/benchmarks.json` | 10 s clip in 1.46 s (6.9x real time), cold load 3.7 s, 7.4 GB peak; [details](docs/QUALITY.md#benchmarks-020) |
| `dots-scribe` | `docs/dots-scribe/benchmarks.json` | 10 s clip in 4.24 s (2.4x real time), cold load 454.3 s (network mount), 65.0 GB peak; [details](docs/QUALITY.md#benchmarks-020) |

## Tests

| ctest | Needs | Checks |
|---|---|---|
| `vibevoice_asr.contract` | CPU | Config, options, normalization, prompt validation, quarantine behavior and transcript parsing |
| `vibevoice_asr.model_files` | CPU | Config validation and the safetensors mapping on a synthetic file |
| `vibevoice_asr.dflash` | CPU | Draft acceptance policy: exact prefixes, rejection, EOS and the token budget. Given the draft directory containing `model.safetensors` as an argument, it also validates its 82 tensors and vocabulary. |
| `vibevoice_asr.tokenizer` | CPU + model | Prompt token IDs against `tests/vibevoice/fixtures/prompts.json`. Set `GUFO_VIBEVOICE_MODEL` to the snapshot; otherwise it is skipped. |
| `vibevoice_asr.attention_modes` | GPU | AOTriton, eager and math attention against an analytical BF16 reference |

The first three run in Gufo's `check-pr`. `vibevoice_dflash_runtime_test` and
`vibevoice_component_trace` are GPU diagnostics run by hand with model files.

## Maintenance

Maintained by [@mecattaf](https://github.com/mecattaf); please report problems
as issues in this repository. The releases and the Gufo revision each was built
with are listed in `docs/RELEASING.md`.

## Licence

MIT (`LICENSE`). Adapted sources keep their licences; see
`THIRD_PARTY_NOTICES.md`.
