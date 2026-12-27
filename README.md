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
| v0.45.0 (`3b440f2445c2901626220821dc0f0ebb7b6a52c1`) | 0.3.138 | TODO-RESULTS | TODO-RESULTS |
| main `80fa31892f3c` | 0.3.147 | TODO-RESULTS | TODO-RESULTS |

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
gufo serve --port 8080 asr --model dots-scribe-mini --context 16384
gufo serve --port 8080 asr --model dots-scribe --context 16384
```

(TODO-RESULTS: confirm these options against the measured run. The
benchmark configurations use `--context 16384`.)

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

The prompt and language hint are plain text. The runner rejects tokenizer
control strings in either field and checks that the prompt has one contiguous
run of audio slots of exactly the expected length before GPU encoding.
A rejected request leaves the loaded runner available for the next recording.

On hosts with `TranscriptionResult::invalid_request`, a rejected prompt,
language hint or combined prompt and output budget returns HTTP 400 with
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
  `language` field is passed to the model as a text hint; other languages
  are untested here.
- **Duration and tokens.** At most 3,600 s of audio and, over HTTP, 65,536
  output tokens per request. The prompt plus the output budget must also fit
  in `--context`. A longer recording is rejected, not split.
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

dots.scribe-mini and dots.scribe, 0.2.0, served by Gufo v0.45.0: accuracy
numbers are TODO-RESULTS (see `docs/QUALITY.md`).

## Benchmarks

Each model has a `bench.json` for Gufo's `model-bench` (suites
`single-request`, `multi-request` with 1, 2, 4 and 8 concurrent requests,
`loading` and `memory`) in `docs/<model>/`:

| Model | Config | Results |
|---|---|---|
| `vibevoice-asr` | `docs/vibevoice-asr/bench.json` | TODO-RESULTS |
| `dots-scribe-mini` | `docs/dots-scribe-mini/bench.json` | TODO-RESULTS |
| `dots-scribe` | `docs/dots-scribe/bench.json` | TODO-RESULTS |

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
