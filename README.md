# vibevoice_asr

Microsoft [VibeVoice-ASR](https://huggingface.co/microsoft/VibeVoice-ASR-HF) as a
Gufo extension. It runs the original BF16 checkpoint natively on AMD GPUs
through HIP. Both causal audio encoders, the Qwen2.5 decoder with AOTriton
FlashAttention, and an optional exact DFlash2 draft run inside the Gufo
process, without Python or Torch.

| Provider | Model ID | Output |
|---|---|---|
| `vibevoice-asr` | `vibevoice-asr` | Timestamped utterances, anonymous speaker labels (`0`, `1`, ...), inline events such as `[Unintelligible Speech]`, and the raw model text |

One request transcribes one whole recording, up to an hour, in a single
decoder context. Speaker labels are therefore consistent across the
recording. Gufo invents no times or speakers; every segment comes from the
model.

## Gufo compatibility

Version 0.1.4 accepts extension API `>= 0.3.110, < 0.3.118`.
The flake pins Gufo `c543aa5245a3a2a04f725e34dc98f5685c793cc0`
(API 0.3.114). The upper bound protects the experimental tokenizer
dependency. Use a Gufo build in this range with HIP enabled.

The provider uses two changes that are merged in Gufo:

- gufo-org/gufo#1869: timed, speaker-attributed transcription results, and
  provider limits on duration and tokens;
- gufo-org/gufo#1870: the provider input sample rate, so the server delivers
  uploads and realtime audio at the model's 24 kHz.

The tokenizer comes from Gufo's experimental Qwen family header
(`<gufo/ext/families/qwen/text/tokenizer.hpp>`, `gufo::qwen_family`). That
header is outside the extension API's compatibility promise, so a Gufo update
inside the API range can still break the build. Rebuild and run the tests
after upgrading.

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

With Nix, `nix build .#default` builds the pinned Gufo with this extension
loaded as a module. `nix build .#modules` builds just the module store.
`nix flake check` builds both and confirms, without a GPU, that the module
loads and the provider is available.

## Build requirements

The provider builds only into a Gufo built with HIP, on Linux. Against a Gufo
without HIP, its target is skipped and the provider is not available.

- **Gufo SDK** with extension API 0.3.110 through 0.3.117.
  Configure stops with a message naming the missing target unless the SDK
  exports `hip::host`, `roc::hipblas`, `roc::hipblaslt` and
  `gufo::qwen_family`.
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

This is the configuration measured in `docs/QUALITY.md`:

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

0.1.2, served by Gufo `e7b6c36e` on a Strix Halo GPU (`docs/QUALITY.md`):

- **AMI ES2004a whole:** 28.61% DER without a collar, 18.30% with ±250 ms,
  and 20.58% cpWER.
- **Held-out IS1009a:** 31.40% / 21.24% DER and 25.59% cpWER.

The responses equal those recorded with this provider's earlier builds, with
and without the draft, field for field. Every number traces to
`docs/artifacts/`.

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
