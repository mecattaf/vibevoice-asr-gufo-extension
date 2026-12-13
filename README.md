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

`api_version` is `>= 0.3.84` in 0.1.0 and `>= 0.3.97` in 0.1.1 (the `main`
branch, not yet released). That API needs two Gufo pull requests:

- gufo-org/gufo#1869: timed, speaker-attributed transcription results, and
  provider limits on duration and tokens.
- The provider input sample rate PR (gufo-org/gufo#1870). It delivers
  uploads to this provider at 24 kHz, instead of 16 kHz upsampled.

**No released Gufo satisfies this floor.** Until both PRs merge and a Gufo
release carries their API, build the Gufo this flake pins: for 0.1.0,
`mecattaf/gufo` at `0bbffa48`; for 0.1.1, `9c870733`, the two PRs rebased on
gufo-org/gufo main after #1869's review, which added the provider default
token budget and the `raw_model_text` opt-in that 0.1.1 uses.
The floor and the pin will be reset to that release before the registry
entry leaves draft (`docs/RELEASING.md`).

The tokenizer comes from Gufo's experimental Qwen family header
(`<gufo/ext/families/qwen/text/tokenizer.hpp>`, `gufo::qwen_family`). That
header is outside the extension API's compatibility promise. A Gufo update
inside the API range can therefore still break the build; rebuild and run the
tests after upgrading.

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

- **Gufo SDK** with extension API 0.3.84 or newer (0.3.97 for 0.1.1).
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

No weights are fetched at build time. The draft weights are a community
release, `Ar4ikov/VibeVoice-ASR-DFlash2-Drafter` at `795e2a5d`. Their model
card declares MIT; see `THIRD_PARTY_NOTICES.md`.

## Run

This is the configuration measured in `docs/QUALITY.md`:

```sh
gufo serve --port 8080 asr --model vibevoice-asr --context 73728 \
  --vibevoice-draft ~/.local/share/gufo/models/vibevoice-asr/model.safetensors
```

```sh
curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@call.wav -F model=vibevoice-asr \
  -F response_format=verbose_json -F max_tokens=32768
```

From 0.1.1, a request without `max_tokens` gets 32,768, enough for an hour
at the measured rate below; 0.1.0 gets Gufo's 256, so set it yourself there.
The prompt and the output budget must fit in `--context` together:

- the prompt is 7.5 tokens per second of audio, plus about 60, plus your
  `prompt` text;
- the measured meetings produced 6.7 to 8.7 output tokens per second of
  audio.

At context 73728, an hour of audio leaves about 46,600 output tokens.
`verbose_json` carries `segments`, each with `start`, `end`, `text` and, when
the model gave one, `speaker` (and, from 0.1.1's Gufo, an `id`), plus
`raw_model_text`.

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
- **Duration and tokens.** At most 3,600 s of audio and 65,536 output tokens
  per request. The prompt plus `max_tokens` must also fit in `--context`. A
  longer recording is rejected, not split.
- **AMD HIP only.** There is no CPU or Vulkan path. The AOTriton images are
  built for gfx115x, and the measurements in `docs/QUALITY.md` are all on
  gfx1151 (Strix Halo).
- **Segments without a speaker.** The model can emit a segment with no
  speaker label, typically `[Unintelligible Speech]`. Gufo passes it through
  without `speaker`, and clients must handle that. Two of the three
  production fixtures had one such segment each.
- **No word timestamps.** Times are per utterance, so tcpWER cannot be scored.
- **Accuracy is measured on two meetings.** See `docs/QUALITY.md`.
- **Not yet re-run on a GPU.** This repository's build has not run on a GPU.
  The measurements were made with the same provider code in its previous,
  combined module. Re-qualifying is a pending release step.

## Quality

On the production check (`docs/QUALITY.md`):

- **AMI ES2004a whole:** 28.61% DER without a collar, 18.30% with ±250 ms,
  and 20.58% cpWER.
- **Held-out IS1009a:** 31.40% / 21.24% DER and 25.59% cpWER.

With the draft, the production results equal the earlier draft-free
qualification field for field. Every number traces to `docs/artifacts/`.

## Tests

| ctest | Needs | Checks |
|---|---|---|
| `vibevoice_asr.contract` | CPU | Config validation, option parsing, waveform normalization, and transcript parsing, including a segment without a speaker |
| `vibevoice_asr.model_files` | CPU | Config validation and the safetensors mapping on a synthetic file |
| `vibevoice_asr.dflash` | CPU | Draft acceptance policy: exact prefixes, rejection, EOS and the token budget. Given the draft file as an argument, it also validates its 82 tensors and vocabulary. |
| `vibevoice_asr.tokenizer` | CPU + model | Prompt token IDs against `tests/vibevoice/fixtures/prompts.json`. Set `GUFO_VIBEVOICE_MODEL` to the snapshot; otherwise it is skipped. |
| `vibevoice_asr.attention_modes` | GPU | AOTriton, eager and math attention against an analytical BF16 reference |

The first three run in Gufo's `check-pr`. `vibevoice_dflash_runtime_test` and
`vibevoice_component_trace` are GPU diagnostics run by hand with model files.

## Licence

MIT (`LICENSE`). Adapted sources keep their licences; see
`THIRD_PARTY_NOTICES.md`.
