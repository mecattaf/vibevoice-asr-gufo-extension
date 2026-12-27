# Third-party notices

This extension's own code is MIT (`LICENSE`). It adapts source from the
projects below, each retained with its complete license. Nothing here is a
dependency on private Gufo host headers, Torch or a Python runtime.

| Source | License | File | Used for |
|---|---|---|---|
| Gufo v0.41.0 (`06aea4c2a05a199eb053e10a14ec6ee4b858673f`) | MIT | `LICENSE.gufo` | Dense BF16 decoder, HIP primitives and hipBLASLt wrapper in `src/vibevoice/hip/{text_decoder,text_ops,blas}`; from its Qwen3-ASR audio tower, convolution and decoder primitives (`src/models/qwen3_asr/hip`), the dots.scribe code in `src/dots/hip/{audio_encoder,audio_ops,text_decoder,text_ops}` |
| Hugging Face Transformers (`9b339312c742d8f9c48b4afbc8a5d9b28a51e273`) | Apache-2.0 | `LICENSE.transformers` | The Qwen2.5 bias/no-QK-norm graph, the two causal ConvNeXt audio encoders and the input contract, which the native code follows |
| mecattaf/granite-gufo-extension (`bbb2157d8d72182dd72f59cc7f75ba39571609a0`) | Apache-2.0 | `LICENSE.granite` | The AOTriton attention adapter (`src/vibevoice/hip/aot_attention.hip`, modified for Qwen2.5 GQA, head-major KV and chunked prefill), the model-file mapping pattern, and `nix/aotriton-*`; the attention and decoder kernels adapted in `src/dots/hip/text_ops.*` |
| ROCm AOTriton | MIT | `LICENSE.aotriton` | `nix/aotriton-*.patch` narrow AOTriton's own build; the library is built separately and linked, not bundled |
| vibevoice.c, `dflash2` branch (Ar4ikov/vibevoice.c, `998aafe6cfb4b6960ef1ae66af347eae54d946d4`) | MIT | `LICENSE.vibevoice_c` | The DFlash2 proposal graph and cache contract in `src/vibevoice/hip/dflash*`; the CUDA/FP16 runtime is not used |
| Microsoft VibeVoice | MIT | `LICENSE.vibevoice` | `tests/vibevoice/fixtures/config.json` and `generation_config.json`, byte copies from microsoft/VibeVoice-ASR-HF; `tests/vibevoice/fixtures/PROVENANCE.json` names each copy's revision and SHA-256 |
| Gufo v0.45.0 (`3b440f2445c2901626220821dc0f0ebb7b6a52c1`), `src/families/qwen/text/tokenizer.*` | MIT | `LICENSE.gufo` | `src/common/qwen_tokenizer.*`, the byte-level BPE tokenizer for VibeVoice-ASR and dots.scribe, trimmed to the tokenizer.json pipeline those checkpoints ship |
| dots-studio/dots.scribe-mini and dots-studio/dots.scribe (revisions under Model weights) | Apache-2.0 | `LICENSE.dots` | `tests/dots/fixtures/{mini,omni}/config.json`, byte copies of each checkpoint's `config.json`; `tests/dots/fixtures/qwen3_asr/config.json` is the mini one with `max_position_embeddings` changed to 65536 |
| dots.scribe (studio-dots-ai/dots.scribe, `3caf5215cbf91f8b043c8113f6cac84de777b13b`) | Apache-2.0 | `LICENSE.dots` | The prompt wording, TM2S time markers, repetition guard, compact-JSON schema and transcript checks that `src/dots/{prompt,selector,transcript}.*` follow |
| nemoramo/speech.cpp 0.20.0 (`a25de98e03b7a4e26e3b46c58c22d773dc350401`), `src/families/qwen3-asr` | MIT | `LICENSE.speech_cpp` | The Mini (Qwen3-ASR) TM2S marker rule and prompt order that `src/dots/prompt.*` follow |
| mecattaf/hy-memory-gufo-extension (`2151c4b821497e2704c050d8c0ae3889dba348bf`), `src/hymemory` | Apache-2.0 | `LICENSE.hymemory` | The structure of the native BF16 QK-norm dense and MoE decoder that `src/dots/hip/text_decoder.cpp` follows |

## Model weights

None are bundled, and the build downloads none. `gufo model install
vibevoice-asr`, `dots-scribe-mini` or `dots-scribe` fetches them from the
revisions pinned in `models.lock.json`:

- **dots-studio/dots.scribe-mini** at
  `425a46947aa727bf9234daed0e4b4e8b45267dbf` and **dots-studio/dots.scribe**
  at `da006c31b7914f22cf35cc889d3ecd4ef5b40ca3`: Apache-2.0 according to their
  model cards and the LICENSE files in each repository (fine-tunes of
  Qwen3-ASR-1.7B and of the Qwen3-Omni-MoE thinker).

- **microsoft/VibeVoice-ASR-HF** at `f22241c2062b3b25272bf117397e03d73381037a`:
  MIT according to its model card; the repository has no LICENSE file.
- **Ar4ikov/VibeVoice-ASR-DFlash2-Drafter** at
  `795e2a5df698ecf54b99bd629aca50758d062be9` (the draft, installed by default
  and used only when passed to `--vibevoice-draft`): a community drafter, not a Microsoft release. The repository has no LICENSE file. Its
  model card (`README.md`, SHA-256
  `39435c8fe73f0c77ab124043539eea2673f8e00bfcf7416deea26a79b902293d` at that
  revision) declares `license: mit`. Gufo installs only the draft's
  `model.safetensors`: every component shares the model's directory, where the
  card's `README.md` would replace the target's. The card says it was trained on
  transcripts from an AWQ INT4 VibeVoice-ASR checkpoint. Here every emitted
  token is verified against the original BF16 model, so the draft changes
  speed, not output.

The license notes above are a reading of the upstream notices, not legal
review.
