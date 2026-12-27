#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>

#include "../../vibevoice/hip/device.hpp"
#include "../config.hpp"

namespace gufo::models::dots::hip {

// Qwen3 decoder (QK norm, 1-D RoPE), BF16 weights and KV. Dense feed-forward
// when config.experts is zero, else the 128-expert MoE block of the Omni
// thinker. Tensors live under thinker.model.* and thinker.lm_head.weight.
class TextDecoder {
public:
  TextDecoder(std::shared_ptr<vibevoice::hip::DeviceWeights> weights,
              const TextConfig& config, std::size_t context);
  ~TextDecoder();
  // Starts a new sequence at position zero. `audio` is device float32
  // [audio_tokens x hidden], scattered in order over `audio_token` positions;
  // the counts must agree. Returns the last row's logits in host memory
  // [vocabulary], valid until the next call. Polls `cancelled` per chunk and
  // throws std::runtime_error when it returns true.
  std::span<const float> Prefill(std::span<const std::uint32_t> prompt,
                                 std::uint32_t audio_token, const float* audio,
                                 std::size_t audio_tokens,
                                 const std::function<bool()>& cancelled);
  // Appends one token and returns the next logits row, same lifetime.
  std::span<const float> Step(std::uint32_t token);
  // Rows per prefill chunk, 1..1024 (default 1024). Chunking must not change
  // the result; tests use it to check that.
  void SetPrefillChunk(std::size_t rows);
  std::size_t position() const;
  std::size_t ResidentBytes() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::dots::hip
