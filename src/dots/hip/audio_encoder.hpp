#pragma once

#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "../../vibevoice/hip/device.hpp"
#include "../config.hpp"

namespace gufo::models::dots::hip {

struct AudioTrace {
  std::vector<float> mel, convolution, projected;
};

// Log-mel frontend plus the Qwen3 audio tower, for 24x1024 (16 heads) and
// 32x1280 (20 heads). Tensors live under thinker.audio_tower.*.
class AudioEncoder {
public:
  AudioEncoder(std::shared_ptr<vibevoice::hip::DeviceWeights> weights,
               const ModelConfig& config);
  ~AudioEncoder();
  // Returns device-resident float32 [tokens() x audio.output], valid until the
  // next call; the stream is synchronized. tokens() == AudioTokenCount(...).
  const float* Encode(std::span<const float> pcm16k,
                      const std::function<bool()>& cancelled,
                      AudioTrace* trace = nullptr);
  std::size_t tokens() const;
  // Default false: attention runs inside windows of 13 * n_window_infer /
  // (2 * n_window) tokens (104), the cu_seqlens blocks of the upstream
  // flash-attention path. True attends over all tokens, which is what
  // Transformers' sdpa and eager paths compute (they ignore cu_seqlens), so
  // the two differ for audio longer than 8.32 s. Parity checks against
  // Transformers output use true; 20-minute audio is cheap only windowed.
  void SetFullAttention(bool full);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::dots::hip
