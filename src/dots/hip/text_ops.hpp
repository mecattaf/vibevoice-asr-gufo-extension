// Derived from this repository's src/vibevoice/hip/{aot_attention.hip,
// text_ops.hip}, themselves derived from Gufo v0.41.0 Qwen3-ASR (MIT) and
// mecattaf/granite-gufo-extension (Apache-2.0, see LICENSE.granite).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "../../vibevoice/hip/device.hpp"

namespace gufo::models::dots::hip {

// AOTriton flash attention over a head-major BF16 KV cache owned here.
// Geometry (heads, key heads, layers) is a constructor argument; head_dim is
// 128. Q/K/V are float32 rows [rows x heads*128] and [rows x key_heads*128].
class Attention {
public:
  Attention(std::size_t capacity, std::size_t layers, std::size_t heads,
            std::size_t key_heads, std::size_t max_rows);
  ~Attention();
  void Run(const float* query, const float* key, const float* value,
           void* output_bf16, std::size_t rows, std::size_t start,
           std::size_t layer, hipStream_t stream);
  std::size_t Bytes() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Softmax over `experts` BF16-rounded router logits in float32, top `k` with
// the lowest index winning ties, renormalised, weights rounded to BF16.
void LaunchMoeRoute(const float* logits, std::uint32_t* index, float* weight,
                    std::size_t rows, std::uint32_t experts, std::uint32_t k,
                    hipStream_t stream);

// Single-token expert projection. Weights are packed [experts, rows, cols]
// BF16; slot s reads expert index[s] and activation x + s * x_stride and writes
// out[s * rows .. ].
void LaunchMoeGemv(const void* packed, const std::uint32_t* index,
                   const void* x_bf16, std::size_t x_stride, float* out,
                   std::uint32_t slots, std::uint32_t rows, std::uint32_t cols,
                   hipStream_t stream);

// update[r] = sum over slots in ascending expert index of
// bf16(bf16(down[s][r]) * weight[s]), rounded to BF16 after every addition.
void LaunchMoeCombine(const float* down, const float* weight,
                      const std::uint32_t* index, float* update,
                      std::uint32_t slots, std::size_t hidden,
                      hipStream_t stream);

// Prefill helpers. token[i] == UINT32_MAX is a zero padding row.
void LaunchGatherRows(const void* x_bf16, const std::uint32_t* token,
                      void* out_bf16, std::size_t count, std::size_t hidden,
                      hipStream_t stream);
void LaunchScatterAdd(const float* down, const std::uint32_t* token,
                      const float* weight, float* update, std::size_t count,
                      std::size_t hidden, hipStream_t stream);
// hidden[row[i]] = bf16(audio[source[i]]).
void LaunchScatterAudio(float* hidden, const float* audio,
                        const std::uint32_t* row, const std::uint32_t* source,
                        std::size_t count, std::size_t hidden_size,
                        hipStream_t stream);

}  // namespace gufo::models::dots::hip
