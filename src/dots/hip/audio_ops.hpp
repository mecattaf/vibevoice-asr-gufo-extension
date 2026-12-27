// Derived from Gufo v0.41.0 src/models/qwen3_asr/hip/audio_ops.hpp (MIT,
// Copyright (c) 2026 gufo contributors; see THIRD_PARTY_NOTICES.md), with the
// geometry made a runtime argument and attention windowed.
#pragma once

#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace gufo::models::dots::hip {

inline constexpr std::size_t kMelBins = 128;
inline constexpr std::size_t kFftSize = 400;
inline constexpr std::size_t kFrequencyBins = kFftSize / 2 + 1;
inline constexpr std::size_t kChunkFrames = 100;  // 2 * n_window
inline constexpr std::size_t kConvChannels = 480;
inline constexpr std::size_t kConvTime = 13;  // tokens of a 100-frame chunk
inline constexpr std::size_t kConvFlattened = kConvChannels * 16;
inline constexpr std::size_t kHeadDim = 64;

// Device constants of the frontend, built on the host once per model.
struct MelTables {
  const float* window;   // [400] periodic Hann
  const float* cosine;   // [400] cos(2 pi k / 400)
  const float* sine;     // [400] sin(2 pi k / 400)
  const float* filters;  // [201 x 128] Slaney mel bank
  const int* bands;      // [128 x 2] first and one-past-last nonzero bin
};

// Power log10 mel, frame-major [frames x 128], of the centered reflect-padded
// STFT of `samples` (zero-extended by the caller as needed). `max_key`
// receives the order-preserving key of the largest value; clear it to zero.
void LaunchLogMel(const float* pcm, std::size_t samples, std::size_t frames,
                  const MelTables& tables, float* log_mel,
                  std::uint32_t* max_key, hipStream_t stream);
// Whisper normalization into BF16 chunks [count, 128, 100], zero after
// `frames`, for chunks first .. first + count.
void LaunchChunkLogMel(const float* log_mel, const std::uint32_t* max_key,
                       void* output_bfloat16, std::size_t frames,
                       std::size_t first, std::size_t count,
                       hipStream_t stream);
// The same normalization as float32 mel-major [128 x frames] (trace only).
void LaunchNormalizedMel(const float* log_mel, const std::uint32_t* max_key,
                         float* output, std::size_t frames, hipStream_t stream);

void LaunchPackConvolutionWeights(const void* input, void* output,
                                  hipStream_t stream);
// A 3x3 convolution of stride two, its bias and the GELU after it.
void LaunchConvolution3x3(const void* input, const void* weight,
                          const void* bias, void* output, std::size_t chunks,
                          std::size_t input_channels, std::size_t height,
                          std::size_t width, hipStream_t stream);
void LaunchConvOutputLayout(const void* input_bfloat16, void* output_bfloat16,
                            std::size_t chunks, hipStream_t stream);
// hidden = bf16(bf16(projected) + bf16(sinusoid[row % 13])) for `rows` rows.
void LaunchAddPosition(const float* projected, float* output, std::size_t rows,
                       std::size_t hidden, hipStream_t stream);
void LaunchLayerNormToBfloat16(const float* input, const void* weight_bfloat16,
                               const void* bias_bfloat16, void* output_bfloat16,
                               std::size_t rows, std::size_t columns,
                               float epsilon, hipStream_t stream);
void LaunchBiasRoundBfloat16(float* values, const void* bias_bfloat16,
                             std::size_t rows, std::size_t columns,
                             hipStream_t stream);
// residual += update + bias, rounding both sums to BF16.
void LaunchBiasedResidualAddBfloat16(float* residual, const float* update,
                                     const void* bias_bfloat16,
                                     std::size_t rows, std::size_t columns,
                                     hipStream_t stream);
void LaunchBiasGeluToBfloat16(const float* input, const void* bias_bfloat16,
                              void* output_bfloat16, std::size_t rows,
                              std::size_t columns, hipStream_t stream);

// BF16 values holding the split heads of `tokens` at width heads * 64.
[[nodiscard]] constexpr std::size_t AttentionHeadsSize(std::size_t tokens,
                                                       std::size_t heads) {
  return 3U * heads * kHeadDim * ((tokens + 7U) / 8U * 8U);
}
// Adds the biases to the query, key and value projections, rounds to BF16 and
// stores head by head: queries and keys [head, token, 64], values
// [head, token / 8, 64, token % 8], zero after the last token.
void LaunchSplitAttentionHeads(
    const std::array<const float*, 3>& projections,
    const std::array<const void*, 3>& biases_bfloat16, void* heads_bfloat16,
    std::size_t tokens, std::size_t heads, hipStream_t stream);
// Attention of every token to the tokens of its window of `window` tokens
// (a multiple of 8), the block-diagonal mask the upstream cu_seqlens build.
void LaunchSelfAttention(const void* heads_bfloat16, void* output_bfloat16,
                         std::size_t tokens, std::size_t heads,
                         std::size_t window, hipStream_t stream);
void LaunchAllFinite(const float* values, std::size_t count,
                     std::uint32_t* finite, hipStream_t stream);

}  // namespace gufo::models::dots::hip
