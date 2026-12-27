// Derived from Gufo v0.41.0 src/models/dots/hip/{audio_ops,convolution}.hip
// (MIT, Copyright (c) 2026 gufo contributors; see THIRD_PARTY_NOTICES.md).
// Changes: width and head count are arguments, attention is windowed, and the
// log-mel frontend runs on the device.
#include "audio_ops.hpp"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace gufo::models::dots::hip {
namespace {

constexpr std::size_t kThreads = 256;
constexpr std::size_t kHop = 160;
constexpr int kDim = 64;

std::size_t Blocks(std::size_t elements) {
  return (elements + kThreads - 1U) / kThreads;
}

// Orders floats as unsigned integers so that atomicMax finds the largest.
__device__ __forceinline__ unsigned OrderedKey(float value) {
  const unsigned bits = __float_as_uint(value);
  return (bits & 0x80000000U) != 0U ? ~bits : bits | 0x80000000U;
}

__device__ __forceinline__ float FromOrderedKey(unsigned key) {
  return __uint_as_float((key & 0x80000000U) != 0U ? key & 0x7FFFFFFFU : ~key);
}

// One block per STFT frame. The reflected, Hann-windowed 400-point DFT is
// summed directly in float32 (the twiddles come from a 400-entry table), then
// the Slaney bank and log10 with the 1e-10 floor, as WhisperFeatureExtractor.
__global__ __launch_bounds__(256) void LogMelKernel(
    const float* __restrict__ pcm, int samples, const float* __restrict__ window,
    const float* __restrict__ cosine, const float* __restrict__ sine,
    const float* __restrict__ filters, const int* __restrict__ bands,
    float* __restrict__ log_mel, std::uint32_t* __restrict__ max_key) {
  __shared__ float x[kFftSize];
  __shared__ float table[2][kFftSize];
  __shared__ float power[kFrequencyBins];
  __shared__ float reduction[kMelBins];
  const int frame = blockIdx.x, thread = threadIdx.x;
  for (int i = thread; i < static_cast<int>(kFftSize); i += blockDim.x) {
    int source = frame * static_cast<int>(kHop) + i - static_cast<int>(kFftSize / 2);
    if (source < 0) {
      source = -source;
    } else if (source >= samples) {
      source = 2 * (samples - 1) - source;
    }
    x[i] = window[i] * pcm[source];
    table[0][i] = cosine[i];
    table[1][i] = sine[i];
  }
  __syncthreads();
  if (thread < static_cast<int>(kFrequencyBins)) {
    float real = 0.0F, imaginary = 0.0F;
    int phase = 0;
    for (int i = 0; i < static_cast<int>(kFftSize); ++i) {
      real = fmaf(x[i], table[0][phase], real);
      imaginary = fmaf(x[i], table[1][phase], imaginary);
      phase += thread;
      if (phase >= static_cast<int>(kFftSize)) {
        phase -= static_cast<int>(kFftSize);
      }
    }
    power[thread] = real * real + imaginary * imaginary;
  }
  __syncthreads();
  if (thread < static_cast<int>(kMelBins)) {
    float sum = 0.0F;
    for (int bin = bands[2 * thread]; bin < bands[2 * thread + 1]; ++bin) {
      sum = fmaf(filters[bin * kMelBins + thread], power[bin], sum);
    }
    const float value = log10f(fmaxf(sum, 1.0e-10F));
    log_mel[static_cast<std::size_t>(frame) * kMelBins + thread] = value;
    reduction[thread] = value;
  }
  __syncthreads();
  for (int stride = static_cast<int>(kMelBins) / 2; stride != 0; stride >>= 1) {
    if (thread < stride) {
      reduction[thread] = fmaxf(reduction[thread], reduction[thread + stride]);
    }
    __syncthreads();
  }
  if (thread == 0) {
    atomicMax(max_key, OrderedKey(reduction[0]));
  }
}

// (max(value, maximum - 8) + 4) / 4, the last steps of Whisper's extractor.
__device__ __forceinline__ float Normalize(float value, float maximum) {
  return (fmaxf(value, maximum - 8.0F) + 4.0F) / 4.0F;
}

__global__ void ChunkLogMelKernel(const float* log_mel,
                                  const std::uint32_t* max_key,
                                  hip_bfloat16* output, std::size_t frames,
                                  std::size_t first, std::size_t elements) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) {
    return;
  }
  const std::size_t time = index % kChunkFrames;
  const std::size_t remaining = index / kChunkFrames;
  const std::size_t mel = remaining % kMelBins;
  const std::size_t chunk = remaining / kMelBins;
  const std::size_t source_time = (first + chunk) * kChunkFrames + time;
  output[index] = hip_bfloat16(
      source_time < frames
          ? Normalize(log_mel[source_time * kMelBins + mel],
                      FromOrderedKey(*max_key))
          : 0.0F);
}

__global__ void NormalizedMelKernel(const float* log_mel,
                                    const std::uint32_t* max_key, float* output,
                                    std::size_t frames, std::size_t elements) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < elements) {
    output[index] = Normalize(
        log_mel[(index % frames) * kMelBins + index / frames],
        FromOrderedKey(*max_key));
  }
}
__global__ void ConvOutputLayoutKernel(const hip_bfloat16* input,
                                       hip_bfloat16* output,
                                       unsigned elements) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= elements) {
    return;
  }
  constexpr unsigned kRow = kConvFlattened;
  constexpr unsigned kTime = kConvTime;
  const unsigned row = index / kRow;
  output[index] =
      input[(row / kTime * kRow + index % kRow) * kTime + row % kTime];
}

__device__ float Position(std::size_t time, std::size_t column,
                          std::size_t hidden) {
  const float log_increment =
      9.210340371976184F / static_cast<float>(hidden / 2U - 1U);
  const std::size_t frequency = column % (hidden / 2U);
  const float inverse_timescale =
      expf(-log_increment * static_cast<float>(frequency));
  const float phase = static_cast<float>(time) * inverse_timescale;
  return column < hidden / 2U ? sinf(phase) : cosf(phase);
}

// Only the last chunk can be shorter than `kConvTime` tokens, so its padding is
// all that `elements` leaves out.
__global__ void AddPositionKernel(const float* projected, float* output,
                                  unsigned elements, unsigned columns) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= elements) {
    return;
  }
  const float linear = static_cast<float>(hip_bfloat16(projected[index]));
  const float position = static_cast<float>(hip_bfloat16(
      Position(index / columns % kConvTime, index % columns, columns)));
  output[index] = static_cast<float>(hip_bfloat16(linear + position));
}

__global__ void LayerNormToBfloat16Kernel(const float* input,
                                          const hip_bfloat16* weight,
                                          const hip_bfloat16* bias,
                                          hip_bfloat16* output,
                                          std::size_t columns, float epsilon) {
  const std::size_t row = blockIdx.x;
  extern __shared__ float scratch[];
  float sum = 0.0F;
  float square_sum = 0.0F;
  for (std::size_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    const float value = input[row * columns + column];
    sum += value;
    square_sum = fmaf(value, value, square_sum);
  }
  scratch[threadIdx.x] = sum;
  scratch[blockDim.x + threadIdx.x] = square_sum;
  __syncthreads();
  for (std::size_t stride = blockDim.x / 2U; stride != 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      scratch[threadIdx.x] += scratch[threadIdx.x + stride];
      scratch[blockDim.x + threadIdx.x] +=
          scratch[blockDim.x + threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float mean = scratch[0] / static_cast<float>(columns);
  const float variance = fmaxf(
      scratch[blockDim.x] / static_cast<float>(columns) - mean * mean, 0.0F);
  const float inverse_std = rsqrtf(variance + epsilon);
  for (std::size_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    const std::size_t index = row * columns + column;
    output[index] = hip_bfloat16(((input[index] - mean) * inverse_std) *
                                     static_cast<float>(weight[column]) +
                                 static_cast<float>(bias[column]));
  }
}

__global__ void BiasRoundBfloat16Kernel(float* values, const hip_bfloat16* bias,
                                        unsigned elements, unsigned columns) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < elements) {
    values[index] = static_cast<float>(hip_bfloat16(
        values[index] + static_cast<float>(bias[index % columns])));
  }
}

__global__ void BiasedResidualAddBfloat16Kernel(float* residual,
                                                const float* update,
                                                const hip_bfloat16* bias,
                                                unsigned elements,
                                                unsigned columns) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < elements) {
    const float biased = static_cast<float>(hip_bfloat16(
        update[index] + static_cast<float>(bias[index % columns])));
    residual[index] =
        static_cast<float>(hip_bfloat16(residual[index] + biased));
  }
}

__global__ void BiasGeluToBfloat16Kernel(const float* input,
                                         const hip_bfloat16* bias,
                                         hip_bfloat16* output,
                                         unsigned elements, unsigned columns) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= elements) {
    return;
  }
  const float biased = static_cast<float>(
      hip_bfloat16(input[index] + static_cast<float>(bias[index % columns])));
  constexpr float kInverseSqrtTwo = 0.70710678118654752440F;
  output[index] =
      hip_bfloat16(0.5F * biased * (1.0F + erff(biased * kInverseSqrtTwo)));
}

/// Tokens of a value one thread reads at once.
constexpr int kValueTokens = 8;

using Words = __attribute__((ext_vector_type(4))) unsigned;
/// Uniform loads from this address space always take the scalar cache.
using ScalarWord = __attribute__((address_space(4))) unsigned;

/// The BF16 value at `index` of consecutive ones, as FP32.
__device__ __forceinline__ float Widen(unsigned pair, int index) {
  return __uint_as_float(index % 2 == 0 ? pair << 16U : pair & 0xFFFF0000U);
}

__device__ __forceinline__ std::uint16_t Round(float value) {
  return hip_bfloat16(value).data;
}

/// Keeps the instructions before this ahead of the ones after it.
__device__ __forceinline__ void Fence() {
  __builtin_amdgcn_sched_barrier(0);
}

/// Hides where a uniform value comes from, so it is computed once, in a scalar
/// register, where this stands.
template<typename T>
__device__ __forceinline__ void Pin([[maybe_unused]] T& value) {
#if defined(__HIP_DEVICE_COMPILE__)
  asm volatile("" : "+s"(value));
#endif
}

/// Has `value` computed here. Without it the compiler sinks a chain of
/// products to its use and keeps all the inputs in registers until then.
__device__ __forceinline__ void Finish([[maybe_unused]] float& value) {
#if defined(__HIP_DEVICE_COMPILE__)
  asm volatile("" : "+v"(value));
#endif
}

__global__ __launch_bounds__(kDim) void SplitAttentionHeadsKernel(
    const float* __restrict__ query, const float* __restrict__ key,
    const float* __restrict__ value,
    const hip_bfloat16* __restrict__ query_bias,
    const hip_bfloat16* __restrict__ key_bias,
    const hip_bfloat16* __restrict__ value_bias,
    std::uint16_t* __restrict__ output, int tokens) {
  const int thread = threadIdx.x;
  const int head = blockIdx.x;
  const int column = head * kDim + thread;
  const std::size_t hidden = static_cast<std::size_t>(gridDim.x) * kDim;
  const std::size_t matrix =
      static_cast<std::size_t>(gridDim.y) * kValueTokens * hidden;
  const float biases[]{static_cast<float>(query_bias[column]),
                       static_cast<float>(key_bias[column]),
                       static_cast<float>(value_bias[column])};
  Words values{};
#pragma unroll
  for (int index = 0; index < kValueTokens; ++index) {
    const int token = blockIdx.y * kValueTokens + index;
    if (token < tokens) {
      const std::size_t source =
          static_cast<std::size_t>(token) * hidden + column;
      const std::size_t target =
          (static_cast<std::size_t>(head) * tokens + token) * kDim + thread;
      output[target] = Round(query[source] + biases[0]);
      output[matrix + target] = Round(key[source] + biases[1]);
      values[index / 2] |=
          static_cast<unsigned>(Round(value[source] + biases[2]))
          << (index % 2 * 16);
    }
  }
  reinterpret_cast<Words*>(
      output +
      2U * matrix)[(static_cast<std::size_t>(head) * gridDim.y + blockIdx.y) *
                       kDim +
                   thread] = values;
}

// Scores `Queries` consecutive queries of one head against every key. Scalar
// registers hand the queries to all threads and each thread keeps its key for
// all of them, so one read of the keys serves a group of queries. Every sum has
// a single accumulator and runs in ascending order, over the dimensions of a
// score and over the tokens of a context. The exponentials are summed per
// thread, 64 tokens apart, and then pairwise.
template<int Queries>
__global__ __launch_bounds__(kDim) void SelfAttentionKernel(
    const std::uint16_t* __restrict__ heads, std::uint16_t* __restrict__ output,
    int total, int window) {
  const int thread = threadIdx.x;
  const int head = blockIdx.y;
  const int first = blockIdx.x * Queries;
  // The window of these queries; `window` is a multiple of 8 and of Queries,
  // so a group of queries never straddles two windows.
  const int begin = first / window * window;
  const int tokens = min(window, total - begin);
  const int length = (tokens + kDim - 1) / kDim * kDim;
  const int total_groups = (total + kValueTokens - 1) / kValueTokens;
  const std::size_t hidden = static_cast<std::size_t>(gridDim.y) * kDim;
  const std::size_t matrix =
      static_cast<std::size_t>(total_groups) * kValueTokens * hidden;
  const int value_groups = (tokens + kValueTokens - 1) / kValueTokens;
  const std::size_t head_begin = static_cast<std::size_t>(head) * total;
  extern __shared__ __align__(16) unsigned char shared[];
  auto* reduction = reinterpret_cast<float*>(shared);
  auto* scores =
      reinterpret_cast<std::uint16_t*>(reduction + Queries * kDim);

  const auto queries =
      reinterpret_cast<std::uintptr_t>(heads + (head_begin + first) * kDim);
  float maximum[Queries];
#pragma unroll
  for (int query = 0; query < Queries; ++query) {
    maximum[query] = -INFINITY;
  }
  for (int base = 0; base < tokens; base += kDim) {
    // There are not enough scalar registers to read the queries once.
    auto near = reinterpret_cast<const ScalarWord*>(queries);
    Pin(near);
    const auto* row = reinterpret_cast<const Words*>(
        heads + matrix +
        (head_begin + begin + min(base + thread, tokens - 1)) * kDim);
    Words key[kDim / 8];
#pragma unroll
    for (int group = 0; group < kDim / 8; ++group) {
      key[group] = row[group];
    }
    float dot[Queries]{};
#pragma unroll
    for (int group = 0; group < kDim / 8; ++group) {
      unsigned words[Queries][4];
      Fence();
#pragma unroll
      for (int query = 0; query < Queries; ++query) {
#pragma unroll
        for (int word = 0; word < 4; ++word) {
          words[query][word] = near[query * (kDim / 2) + group * 4 + word];
        }
      }
      // Odd queries run one dimension behind the even ones: two multiply-adds
      // issue together only when they read different registers.
#pragma unroll
      for (int step = 0; step < 9; ++step) {
        float left[Queries];
        Fence();
#pragma unroll
        for (int query = 0; query < Queries; ++query) {
          const int index = step - query % 2;
          if (index >= 0 && index < 8) {
            left[query] = Widen(words[query][index / 2], index);
            Pin(left[query]);
          }
        }
        Fence();
#pragma unroll
        for (int query = 0; query < Queries; ++query) {
          const int index = step - query % 2;
          if (index >= 0 && index < 8) {
            dot[query] = __builtin_fmaf(
                left[query], Widen(key[group][index / 2], index), dot[query]);
          }
        }
      }
    }
#pragma unroll
    for (int query = 0; query < Queries; ++query) {
      Finish(dot[query]);
    }
#pragma unroll
    for (int query = 0; query < Queries; ++query) {
      const hip_bfloat16 score(static_cast<float>(hip_bfloat16(dot[query])) /
                               8.0F);
      scores[query * length + base + thread] = score.data;
      maximum[query] = fmaxf(maximum[query], static_cast<float>(score));
    }
  }

  const auto reduce = [=](float (&values)[Queries],
                          auto combine) __attribute__((always_inline)) {
#pragma unroll
    for (int query = 0; query < Queries; ++query) {
      reduction[query * kDim + thread] = values[query];
    }
    __syncthreads();
    for (int stride = kDim / 2; stride != 0; stride >>= 1) {
      if (thread < stride) {
#pragma unroll
        for (int query = 0; query < Queries; ++query) {
          float* slot = reduction + query * kDim + thread;
          *slot = combine(slot[0], slot[stride]);
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int query = 0; query < Queries; ++query) {
      values[query] = reduction[query * kDim];
    }
    // Every wave reads the results before the next reduction stores its values.
    __syncthreads();
  };
  reduce(maximum, [](float left, float right) __attribute__((always_inline)) {
    return fmaxf(left, right);
  });
  const auto exponential = [=](int query,
                               int token) __attribute__((always_inline)) {
    return expf(Widen(scores[query * length + token], 0) - maximum[query]);
  };
  float sum[Queries]{};
  for (int token = thread; token < tokens; token += kDim) {
#pragma unroll
    for (int query = 0; query < Queries; ++query) {
      sum[query] += exponential(query, token);
    }
  }
  reduce(sum, [](float left, float right)
                  __attribute__((always_inline)) { return left + right; });
  for (int token = thread; token < length; token += kDim) {
#pragma unroll
    for (int query = 0; query < Queries; ++query) {
      scores[query * length + token] =
          token < tokens ? Round(exponential(query, token) / sum[query]) : 0U;
    }
  }
  __syncthreads();

  const auto* value = reinterpret_cast<const Words*>(heads + 2U * matrix) +
                      (static_cast<std::size_t>(head) * total_groups +
                       begin / kValueTokens) *
                          kDim +
                      thread;
  float context[Queries]{};
  for (int group = 0; group < value_groups; ++group) {
    const Words right = value[group * kDim];
#pragma unroll
    for (int query = 0; query < Queries; ++query) {
      const Words left = *reinterpret_cast<const Words*>(
          scores + query * length + group * kValueTokens);
#pragma unroll
      for (int index = 0; index < kValueTokens; ++index) {
        context[query] =
            __builtin_fmaf(Widen(left[index / 2], index),
                           Widen(right[index / 2], index), context[query]);
      }
    }
  }
#pragma unroll
  for (int query = 0; query < Queries; ++query) {
    if (first + query < total) {
      output[static_cast<std::size_t>(first + query) * hidden +
             head * kDim + thread] = Round(context[query]);
    }
  }
}

__global__ void AllFiniteKernel(const float* values, std::size_t count,
                                std::uint32_t* finite) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count && !isfinite(values[index])) {
    atomicExch(finite, 0U);
  }
}


using B = hip_bfloat16;
using Fragment = __attribute__((ext_vector_type(16))) short;
using Accumulator = __attribute__((ext_vector_type(8))) float;

__device__ Fragment LoadFragment(const unsigned short* source) {
  union {
    Fragment fragment;
    uint4 words[2];
  } value;
  value.words[0] = *reinterpret_cast<const uint4*>(source);
  value.words[1] = *reinterpret_cast<const uint4*>(source + 8);
  return value.fragment;
}

/// Adds the bias to a sum and applies GELU, rounding every step to BF16.
__device__ B Activate(float sum, B bias) {
  const float value = static_cast<float>(
      B(static_cast<float>(B(sum)) + static_cast<float>(bias)));
  constexpr float kInverseSqrtTwo = 0.70710678118654752440F;
  return B(0.5F * value * (1.0F + erff(value * kInverseSqrtTwo)));
}

__global__ void PackWeights(const unsigned short* source,
                            unsigned short* output) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  constexpr unsigned kElements = 480 * 480 * 9;
  if (index < kElements) {
    const unsigned k = index / (480 * 16) * 16 + index % 16;
    const unsigned channel = index / 16 % 480;
    output[index] = source[channel * (480 * 9) + k];
  }
}

// NCHW, 3x3, stride two, one zero-padding pixel. Zero-pad the nine
// products to one WMMA instruction, preserving the matrix accumulation used
// by the BF16 checkpoint teacher while sharing each input across channels.
__global__ __launch_bounds__(128) void FirstConvolution(
    const unsigned short* input, const unsigned short* weight, const B* bias,
    B* output) {
  constexpr int Pixels = 64 * 50, M = 96, N = 64;
  const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  const int channel0 = blockIdx.x * M, pixel0 = blockIdx.y * N;
  input += std::size_t(blockIdx.z) * 128 * 100;
  output += std::size_t(blockIdx.z) * 480 * Pixels;
  Fragment a[3];
#pragma unroll
  for (int m = 0; m < 3; ++m) {
    a[m] = {};
    const int channel = channel0 + (wave / 2 * 3 + m) * 16 + lane % 16;
#pragma unroll
    for (int k = 0; k < 9; ++k)
      a[m][k] = weight[channel * 9 + k];
  }
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    Fragment b{};
    const int pixel = pixel0 + (wave % 2 * 2 + n) * 16 + lane % 16;
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      const int y = pixel / 50 * 2 - 1 + k / 3;
      const int x = pixel % 50 * 2 - 1 + k % 3;
      if (pixel < Pixels && y >= 0 && y < 128 && x >= 0 && x < 100)
        b[k] = input[y * 100 + x];
    }
#pragma unroll
    for (int m = 0; m < 3; ++m) {
      const auto sum =
          __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[m], b, Accumulator{});
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int channel =
            channel0 + (wave / 2 * 3 + m) * 16 + 2 * i + lane / 16;
        if (pixel < Pixels)
          output[channel * Pixels + pixel] = Activate(sum[i], bias[channel]);
      }
    }
  }
}

// Match the teacher's BF16 GEMM accumulation: 128-pixel tiles rotate the
// channel/tap reduction by 128 products, wrapping at K=4320. A fixed starting
// channel changes rounding in every tile after the first. Weights are packed
// losslessly once; im2col stays in LDS instead of a full device tensor.
template<int Height, int Width, int M, int N, int WM, int WN>
__global__ __launch_bounds__(WM * WN *
                             32) void Convolution(const unsigned short* input,
                                                  const unsigned short* weight,
                                                  const B* bias, B* output) {
  constexpr int C = 16, K = C * 9, T = WM * WN * 32;
  constexpr int OH = (Height + 1) / 2, OW = (Width + 1) / 2, Pixels = OH * OW;
  constexpr int MR = M / (16 * WM), NR = N / (16 * WN);
  __shared__ __align__(16) unsigned short tile[N][K + 8];
  const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const int channel0 = blockIdx.x * M, pixel0 = blockIdx.y * N;
  input += std::size_t(blockIdx.z) * 480 * Height * Width;
  output += std::size_t(blockIdx.z) * 480 * Pixels;
  Accumulator acc[MR][NR]{};
  for (int cbase = 0; cbase < 480; cbase += C) {
    for (int i = tid; i < N * K; i += T) {
      const int p = i % N, k = i / N, pixel = pixel0 + p;
      const int reduction = (pixel0 / 128 * 128 + cbase * 9 + k) % (480 * 9);
      const int y = pixel / OW * 2 - 1 + (reduction % 9) / 3;
      const int x = pixel % OW * 2 - 1 + reduction % 3;
      tile[p][k] = pixel < Pixels && y >= 0 && y < Height && x >= 0 && x < Width
                       ? input[(reduction / 9 * Height + y) * Width + x]
                       : 0;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < K; k += 16) {
      Fragment a[MR];
#pragma unroll
      for (int m = 0; m < MR; ++m) {
        const int r = channel0 + (wave / WN * MR + m) * 16 + lane % 16;
        a[m] = LoadFragment(
            weight +
            std::size_t(((pixel0 / 128 * 128 + cbase * 9 + k) % (480 * 9)) /
                        16) *
                480 * 16 +
            r * 16);
      }
#pragma unroll
      for (int n = 0; n < NR; ++n) {
        const auto b =
            LoadFragment(tile[(wave % WN * NR + n) * 16 + lane % 16] + k);
#pragma unroll
        for (int m = 0; m < MR; ++m)
          acc[m][n] =
              __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b, a[m], acc[m][n]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    __syncthreads();
  }
#pragma unroll
  for (int m = 0; m < MR; ++m)
#pragma unroll
    for (int n = 0; n < NR; ++n)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int p = pixel0 + (wave % WN * NR + n) * 16 + 2 * i + lane / 16;
        const int r = channel0 + (wave / WN * MR + m) * 16 + lane % 16;
        if (p < Pixels)
          output[r * Pixels + p] = Activate(acc[m][n][i], bias[r]);
      }
}

}  // namespace

void LaunchLogMel(const float* pcm, std::size_t samples, std::size_t frames,
                  const MelTables& tables, float* log_mel,
                  std::uint32_t* max_key, hipStream_t stream) {
  hipLaunchKernelGGL(LogMelKernel, dim3(frames), dim3(kThreads), 0, stream, pcm,
                     static_cast<int>(samples), tables.window, tables.cosine,
                     tables.sine, tables.filters, tables.bands, log_mel,
                     max_key);
}

void LaunchChunkLogMel(const float* log_mel, const std::uint32_t* max_key,
                       void* output_bfloat16, std::size_t frames,
                       std::size_t first, std::size_t count,
                       hipStream_t stream) {
  const std::size_t elements = count * kMelBins * kChunkFrames;
  hipLaunchKernelGGL(ChunkLogMelKernel, dim3(Blocks(elements)), dim3(kThreads),
                     0, stream, log_mel, max_key,
                     static_cast<hip_bfloat16*>(output_bfloat16), frames, first,
                     elements);
}

void LaunchNormalizedMel(const float* log_mel, const std::uint32_t* max_key,
                         float* output, std::size_t frames,
                         hipStream_t stream) {
  const std::size_t elements = frames * kMelBins;
  hipLaunchKernelGGL(NormalizedMelKernel, dim3(Blocks(elements)),
                     dim3(kThreads), 0, stream, log_mel, max_key, output, frames,
                     elements);
}

void LaunchConvOutputLayout(const void* input_bfloat16, void* output_bfloat16,
                            std::size_t chunks, hipStream_t stream) {
  const std::size_t elements = chunks * kConvTime * kConvFlattened;
  hipLaunchKernelGGL(ConvOutputLayoutKernel, dim3(Blocks(elements)),
                     dim3(kThreads), 0, stream,
                     static_cast<const hip_bfloat16*>(input_bfloat16),
                     static_cast<hip_bfloat16*>(output_bfloat16),
                     static_cast<unsigned>(elements));
}

void LaunchAddPosition(const float* projected, float* output, std::size_t rows,
                       std::size_t hidden, hipStream_t stream) {
  const std::size_t elements = rows * hidden;
  hipLaunchKernelGGL(AddPositionKernel, dim3(Blocks(elements)), dim3(kThreads),
                     0, stream, projected, output,
                     static_cast<unsigned>(elements),
                     static_cast<unsigned>(hidden));
}

void LaunchLayerNormToBfloat16(const float* input, const void* weight_bfloat16,
                               const void* bias_bfloat16, void* output_bfloat16,
                               std::size_t rows, std::size_t columns,
                               float epsilon, hipStream_t stream) {
  hipLaunchKernelGGL(LayerNormToBfloat16Kernel, dim3(rows), dim3(kThreads),
                     2U * kThreads * sizeof(float), stream, input,
                     static_cast<const hip_bfloat16*>(weight_bfloat16),
                     static_cast<const hip_bfloat16*>(bias_bfloat16),
                     static_cast<hip_bfloat16*>(output_bfloat16), columns,
                     epsilon);
}

void LaunchBiasRoundBfloat16(float* values, const void* bias_bfloat16,
                             std::size_t rows, std::size_t columns,
                             hipStream_t stream) {
  const std::size_t elements = rows * columns;
  hipLaunchKernelGGL(
      BiasRoundBfloat16Kernel, dim3(Blocks(elements)), dim3(kThreads), 0,
      stream, values, static_cast<const hip_bfloat16*>(bias_bfloat16),
      static_cast<unsigned>(elements), static_cast<unsigned>(columns));
}

void LaunchBiasedResidualAddBfloat16(float* residual, const float* update,
                                     const void* bias_bfloat16,
                                     std::size_t rows, std::size_t columns,
                                     hipStream_t stream) {
  const std::size_t elements = rows * columns;
  hipLaunchKernelGGL(BiasedResidualAddBfloat16Kernel, dim3(Blocks(elements)),
                     dim3(kThreads), 0, stream, residual, update,
                     static_cast<const hip_bfloat16*>(bias_bfloat16),
                     static_cast<unsigned>(elements),
                     static_cast<unsigned>(columns));
}

void LaunchBiasGeluToBfloat16(const float* input, const void* bias_bfloat16,
                              void* output_bfloat16, std::size_t rows,
                              std::size_t columns, hipStream_t stream) {
  const std::size_t elements = rows * columns;
  hipLaunchKernelGGL(
      BiasGeluToBfloat16Kernel, dim3(Blocks(elements)), dim3(kThreads), 0,
      stream, input, static_cast<const hip_bfloat16*>(bias_bfloat16),
      static_cast<hip_bfloat16*>(output_bfloat16),
      static_cast<unsigned>(elements), static_cast<unsigned>(columns));
}

void LaunchSplitAttentionHeads(
    const std::array<const float*, 3>& projections,
    const std::array<const void*, 3>& biases_bfloat16, void* heads_bfloat16,
    std::size_t tokens, std::size_t heads, hipStream_t stream) {
  hipLaunchKernelGGL(
      SplitAttentionHeadsKernel,
      dim3(heads, (tokens + kValueTokens - 1U) / kValueTokens), dim3(kDim), 0,
      stream, projections[0], projections[1], projections[2],
      static_cast<const hip_bfloat16*>(biases_bfloat16[0]),
      static_cast<const hip_bfloat16*>(biases_bfloat16[1]),
      static_cast<const hip_bfloat16*>(biases_bfloat16[2]),
      static_cast<std::uint16_t*>(heads_bfloat16), static_cast<int>(tokens));
}

void LaunchSelfAttention(const void* heads_bfloat16, void* output_bfloat16,
                         std::size_t tokens, std::size_t heads,
                         std::size_t window, hipStream_t stream) {
  constexpr std::size_t kMaxShared = 64U * 1024U;
  if (window == 0U || window % 8U != 0U || window % 4U != 0U) {
    throw std::invalid_argument("dots audio attention window is not aligned");
  }
  const std::size_t span = std::min(window, tokens);
  const std::size_t length = (span + kDim - 1U) / kDim * kDim;
  const auto launch = [&]<int Queries>() {
    const std::size_t shared =
        Queries * (kDim * sizeof(float) + length * sizeof(std::uint16_t));
    if (shared > kMaxShared) {
      return false;
    }
    hipLaunchKernelGGL(
        SelfAttentionKernel<Queries>,
        dim3((tokens + Queries - 1U) / Queries, heads), dim3(kDim), shared,
        stream, static_cast<const std::uint16_t*>(heads_bfloat16),
        static_cast<std::uint16_t*>(output_bfloat16), static_cast<int>(tokens),
        static_cast<int>(window));
    return true;
  };
  if (!launch.template operator()<4>() && !launch.template operator()<1>()) {
    throw std::invalid_argument("dots audio attention window is too long");
  }
}

void LaunchAllFinite(const float* values, std::size_t count,
                     std::uint32_t* finite, hipStream_t stream) {
  if (count == 0U) {
    return;
  }
  hipLaunchKernelGGL(AllFiniteKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, values, count, finite);
}

void LaunchPackConvolutionWeights(const void* input, void* output,
                                  hipStream_t stream) {
  PackWeights<<<(480 * 480 * 9 + 255) / 256, 256, 0, stream>>>(
      static_cast<const unsigned short*>(input),
      static_cast<unsigned short*>(output));
}

void LaunchConvolution3x3(const void* input, const void* weight,
                          const void* bias, void* output, std::size_t chunks,
                          std::size_t input_channels, std::size_t height,
                          std::size_t width, hipStream_t stream) {
  if (input_channels == 1 && height == 128 && width == 100) {
    FirstConvolution<<<dim3(5, (64 * 50 + 63) / 64, chunks), 128, 0, stream>>>(
        static_cast<const unsigned short*>(input),
        static_cast<const unsigned short*>(weight), static_cast<const B*>(bias),
        static_cast<B*>(output));
    return;
  }
  constexpr int M = 480, N = 32, WM = 6, WN = 2;
  const auto launch = [&]<int H, int W>() {
    constexpr int pixels = ((H + 1) / 2) * ((W + 1) / 2);
    Convolution<H, W, M, N, WM, WN>
        <<<dim3(480 / M, (pixels + N - 1) / N, chunks), WM * WN * 32, 0,
           stream>>>(static_cast<const unsigned short*>(input),
                     static_cast<const unsigned short*>(weight),
                     static_cast<const B*>(bias), static_cast<B*>(output));
  };
  if (input_channels == 480 && height == 64 && width == 50)
    launch.template operator()<64, 50>();
  else if (input_channels == 480 && height == 32 && width == 25)
    launch.template operator()<32, 25>();
  else
    throw std::invalid_argument("unsupported Qwen3-ASR convolution shape");
}

}  // namespace gufo::models::dots::hip
