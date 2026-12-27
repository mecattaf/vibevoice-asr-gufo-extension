// Derived from this repository's src/vibevoice/hip/{aot_attention.hip,
// text_ops.hip}, themselves derived from Gufo v0.41.0 Qwen3-ASR (MIT) and
// mecattaf/granite-gufo-extension (Apache-2.0, see LICENSE.granite). Changes:
// parameterised geometry, a mask cached per chunk, MoE routing and expert
// kernels.
#if defined(ENGINE_ENABLE_HIP)
#include <aotriton/flash.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <stdexcept>

#include "text_ops.hpp"

namespace gufo::models::dots::hip {
using vibevoice::hip::Buffer;
using vibevoice::hip::Check;
namespace {
using Vec16 = __attribute__((__vector_size__(16))) unsigned int;
__device__ __forceinline__ float B2F(std::uint16_t b) {
  return __uint_as_float(std::uint32_t(b) << 16);
}
__device__ __forceinline__ float Round(float v) {
  return static_cast<float>(hip_bfloat16(v));
}

__global__ void Pack(const float* q, const float* k, const float* v,
                     hip_bfloat16* query, hip_bfloat16* keys,
                     hip_bfloat16* values, std::size_t rows, std::size_t start,
                     std::size_t layer, std::size_t capacity,
                     std::size_t heads, std::size_t key_heads) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < rows * heads * 128)
    query[i] = hip_bfloat16(q[i]);
  const auto kv = key_heads * 128;
  if (i < rows * kv) {
    const auto row = i / kv, head = i % kv / 128, d = i % 128;
    const auto at = ((layer * key_heads + head) * capacity + start + row) * 128 + d;
    keys[at] = hip_bfloat16(k[i]);
    values[at] = hip_bfloat16(v[i]);
  }
}
__global__ void Mask(hip_bfloat16* out, std::size_t rows, std::size_t keys,
                     std::size_t stride, std::size_t start) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < rows * stride)
    out[i] = hip_bfloat16(i % stride < keys && i % stride <= start + i / stride
                              ? 0.F
                              : -INFINITY);
}

__global__ void RouteKernel(const float* logits, std::uint32_t* index,
                            float* weight, std::uint32_t experts,
                            std::uint32_t k) {
  if (threadIdx.x)
    return;
  const float* l = logits + std::size_t(blockIdx.x) * experts;
  float p[256];
  float peak = -INFINITY;
  for (std::uint32_t e = 0; e < experts; ++e) {
    p[e] = Round(l[e]);
    peak = fmaxf(peak, p[e]);
  }
  float sum = 0.F;
  for (std::uint32_t e = 0; e < experts; ++e) {
    p[e] = expf(p[e] - peak);
    sum += p[e];
  }
  float chosen[16];
  std::uint32_t at[16];
  float total = 0.F;
  for (std::uint32_t s = 0; s < k; ++s) {
    std::uint32_t best = 0;
    float value = -1.F;
    for (std::uint32_t e = 0; e < experts; ++e)
      if (p[e] > value) {
        value = p[e];
        best = e;
      }
    p[best] = -2.F;
    chosen[s] = value / sum;
    at[s] = best;
    total += chosen[s];
  }
  for (std::uint32_t s = 0; s < k; ++s) {
    index[std::size_t(blockIdx.x) * k + s] = at[s];
    weight[std::size_t(blockIdx.x) * k + s] = Round(chosen[s] / total);
  }
}

// One wave per output row, eight waves per block, sixteen-byte loads.
__launch_bounds__(256) __global__
    void MoeGemvKernel(const hip_bfloat16* __restrict__ packed,
                       const std::uint32_t* __restrict__ index,
                       const hip_bfloat16* __restrict__ x, std::size_t x_stride,
                       float* __restrict__ out, std::uint32_t rows,
                       std::uint32_t cols) {
  const std::uint32_t slot = blockIdx.y, lane = threadIdx.x & 31,
                      row = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (row >= rows)
    return;
  const auto expert = std::size_t(index[slot]);
  const auto* w = packed + (expert * rows + row) * cols;
  const auto* a = x + slot * x_stride;
  float acc = 0.F;
  for (std::uint32_t v = lane; v < cols / 8; v += 32) {
    const auto wv = reinterpret_cast<const Vec16*>(w)[v];
    const auto av = reinterpret_cast<const Vec16*>(a)[v];
    const auto* wp = reinterpret_cast<const std::uint16_t*>(&wv);
    const auto* ap = reinterpret_cast<const std::uint16_t*>(&av);
    float s = 0.F;
    for (int j = 0; j < 8; ++j)
      s += B2F(wp[j]) * B2F(ap[j]);
    acc += s;
  }
  for (int o = 16; o; o /= 2)
    acc += __shfl_down(acc, o, 32);
  if (!lane)
    out[std::size_t(slot) * rows + row] = acc;
}

// Matches the reference's index_add_: experts in ascending index order, each
// product rounded to BF16 and the running sum rounded after every addition.
__global__ void CombineKernel(const float* down, const float* weight,
                              const std::uint32_t* index, float* update,
                              std::uint32_t slots, std::size_t hidden) {
  const auto r = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= hidden)
    return;
  std::uint32_t order[16];
  for (std::uint32_t s = 0; s < slots; ++s) {
    std::uint32_t at = s;
    for (; at && index[order[at - 1]] > index[s]; --at)
      order[at] = order[at - 1];
    order[at] = s;
  }
  float acc = 0.F;
  for (std::uint32_t i = 0; i < slots; ++i) {
    const auto s = order[i];
    acc = Round(acc + Round(Round(down[s * hidden + r]) * weight[s]));
  }
  update[r] = acc;
}

__global__ void GatherKernel(const hip_bfloat16* x, const std::uint32_t* token,
                             hip_bfloat16* out, std::size_t hidden) {
  const auto t = token[blockIdx.x];
  for (std::size_t i = threadIdx.x; i < hidden; i += blockDim.x)
    out[blockIdx.x * hidden + i] =
        t == 0xFFFFFFFFU ? hip_bfloat16(0.F) : x[std::size_t(t) * hidden + i];
}
__global__ void ScatterAddKernel(const float* down, const std::uint32_t* token,
                                 const float* weight, float* update,
                                 std::size_t hidden) {
  const auto t = token[blockIdx.x];
  if (t == 0xFFFFFFFFU)
    return;
  const float w = weight[blockIdx.x];
  for (std::size_t i = threadIdx.x; i < hidden; i += blockDim.x)
    update[std::size_t(t) * hidden + i] =
        Round(update[std::size_t(t) * hidden + i] +
              Round(Round(down[blockIdx.x * hidden + i]) * w));
}
__global__ void AudioKernel(float* hidden, const float* audio,
                            const std::uint32_t* row,
                            const std::uint32_t* source, std::size_t size) {
  for (std::size_t i = threadIdx.x; i < size; i += blockDim.x)
    hidden[std::size_t(row[blockIdx.x]) * size + i] =
        Round(audio[std::size_t(source[blockIdx.x]) * size + i]);
}
}  // namespace

struct Attention::Impl {
  Impl(std::size_t capacity, std::size_t layers, std::size_t heads,
       std::size_t key_heads, std::size_t max_rows)
      : capacity(capacity), heads(heads), key_heads(key_heads),
        max_rows(max_rows), query(max_rows * heads * 128),
        keys(layers * key_heads * capacity * 128),
        values(layers * key_heads * capacity * 128), counter(1) {}
  void Call(void* output, std::size_t rows, std::size_t start,
            std::size_t layer, hipStream_t stream) {
    using namespace aotriton;
    using namespace aotriton::v3::flash;
    const auto count = start + rows;
    const auto qview = [&](const void* data) {
      return T4(reinterpret_cast<intptr_t>(data), {1, heads, rows, 128},
                {rows * heads * 128, 128, heads * 128, 1}, DType::kBFloat16);
    };
    const auto kvview = [&](const void* data) {
      return T4(reinterpret_cast<intptr_t>(data), {1, key_heads, count, 128},
                {key_heads * capacity * 128, capacity * 128, 128, 1},
                DType::kBFloat16);
    };
    attn_fwd_params p;
    p.Q = qview(query.get());
    p.K = kvview(keys.get() + layer * key_heads * capacity * 128);
    p.V = kvview(values.get() + layer * key_heads * capacity * 128);
    p.Out = qview(output);
    p.Sm_scale = 0.08838834764831844F;
    p.L = T2::get_null_tensor(DType::kFloat32);
    p.Max_seqlen_q = static_cast<int>(rows);
    p.Max_seqlen_k = static_cast<int>(count);
    p.dropout_p = 0.F;
    static const std::int64_t zero = 0;
    p.philox_seed_ptr = T0(reinterpret_cast<intptr_t>(&zero), DType::kInt64);
    p.philox_offset1 = T0(reinterpret_cast<intptr_t>(&zero), DType::kInt64);
    p.philox_offset2 = 0;
    p.philox_seed_output = T0::get_null_tensor(DType::kUInt64);
    p.philox_offset_output = T0::get_null_tensor(DType::kUInt64);
    p.encoded_softmax = T4::get_null_tensor(DType::kBFloat16);
    p.persistent_atomic_counter = T0::get_null_tensor(DType::kInt32);
    p.causal_type = CausalType::None;
    if (!start && rows > 1) {
      p.causal_type = CausalType::WindowedAttention;
      p.window_left = WindowValue::TopLeftAligned;
      p.window_right = WindowValue::TopLeftAligned;
      Check(hipMemsetAsync(counter.get(), 0, sizeof(std::uint32_t), stream),
            "clear AOTriton causal counter");
      p.persistent_atomic_counter =
          T0(reinterpret_cast<intptr_t>(counter.get()), DType::kInt32);
    } else if (rows > 1) {
      const auto stride = (count + 7) / 8 * 8;
      // The mask depends only on this chunk, so all layers share it.
      if (bias.size() < rows * stride || mask_start != start ||
          mask_rows != rows) {
        if (bias.size() < rows * stride)
          bias.Reset(rows * stride);
        Mask<<<(rows * stride + 255) / 256, 256, 0, stream>>>(
            bias.get(), rows, count, stride, start);
        mask_start = start;
        mask_rows = rows;
      }
      p.B = T4(reinterpret_cast<intptr_t>(bias.get()), {1, heads, rows, count},
               {0, 0, stride, 1}, DType::kBFloat16);
    }
    Check(attn_fwd(p, attn_fwd_params::kVersion, aotriton::Stream(stream)),
          "dots AOTriton attention");
  }
  std::size_t capacity, heads, key_heads, max_rows;
  std::size_t mask_start{~std::size_t{0}}, mask_rows{0};
  Buffer<hip_bfloat16> query, keys, values, bias;
  Buffer<std::uint32_t> counter;
};

Attention::Attention(std::size_t capacity, std::size_t layers,
                     std::size_t heads, std::size_t key_heads,
                     std::size_t max_rows)
    : impl_(std::make_unique<Impl>(capacity, layers, heads, key_heads,
                                   max_rows)) {}
Attention::~Attention() = default;
std::size_t Attention::Bytes() const {
  return (impl_->keys.size() + impl_->values.size() + impl_->query.size() +
          impl_->bias.size()) * 2;
}
void Attention::Run(const float* q, const float* k, const float* v,
                    void* output, std::size_t rows, std::size_t start,
                    std::size_t layer, hipStream_t stream) {
  if (!q || !k || !v || !output || !rows || rows > impl_->max_rows ||
      start > impl_->capacity || rows > impl_->capacity - start)
    throw std::invalid_argument("invalid dots attention geometry");
  const auto n = rows * std::max(impl_->heads, impl_->key_heads) * 128;
  Pack<<<(n + 255) / 256, 256, 0, stream>>>(
      q, k, v, impl_->query.get(), impl_->keys.get(), impl_->values.get(), rows,
      start, layer, impl_->capacity, impl_->heads, impl_->key_heads);
  impl_->Call(output, rows, start, layer, stream);
}

void LaunchMoeRoute(const float* logits, std::uint32_t* index, float* weight,
                    std::size_t rows, std::uint32_t experts, std::uint32_t k,
                    hipStream_t stream) {
  if (experts > 256 || k > 16 || k > experts)
    throw std::invalid_argument("unsupported router geometry");
  RouteKernel<<<rows, 32, 0, stream>>>(logits, index, weight, experts, k);
}
void LaunchMoeGemv(const void* packed, const std::uint32_t* index,
                   const void* x, std::size_t x_stride, float* out,
                   std::uint32_t slots, std::uint32_t rows, std::uint32_t cols,
                   hipStream_t stream) {
  if (cols % 8)
    throw std::invalid_argument("expert columns must be a multiple of 8");
  MoeGemvKernel<<<dim3((rows + 7) / 8, slots), 256, 0, stream>>>(
      static_cast<const hip_bfloat16*>(packed), index,
      static_cast<const hip_bfloat16*>(x), x_stride, out, rows, cols);
}
void LaunchMoeCombine(const float* down, const float* weight,
                      const std::uint32_t* index, float* update,
                      std::uint32_t slots, std::size_t hidden,
                      hipStream_t stream) {
  if (slots > 16)
    throw std::invalid_argument("too many experts per token");
  CombineKernel<<<(hidden + 255) / 256, 256, 0, stream>>>(
      down, weight, index, update, slots, hidden);
}
void LaunchGatherRows(const void* x, const std::uint32_t* token, void* out,
                      std::size_t count, std::size_t hidden,
                      hipStream_t stream) {
  if (count)
    GatherKernel<<<count, 256, 0, stream>>>(
        static_cast<const hip_bfloat16*>(x), token,
        static_cast<hip_bfloat16*>(out), hidden);
}
void LaunchScatterAdd(const float* down, const std::uint32_t* token,
                      const float* weight, float* update, std::size_t count,
                      std::size_t hidden, hipStream_t stream) {
  if (count)
    ScatterAddKernel<<<count, 256, 0, stream>>>(down, token, weight, update,
                                                hidden);
}
void LaunchScatterAudio(float* hidden, const float* audio,
                        const std::uint32_t* row, const std::uint32_t* source,
                        std::size_t count, std::size_t size,
                        hipStream_t stream) {
  if (count)
    AudioKernel<<<count, 256, 0, stream>>>(hidden, audio, row, source, size);
}
}  // namespace gufo::models::dots::hip
#endif
