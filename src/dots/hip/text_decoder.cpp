// Dense/MoE Qwen3 decoder. Derived from this repository's
// src/vibevoice/hip/text_decoder.cpp (Gufo v0.41.0 Qwen3-ASR, MIT) and the
// structure of hymemory's native BF16 QK-norm decoder; see
// THIRD_PARTY_NOTICES.md.
#include "text_decoder.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>

#include "../../vibevoice/device_failure.hpp"
#include "../../vibevoice/hip/blas.hpp"
#include "../../vibevoice/hip/text_ops.hpp"
#include "text_ops.hpp"

namespace gufo::models::dots::hip {
namespace vv = vibevoice::hip;
using vv::Buffer;
using vv::Check;
using vv::DeviceWeights;
using vibevoice::DeviceFailure;
namespace {
constexpr std::size_t kMaxChunk = 1024, kPad = 16;
std::string Name(std::size_t layer, const std::string& suffix) {
  return "thinker.model.layers." + std::to_string(layer) + "." + suffix;
}
std::size_t RoundUp(std::size_t n, std::size_t m) { return (n + m - 1) / m * m; }

struct Layer {
  const void *q, *k, *v, *o, *gate, *up, *down, *router;
  const float *norm, *post, *qnorm, *knorm;
};
struct Experts {
  Buffer<std::byte> gate, up, down;
};

// Several reader threads: the checkpoint is on network storage and the
// upload is bound by its read rate. Each thread owns a pinned staging block.
void UploadExperts(DeviceWeights& weights, std::size_t layer,
                   const TextConfig& c, Experts& out) {
  const std::size_t gate_bytes = c.expert_intermediate * c.hidden * 2;
  out.gate.Reset(c.experts * gate_bytes);
  out.up.Reset(c.experts * gate_bytes);
  out.down.Reset(c.experts * gate_bytes);
  const auto files = weights.files();
  std::atomic<std::size_t> next{0};
  std::mutex failure_mutex;
  std::exception_ptr failure;
  auto worker = [&] {
    try {
      constexpr std::size_t kStage = 4U << 20U;
      std::byte* stage{};
      Check(hipHostMalloc(reinterpret_cast<void**>(&stage), kStage,
                          hipHostMallocDefault),
            "pin expert staging");
      vv::Stream stream;
      try {
        for (;;) {
          const auto job = next.fetch_add(1);
          if (job >= c.experts * 3)
            break;
          const auto expert = job / 3;
          const char* kind[] = {"gate_proj", "up_proj", "down_proj"};
          const auto which = job % 3;
          const auto name = Name(layer, "mlp.experts." + std::to_string(expert) +
                                            "." + kind[which] + ".weight");
          const auto t = files->Find(name);
          const std::vector<std::uint64_t> want =
              which == 2 ? std::vector<std::uint64_t>{c.hidden,
                                                      c.expert_intermediate}
                         : std::vector<std::uint64_t>{c.expert_intermediate,
                                                      c.hidden};
          if (t.dtype != safetensors::Dtype::kBF16 || t.shape != want ||
              t.bytes.size() != gate_bytes)
            throw std::invalid_argument("unexpected expert tensor " + name);
          auto* base = (which == 0 ? out.gate : which == 1 ? out.up : out.down)
                           .get() + expert * gate_bytes;
          for (std::size_t at = 0; at < gate_bytes; at += kStage) {
            const auto n = std::min(kStage, gate_bytes - at);
            std::memcpy(stage, t.bytes.data() + at, n);
            Check(hipMemcpyAsync(base + at, stage, n, hipMemcpyHostToDevice,
                                 stream),
                  "upload expert");
            Check(hipStreamSynchronize(stream), "upload expert");
          }
          platform::ReleaseMappedPages(t.bytes.data(), t.bytes.size());
        }
      } catch (...) {
        (void)hipHostFree(stage);
        throw;
      }
      (void)hipHostFree(stage);
    } catch (...) {
      std::lock_guard lock(failure_mutex);
      if (!failure)
        failure = std::current_exception();
      next = c.experts * 3;
    }
  };
  std::vector<std::thread> pool;
  for (int i = 0; i < 16; ++i)
    pool.emplace_back(worker);
  for (auto& t : pool)
    t.join();
  if (failure)
    std::rethrow_exception(failure);
}
}  // namespace

struct TextDecoder::Impl {
  Impl(std::shared_ptr<DeviceWeights> w, const TextConfig& c, std::size_t ctx)
      : weights(std::move(w)), cfg(c), capacity(ctx) {
    if (ctx < 2 || ctx > 131072)
      throw std::invalid_argument("dots context must be 2..131072");
    if (cfg.head_dim != 128 || !cfg.layers || cfg.query_heads % cfg.key_heads)
      throw std::invalid_argument("unsupported dots decoder geometry");
    H = cfg.hidden;
    QD = cfg.query_heads * cfg.head_dim;
    KD = cfg.key_heads * cfg.head_dim;
    moe = cfg.experts != 0;
    I = moe ? cfg.expert_intermediate : cfg.intermediate;
    if (moe && (cfg.experts_per_token == 0 || cfg.experts_per_token > 16 ||
                cfg.experts > 256))
      throw std::invalid_argument("unsupported dots MoE geometry");
    const auto vocab = cfg.vocabulary;
    const std::size_t maxn = RoundUp(kMaxChunk, kPad);
    const std::size_t E = cfg.experts, K = cfg.experts_per_token;
    // Prefill grouped-GEMM scratch rows; decode needs K rows.
    const std::size_t wide = moe ? std::max(maxn, K) : kMaxChunk;
    hidden.Reset(kMaxChunk * H);
    q.Reset(kMaxChunk * QD);
    k.Reset(kMaxChunk * KD);
    v.Reset(kMaxChunk * KD);
    act.Reset(kMaxChunk * std::max({H, QD, moe ? 0 : I}));
    proj.Reset(kMaxChunk * H);
    ffn.Reset(kMaxChunk * H);
    gate.Reset(wide * I);
    up.Reset(wide * I);
    act2.Reset(wide * I);
    if (moe) {
      xg.Reset(maxn * H);
      down.Reset(wide * H);
      router.Reset(kMaxChunk * E);
      route_index.Reset(kMaxChunk * K);
      route_weight.Reset(kMaxChunk * K);
      list_token.Reset(kMaxChunk * K + E * kPad);
      list_weight.Reset(kMaxChunk * K + E * kPad);
    }
    logits_device.Reset(vocab);
    logits.resize(vocab);
    ids.Reset(kMaxChunk);
    src_row.Reset(kMaxChunk);
    src_audio.Reset(kMaxChunk);
    attention = std::make_unique<Attention>(capacity, cfg.layers,
                                            cfg.query_heads, cfg.key_heads,
                                            kMaxChunk);
    for (std::size_t i = 0; i < cfg.layers; ++i) {
      Layer l{};
      l.q = weights->Bf16(Name(i, "self_attn.q_proj.weight"), {QD, H});
      l.k = weights->Bf16(Name(i, "self_attn.k_proj.weight"), {KD, H});
      l.v = weights->Bf16(Name(i, "self_attn.v_proj.weight"), {KD, H});
      l.o = weights->Bf16(Name(i, "self_attn.o_proj.weight"), {H, QD});
      l.qnorm = weights->Float(Name(i, "self_attn.q_norm.weight"), 128);
      l.knorm = weights->Float(Name(i, "self_attn.k_norm.weight"), 128);
      l.norm = weights->Float(Name(i, "input_layernorm.weight"), H);
      l.post = weights->Float(Name(i, "post_attention_layernorm.weight"), H);
      if (moe) {
        l.router = weights->Bf16(Name(i, "mlp.gate.weight"), {E, H});
        experts.emplace_back();
        UploadExperts(*weights, i, cfg, experts.back());
      } else {
        l.gate = weights->Bf16(Name(i, "mlp.gate_proj.weight"), {I, H});
        l.up = weights->Bf16(Name(i, "mlp.up_proj.weight"), {I, H});
        l.down = weights->Bf16(Name(i, "mlp.down_proj.weight"), {H, I});
      }
      layers.push_back(l);
    }
    embedding = weights->Bf16("thinker.model.embed_tokens.weight", {vocab, H});
    head = weights->Bf16("thinker.lm_head.weight", {vocab, H});
    norm = weights->Float("thinker.model.norm.weight", H);
    Fence();
  }

  void Stop() {
    if (cancelled && cancelled())
      throw std::runtime_error("dots decoder cancelled");
  }
  void Fence() {
    Check(hipStreamSynchronize(stream), "dots decoder execution");
    Check(hipGetLastError(), "dots decoder kernel");
  }

  struct Projection {
    const void* weight;
    float* out;
    std::uint32_t rows;
  };
  void Gemm(const void* w, const void* x, float* out, std::size_t rows,
            std::uint32_t m, std::size_t cols) {
    if (rows == 1) {
      const vv::TextDecodeGemvTensor t{w, out, m};
      if (vv::LaunchTextDecodeGemv(&t, 1, x, cols, stream))
        return;
    }
    if (!lt.Run(w, x, out, rows, m, cols, stream))
      vv::LaunchGemmBf16(blas, w, x, out, rows, m, cols, stream);
  }
  void Gemms(std::span<const Projection> p, const void* x, std::size_t rows,
             std::size_t columns) {
    if (rows == 1) {
      std::array<vv::TextDecodeGemvTensor, vv::kTextDecodeGemvMaxTensors> t{};
      for (std::size_t i = 0; i < p.size(); ++i)
        t[i] = {p[i].weight, p[i].out, p[i].rows};
      if (vv::LaunchTextDecodeGemv(t.data(), static_cast<std::uint32_t>(p.size()),
                                   x, columns, stream))
        return;
    }
    for (const auto& e : p)
      Gemm(e.weight, x, e.out, rows, e.rows, columns);
  }

  void MoeDecode(const Layer& l, const Experts& e) {
    const auto E = cfg.experts, K = cfg.experts_per_token;
    Gemms(std::array{Projection{l.router, router.get(), std::uint32_t(E)}},
          act.get(), 1, H);
    LaunchMoeRoute(router.get(), route_index.get(), route_weight.get(), 1, E, K,
                   stream);
    LaunchMoeGemv(e.gate.get(), route_index.get(), act.get(), 0, gate.get(), K,
                  I, H, stream);
    LaunchMoeGemv(e.up.get(), route_index.get(), act.get(), 0, up.get(), K, I,
                  H, stream);
    vv::LaunchTextSwiGLU(gate.get(), up.get(), act2.get(), K * I, stream);
    LaunchMoeGemv(e.down.get(), route_index.get(), act2.get(), I, down.get(), K,
                  H, I, stream);
    LaunchMoeCombine(down.get(), route_weight.get(), route_index.get(), ffn.get(),
                     K, H, stream);
  }

  void MoePrefill(const Layer& l, const Experts& e, std::size_t rows) {
    const std::size_t E = cfg.experts, K = cfg.experts_per_token;
    Gemm(l.router, act.get(), router.get(), rows, E, H);
    LaunchMoeRoute(router.get(), route_index.get(), route_weight.get(), rows, E,
                   K, stream);
    std::vector<std::uint32_t> index(rows * K);
    std::vector<float> weight(rows * K);
    Check(hipMemcpyAsync(index.data(), route_index.get(), index.size() * 4,
                         hipMemcpyDeviceToHost, stream),
          "read routes");
    Check(hipMemcpyAsync(weight.data(), route_weight.get(), weight.size() * 4,
                         hipMemcpyDeviceToHost, stream),
          "read route weights");
    Fence();
    std::vector<std::vector<std::pair<std::uint32_t, float>>> bucket(E);
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t s = 0; s < K; ++s) {
        if (index[r * K + s] >= E)
          throw DeviceFailure("router produced an invalid expert");
        bucket[index[r * K + s]].push_back(
            {static_cast<std::uint32_t>(r), weight[r * K + s]});
      }
    std::vector<std::uint32_t> tokens;
    std::vector<float> weights_list;
    std::vector<std::size_t> offset(E + 1);
    for (std::size_t x = 0; x < E; ++x) {
      offset[x] = tokens.size();
      for (auto [t, w] : bucket[x]) {
        tokens.push_back(t);
        weights_list.push_back(w);
      }
      const auto padded = RoundUp(bucket[x].size(), kPad);
      tokens.resize(offset[x] + padded, 0xFFFFFFFFU);
      weights_list.resize(offset[x] + padded, 0.F);
    }
    Check(hipMemcpy(list_token.get(), tokens.data(), tokens.size() * 4,
                    hipMemcpyHostToDevice),
          "upload token list");
    Check(hipMemcpy(list_weight.get(), weights_list.data(),
                    weights_list.size() * 4, hipMemcpyHostToDevice),
          "upload weight list");
    Check(hipMemsetAsync(ffn.get(), 0, rows * H * sizeof(float), stream),
          "clear expert sum");
    const std::size_t per = I * H * 2;
    for (std::size_t x = 0; x < E; ++x) {
      const auto n = RoundUp(bucket[x].size(), kPad);
      if (!n)
        continue;
      const auto* t = list_token.get() + offset[x];
      LaunchGatherRows(act.get(), t, xg.get(), n, H, stream);
      Gemm(e.gate.get() + x * per, xg.get(), gate.get(), n, I, H);
      Gemm(e.up.get() + x * per, xg.get(), up.get(), n, I, H);
      vv::LaunchTextSwiGLU(gate.get(), up.get(), act2.get(), n * I, stream);
      Gemm(e.down.get() + x * per, act2.get(), down.get(), n, H, I);
      LaunchScatterAdd(down.get(), t, list_weight.get() + offset[x], ffn.get(),
                       n, H, stream);
    }
  }

  // DOTS_DEBUG=1 prints a line after each stage of layer 0 (diagnostic).
  void Mark(const char* what, std::size_t layer) {
    static const bool on = std::getenv("DOTS_DEBUG") != nullptr;
    if (!on || layer > 0)
      return;
    const auto status = hipStreamSynchronize(stream);
    std::fprintf(stderr, "dots: %s -> %s\n", what, hipGetErrorString(status));
  }
  void Run(std::size_t rows, std::uint32_t start, bool output_logits) {
    Stop();
    Mark("run begin", 0);
    const float eps = cfg.epsilon;
    vv::LaunchTextRMSNorm(hidden.get(), layers.front().norm, act.get(), rows, H,
                          eps, stream);
    Mark("first norm", 0);
    const auto heads = static_cast<std::uint32_t>(cfg.query_heads),
               kv = static_cast<std::uint32_t>(cfg.key_heads);
    for (std::size_t i = 0; i < layers.size(); ++i) {
      if (rows > 1)
        Stop();
      const auto& l = layers[i];
      Gemms(std::array{Projection{l.q, q.get(), std::uint32_t(QD)},
                       Projection{l.k, k.get(), std::uint32_t(KD)},
                       Projection{l.v, v.get(), std::uint32_t(KD)}},
            act.get(), rows, H);
      Mark("qkv", i);
      if (!vv::LaunchTextQkNormRoPE(q.get(), k.get(), v.get(), l.qnorm, l.knorm,
                                    rows, heads, kv, 128, start, cfg.rope_theta,
                                    eps, nullptr, nullptr, 0, 0, stream))
        throw DeviceFailure("QK norm launch rejected");
      Mark("qknorm", i);
      attention->Run(q.get(), k.get(), v.get(), act.get(), rows, start, i,
                     stream);
      Mark("attention", i);
      Gemm(l.o, act.get(), proj.get(), rows, H, QD);
      vv::LaunchTextResidualAddRMSNorm(hidden.get(), proj.get(), l.post,
                                       act.get(), rows, H, eps, stream);
      Mark("o and residual", i);
      if (moe) {
        if (rows == 1)
          MoeDecode(l, experts[i]);
        else
          MoePrefill(l, experts[i], rows);
      } else {
        Gemms(std::array{Projection{l.gate, gate.get(), std::uint32_t(I)},
                         Projection{l.up, up.get(), std::uint32_t(I)}},
              act.get(), rows, H);
        vv::LaunchTextSwiGLU(gate.get(), up.get(), act.get(), rows * I, stream);
        Gemm(l.down, act.get(), ffn.get(), rows, H, I);
      }
      Mark("ffn", i);
      vv::LaunchTextResidualAddRMSNorm(
          hidden.get(), ffn.get(),
          i + 1 < layers.size() ? layers[i + 1].norm : norm, act.get(), rows, H,
          eps, stream);
      if (rows > 1 && i % 4 == 3)
        Fence();
    }
    if (!output_logits)
      return;
    const auto* last = act.get() + (rows - 1) * H;
    const vv::TextDecodeGemvTensor out{head, logits_device.get(),
                                       std::uint32_t(cfg.vocabulary)};
    if (!vv::LaunchTextDecodeGemv(&out, 1, last, H, stream))
      vv::LaunchGemmBf16(blas, head, last, logits_device.get(), 1,
                         cfg.vocabulary, H, stream);
    vv::LaunchTextRoundBfloat16(logits_device.get(), cfg.vocabulary, stream);
    Check(hipMemcpyAsync(logits.data(), logits_device.get(),
                         cfg.vocabulary * 4, hipMemcpyDeviceToHost, stream),
          "read logits");
    Fence();
  }

  void Embed(std::span<const std::uint32_t> tokens) {
    for (auto t : tokens)
      if (t >= cfg.vocabulary)
        throw std::invalid_argument("token outside vocabulary");
    Check(hipMemcpyAsync(ids.get(), tokens.data(), tokens.size() * 4,
                         hipMemcpyHostToDevice, stream),
          "upload IDs");
    vv::LaunchTextEmbeddingLookup(embedding, ids.get(), hidden.get(),
                                  tokens.size(), H, stream);
  }

  std::span<const float> Prefill(std::span<const std::uint32_t> prompt,
                                 std::uint32_t audio_token, const float* audio,
                                 std::size_t audio_tokens,
                                 const std::function<bool()>& stop) {
    std::size_t pads = 0;
    for (auto t : prompt)
      pads += t == audio_token;
    if (prompt.empty() || prompt.size() > capacity || pads != audio_tokens ||
        (audio_tokens && !audio))
      throw std::invalid_argument("dots prompt does not match the context or audio");
    cancelled = stop;
    position = 0;
    try {
      std::size_t next_audio = 0;
      for (std::size_t first = 0; first < prompt.size(); first += chunk) {
        const auto rows = std::min(chunk, prompt.size() - first);
        Embed(prompt.subspan(first, rows));
        std::vector<std::uint32_t> at, from;
        for (std::size_t r = 0; r < rows; ++r)
          if (prompt[first + r] == audio_token) {
            at.push_back(static_cast<std::uint32_t>(r));
            from.push_back(static_cast<std::uint32_t>(next_audio++));
          }
        if (!at.empty()) {
          Check(hipMemcpyAsync(src_row.get(), at.data(), at.size() * 4,
                               hipMemcpyHostToDevice, stream),
                "upload audio rows");
          Check(hipMemcpyAsync(src_audio.get(), from.data(), from.size() * 4,
                               hipMemcpyHostToDevice, stream),
                "upload audio sources");
          LaunchScatterAudio(hidden.get(), audio, src_row.get(),
                             src_audio.get(), at.size(), H, stream);
          Fence();  // `at` and `from` are about to go out of scope
        }
        Run(rows, static_cast<std::uint32_t>(first),
            first + rows == prompt.size());
      }
      position = prompt.size();
      cancelled = {};
      return logits;
    } catch (...) {
      const auto status = hipStreamSynchronize(stream);
      cancelled = {};
      position = 0;
      Check(status, "finish interrupted dots decoder");
      throw;
    }
  }

  std::span<const float> Step(std::uint32_t token) {
    if (!position || position >= capacity)
      throw std::invalid_argument("dots decoder has no room or no prompt");
    try {
      Embed(std::span(&token, 1));
      Run(1, static_cast<std::uint32_t>(position), true);
    } catch (...) {
      (void)hipStreamSynchronize(stream);
      throw;
    }
    ++position;
    return logits;
  }

  std::size_t ResidentBytes() const {
    std::size_t n = weights->Bytes() + attention->Bytes();
    for (const auto& e : experts)
      n += e.gate.size() + e.up.size() + e.down.size();
    return n;
  }

  std::shared_ptr<DeviceWeights> weights;
  TextConfig cfg;
  std::size_t capacity, H{}, QD{}, KD{}, I{}, position{0}, chunk{kMaxChunk};
  bool moe{false};
  vv::Stream stream;
  vv::Blas blas{stream};
  vv::GemmLt lt;
  std::vector<Layer> layers;
  std::vector<Experts> experts;
  const void *embedding{}, *head{};
  const float* norm{};
  Buffer<float> hidden, q, k, v, proj, ffn, gate, up, down, router, route_weight,
      list_weight, logits_device;
  Buffer<hip_bfloat16> act, act2, xg;
  Buffer<std::uint32_t> ids, route_index, list_token, src_row, src_audio;
  std::unique_ptr<Attention> attention;
  std::vector<float> logits;
  std::function<bool()> cancelled;
};

TextDecoder::TextDecoder(std::shared_ptr<DeviceWeights> w, const TextConfig& c,
                         std::size_t context)
    : impl_(std::make_unique<Impl>(std::move(w), c, context)) {}
TextDecoder::~TextDecoder() = default;
std::span<const float> TextDecoder::Prefill(
    std::span<const std::uint32_t> prompt, std::uint32_t audio_token,
    const float* audio, std::size_t audio_tokens,
    const std::function<bool()>& cancelled) {
  return impl_->Prefill(prompt, audio_token, audio, audio_tokens, cancelled);
}
std::span<const float> TextDecoder::Step(std::uint32_t token) {
  return impl_->Step(token);
}
void TextDecoder::SetPrefillChunk(std::size_t rows) {
  if (!rows || rows > kMaxChunk)
    throw std::invalid_argument("prefill chunk must be 1..1024");
  impl_->chunk = rows;
}
std::size_t TextDecoder::position() const { return impl_->position; }
std::size_t TextDecoder::ResidentBytes() const { return impl_->ResidentBytes(); }
}  // namespace gufo::models::dots::hip
