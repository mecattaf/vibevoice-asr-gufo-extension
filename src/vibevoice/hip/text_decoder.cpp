// Dense GQA execution and BF16 boundary ordering adapted from Gufo v0.41.0
// Qwen3-ASR (MIT), with Qwen2.5 bias/no-QK-norm and bounded chunked prefill.
#include <array>

#include "../dflash_model.hpp"
#include "aot_attention.hpp"
#include "audio_ops.hpp"
#include "blas.hpp"
#include "dflash.hpp"
#include "text_decoder.hpp"
#include "text_ops.hpp"

namespace gufo::models::vibevoice::hip {
namespace {
std::size_t CheckedContext(std::size_t n) {
  if (n < 2 || n > 131072)
    throw std::invalid_argument("VibeVoice context must be2..131072");
  return n;
}
constexpr std::size_t kVocab = 152064, kLayers = 28, kIntermediate = 18944,
                      kBatch = 512;
struct Layer {
  const void *q, *k, *v, *o, *gate, *up, *down;
  const float *qb, *kb, *vb, *norm, *post;
};
std::string Name(std::size_t layer, const char* suffix) {
  return "language_model.model.layers." + std::to_string(layer) + "." + suffix;
}
}  // namespace
struct TextDecoder::Impl {
  Impl(std::shared_ptr<DeviceWeights> w, std::size_t context,
       AttentionMode mode)
      : weights(std::move(w)),
        capacity(CheckedContext(context)),
        attention_mode(mode),
        hidden(kBatch * kHidden),
        q(kBatch * kHidden),
        k(kBatch * 512),
        v(kBatch * 512),
        attention(kBatch * kHidden),
        projection(kBatch * kHidden),
        gate(kBatch * kIntermediate),
        up(kBatch * kIntermediate),
        ffn(kBatch * kHidden),
        scratch(kBatch * kIntermediate),
        key_cache(mode == AttentionMode::kAotriton ? 0
                                                   : kLayers * 512 * capacity),
        value_cache(
            mode == AttentionMode::kAotriton ? 0 : kLayers * 512 * capacity),
        logits(kVocab),
        argmax(TextArgmaxScratchElements()),
        ids(kBatch),
        selected(1) {
    if (context < 2 || context > 131072)
      throw std::invalid_argument("VibeVoice context must be2..131072");
    (void)AttentionModeName(mode);
    if (mode == AttentionMode::kAotriton)
      aot_attention = std::make_unique<AotAttention>(capacity);
    for (std::size_t i = 0; i < kLayers; ++i) {
      Layer l{};
      l.q =
          weights->Bf16(Name(i, "self_attn.q_proj.weight"), {kHidden, kHidden});
      l.k = weights->Bf16(Name(i, "self_attn.k_proj.weight"), {512, kHidden});
      l.v = weights->Bf16(Name(i, "self_attn.v_proj.weight"), {512, kHidden});
      l.qb = weights->Float(Name(i, "self_attn.q_proj.bias"), kHidden);
      l.kb = weights->Float(Name(i, "self_attn.k_proj.bias"), 512);
      l.vb = weights->Float(Name(i, "self_attn.v_proj.bias"), 512);
      l.o =
          weights->Bf16(Name(i, "self_attn.o_proj.weight"), {kHidden, kHidden});
      l.gate = weights->Bf16(Name(i, "mlp.gate_proj.weight"),
                             {kIntermediate, kHidden});
      l.up = weights->Bf16(Name(i, "mlp.up_proj.weight"),
                           {kIntermediate, kHidden});
      l.down = weights->Bf16(Name(i, "mlp.down_proj.weight"),
                             {kHidden, kIntermediate});
      l.norm = weights->Float(Name(i, "input_layernorm.weight"), kHidden);
      l.post =
          weights->Float(Name(i, "post_attention_layernorm.weight"), kHidden);
      layers.push_back(l);
    }
    embedding = weights->Bf16("language_model.model.embed_tokens.weight",
                              {kVocab, kHidden});
    head = weights->Bf16("language_model.lm_head.weight", {kVocab, kHidden});
    norm = weights->Float("language_model.model.norm.weight", kHidden);
    Fence();
  }
  ~Impl() = default;

  void Stop() {
    if (cancelled && cancelled())
      throw std::runtime_error("VibeVoice text generation cancelled");
  }
  void Fence() {
    Check(hipStreamSynchronize(stream), "VibeVoice decoder execution");
    Check(hipGetLastError(), "VibeVoice decoder kernel");
    Stop();
  }
  struct Projection {
    const void* weight;
    float* out;
    std::uint32_t rows;
  };
  void Gemms(std::span<const Projection> p, std::size_t rows,
             std::size_t columns) {
    if (verifying_block) {
      std::array<TextDecodeGemvTensor, kTextDecodeGemvMaxTensors> t{};
      if (p.size() > t.size())
        throw std::logic_error("too many target verification projections");
      for (std::size_t i = 0; i < p.size(); ++i)
        t[i] = {p[i].weight, p[i].out, p[i].rows};
      if (!LaunchTextBlockGemv(t.data(), p.size(), scratch.get(), rows, columns,
                               stream))
        throw std::runtime_error(
            "target verification projection is unsupported");
      return;
    }
    if (rows == 1 && p.size() <= kTextDecodeGemvMaxTensors) {
      std::array<TextDecodeGemvTensor, kTextDecodeGemvMaxTensors> t{};
      for (std::size_t i = 0; i < p.size(); ++i)
        t[i] = {p[i].weight, p[i].out, p[i].rows};
      if (LaunchTextDecodeGemv(t.data(), static_cast<std::uint32_t>(p.size()),
                               scratch.get(), columns, stream))
        return;
    }
    for (const auto& x : p)
      if (!lt.Run(x.weight, scratch.get(), x.out, rows, x.rows, columns,
                  stream))
        LaunchGemmBf16(blas, x.weight, scratch.get(), x.out, rows, x.rows,
                       columns, stream);
  }
  void Gemm(const void* w, float* out, std::size_t rows, std::uint32_t m,
            std::size_t k) {
    const Projection p{w, out, m};
    Gemms(std::span(&p, 1), rows, k);
  }
  void Embed(std::span<const std::uint32_t> tokens) {
    Check(hipMemcpyAsync(ids.get(), tokens.data(), tokens.size() * 4,
                         hipMemcpyHostToDevice, stream),
          "upload prompt IDs");
    LaunchTextEmbeddingLookup(embedding, ids.get(), hidden.get(), tokens.size(),
                              kHidden, stream);
  }
  void Run(std::size_t rows, std::uint32_t start, TextTrace* trace,
           bool output_logits) {
    Stop();
    LaunchTextRMSNorm(hidden.get(), layers.front().norm, scratch.get(), rows,
                      kHidden, 1e-6F, stream);
    float* scores = nullptr;
    if (attention_mode != AttentionMode::kAotriton &&
        std::size_t(start) + rows > 12288) {
      const auto required =
          rows * 28 * ((std::size_t(start) + rows + 255) / 256 * 256);
      if (attention_scores.size() < required)
        attention_scores.Reset(required);
      scores = attention_scores.get();
    }
    for (std::size_t i = 0; i < layers.size(); ++i) {
      Stop();
      const auto& l = layers[i];
      const std::array<Projection, 3> qkv{
          {{l.q, q.get(), kHidden}, {l.k, k.get(), 512}, {l.v, v.get(), 512}}};
      Gemms(qkv, rows, kHidden);
      TextQwen2BiasRoPE(q.get(), k.get(), v.get(), l.qb, l.kb, l.vb, rows,
                        start, static_cast<std::uint32_t>(i),
                        static_cast<std::uint32_t>(capacity), key_cache.get(),
                        value_cache.get(), stream);
      if (aot_attention)
        aot_attention->Run(q.get(), k.get(), v.get(), scratch.get(), rows,
                           start, i, stream, verifying_block);
      else if (rows != 1 ||
               !LaunchTextDecodeAttention(
                   q.get(), key_cache.get(), value_cache.get(), attention.get(),
                   scratch.get(), static_cast<std::uint32_t>(i), start,
                   static_cast<std::uint32_t>(capacity), 28, 4, 128, stream,
                   scores, attention_mode == AttentionMode::kMath))
        LaunchTextBatchedAttention(
            q.get(), key_cache.get(), value_cache.get(), attention.get(),
            scratch.get(), static_cast<std::uint32_t>(i), start, rows,
            static_cast<std::uint32_t>(capacity), 28, 4, 128, stream, scores,
            attention_mode == AttentionMode::kMath);
      Gemm(l.o, projection.get(), rows, kHidden, kHidden);
      LaunchTextResidualAddRMSNorm(hidden.get(), projection.get(), l.post,
                                   scratch.get(), rows, kHidden, 1e-6F, stream);
      const std::array<Projection, 2> gu{{{l.gate, gate.get(), kIntermediate},
                                          {l.up, up.get(), kIntermediate}}};
      Gemms(gu, rows, kHidden);
      LaunchTextSwiGLU(gate.get(), up.get(), scratch.get(),
                       rows * kIntermediate, stream);
      Gemm(l.down, ffn.get(), rows, kHidden, kIntermediate);
      LaunchTextResidualAddRMSNorm(
          hidden.get(), ffn.get(),
          i + 1 < layers.size() ? layers[i + 1].norm : norm, scratch.get(),
          rows, kHidden, 1e-6F, stream);
      if (active_draft)
        active_draft->Capture(i, hidden.get(), rows, start, stream,
                              verifying_block, cancelled);
      if (i == 0 && trace) {
        const auto at = trace->layer0.size();
        trace->layer0.resize(at + rows * kHidden);
        Check(hipMemcpyAsync(trace->layer0.data() + at, hidden.get(),
                             rows * kHidden * sizeof(float),
                             hipMemcpyDeviceToHost, stream),
              "trace layer0");
        Fence();
      }
      // Bound abandoned queued work to a few layers, preserving real
      // cancellation.
      if (i % 4 == 3)
        Fence();
    }
    if (output_logits) {
      if (verifying_block) {
        verification_logits.Reset(rows * kVocab);
        const TextDecodeGemvTensor output{head, verification_logits.get(),
                                          kVocab};
        if (!LaunchTextBlockGemv(&output, 1, scratch.get(), rows, kHidden,
                                 stream))
          throw std::runtime_error("target verification head is unsupported");
        LaunchTextRoundBfloat16(verification_logits.get(), rows * kVocab,
                                stream);
        return;
      }
      const auto* last = scratch.get() + (rows - 1) * kHidden;
      const TextDecodeGemvTensor output{head, logits.get(), kVocab};
      if (!LaunchTextDecodeGemv(&output, 1, last, kHidden, stream))
        LaunchGemmBf16(blas, head, last, logits.get(), 1, kVocab, kHidden,
                       stream);
      LaunchTextRoundBfloat16(logits.get(), kVocab, stream);
    }
  }
  std::uint32_t Select() {
    LaunchTextArgmax(logits.get(), selected.get(), kVocab, argmax.get(),
                     stream);
    std::uint32_t result;
    Check(hipMemcpyAsync(&result, selected.get(), 4, hipMemcpyDeviceToHost,
                         stream),
          "read token");
    Fence();
    if (result >= kVocab)
      throw std::runtime_error("VibeVoice decoder has non-finite logits");
    return result;
  }

  std::vector<std::uint32_t> Generate(
      std::span<const std::uint32_t> prompt, const float* audio,
      std::size_t audio_tokens, std::size_t maximum,
      const std::function<bool()>& stop,
      const std::function<bool(std::span<const std::uint32_t>)>& callback,
      TextTrace* trace, std::span<const std::uint32_t> teacher = {},
      DFlash* draft = nullptr) {
    if (prompt.empty() || !audio || !audio_tokens || !maximum ||
        prompt.size() > capacity || maximum > capacity - prompt.size())
      throw std::invalid_argument("VibeVoice prompt/output exceeds context");
    if (draft && !teacher.empty())
      throw std::invalid_argument(
          "teacher forcing and speculation are separate diagnostics");
    if (!teacher.empty()) {
      if (!trace || teacher.size() != maximum || teacher.size() > 2048)
        throw std::invalid_argument("invalid bounded teacher trace");
      for (auto id : teacher)
        if (id >= kVocab)
          throw std::invalid_argument("teacher ID out of vocabulary");
    }
    std::size_t audio_start = prompt.size(), count = 0;
    for (std::size_t i = 0; i < prompt.size(); ++i) {
      if (prompt[i] >= kVocab)
        throw std::invalid_argument("prompt ID out of vocabulary");
      if (prompt[i] == kAudioToken) {
        if (!count)
          audio_start = i;
        else if (i != audio_start + count)
          throw std::invalid_argument("non-contiguous audio placeholders");
        ++count;
      }
    }
    if (count != audio_tokens)
      throw std::invalid_argument("audio placeholder count mismatch");
    cancelled = stop;
    active_draft = draft;
    verifying_block = false;
    if (trace)
      *trace = {};
    try {
      if (draft)
        draft->Reset();
      for (std::size_t first = 0; first < prompt.size(); first += kBatch) {
        const auto rows = std::min(kBatch, prompt.size() - first);
        Embed(prompt.subspan(first, rows));
        const auto begin = std::max(first, audio_start),
                   end = std::min(first + rows, audio_start + audio_tokens);
        if (begin < end) {
          Check(hipMemcpyAsync(hidden.get() + (begin - first) * kHidden,
                               audio + (begin - audio_start) * kHidden,
                               (end - begin) * kHidden * sizeof(float),
                               hipMemcpyDeviceToDevice, stream),
                "inject audio embeddings");
          LaunchTextRoundBfloat16(hidden.get() + (begin - first) * kHidden,
                                  (end - begin) * kHidden, stream);
        }
        Run(rows, static_cast<std::uint32_t>(first), trace,
            first + rows == prompt.size());
      }
      if (trace) {
        trace->logits.resize(kVocab);
        Check(hipMemcpyAsync(trace->logits.data(), logits.get(),
                             kVocab * sizeof(float), hipMemcpyDeviceToHost,
                             stream),
              "trace logits");
        Fence();
      }
      Fence();
      attention_scores.Reset(0);
      std::vector<std::uint32_t> out;
      out.reserve(maximum);
      auto capture_teacher_logits = [&] {
        if (teacher.empty())
          return;
        const auto offset = trace->teacher_logits.size();
        trace->teacher_logits.resize(offset + kVocab);
        Check(hipMemcpyAsync(trace->teacher_logits.data() + offset,
                             logits.get(), kVocab * sizeof(float),
                             hipMemcpyDeviceToHost, stream),
              "trace teacher logits");
        Fence();
      };
      auto token = Select();
      capture_teacher_logits();
      out.push_back(token);
      if (callback && !callback(out))
        throw std::runtime_error("VibeVoice generation cancelled");
      std::size_t position = prompt.size();
      while ((!teacher.empty() || token != kEosToken) && out.size() < maximum) {
        const auto remaining = maximum - out.size();
        if (draft && remaining >= 2 && capacity - position >= dflash::kBlock) {
          if (draft->ContextTokens() != position)
            throw std::logic_error("target/draft context frontiers diverged");
          const auto proposals = draft->Propose(token, cancelled);
          const auto rows = std::min<std::size_t>(dflash::kBlock, remaining);
          std::vector<std::uint32_t> inputs;
          inputs.reserve(rows);
          inputs.push_back(token);
          inputs.insert(inputs.end(), proposals.begin(),
                        proposals.begin() + rows - 1);
          Embed(inputs);
          verifying_block = true;
          Run(rows, static_cast<std::uint32_t>(position), nullptr, true);
          verifying_block = false;
          std::vector<std::uint32_t> target(rows);
          for (std::size_t row = 0; row < rows; ++row) {
            LaunchTextArgmax(verification_logits.get() + row * kVocab,
                             selected.get(), kVocab, argmax.get(), stream);
            Check(hipMemcpyAsync(&target[row], selected.get(), 4,
                                 hipMemcpyDeviceToHost, stream),
                  "read target verification ID");
          }
          Fence();
          for (auto id : target)
            if (id >= kVocab)
              throw std::runtime_error(
                  "target verification has non-finite logits");
          const auto accepted = dflash::Accept(
              std::span(proposals).first(rows - 1), target, remaining);
          draft->CommitCaptured(accepted.committed_rows, cancelled);
          position += accepted.committed_rows;
          out.insert(out.end(), accepted.emitted.begin(),
                     accepted.emitted.end());
          token = out.back();
          if (trace) {
            ++trace->draft_cycles;
            trace->accepted_draft_tokens += accepted.accepted_proposals;
          }
          if (callback && !callback(out))
            throw std::runtime_error("VibeVoice generation cancelled");
          continue;
        }
        const auto input_token =
            teacher.empty() ? token : teacher[out.size() - 1];
        Embed(std::span(&input_token, 1));
        Run(1, static_cast<std::uint32_t>(position++), nullptr, true);
        token = Select();
        if (trace && draft)
          ++trace->plain_steps;
        capture_teacher_logits();
        out.push_back(token);
        if (callback && !callback(out))
          throw std::runtime_error("VibeVoice generation cancelled");
      }
      Fence();
      cancelled = {};
      active_draft = nullptr;
      verifying_block = false;
      return out;
    } catch (...) {
      (void)hipStreamSynchronize(stream);
      cancelled = {};
      active_draft = nullptr;
      verifying_block = false;
      throw;
    }
  }
  std::shared_ptr<DeviceWeights> weights;
  std::size_t capacity;
  AttentionMode attention_mode;
  Stream stream;
  Blas blas{stream};
  GemmLt lt;
  std::vector<Layer> layers;
  const void *embedding{}, *head{};
  const float* norm{};
  Buffer<float> hidden, q, k, v, attention, projection, gate, up, ffn;
  Buffer<hip_bfloat16> scratch;
  Buffer<float> key_cache, value_cache, logits, argmax, attention_scores;
  Buffer<std::uint32_t> ids, selected;
  std::function<bool()> cancelled;
  std::unique_ptr<AotAttention> aot_attention;
  DFlash* active_draft{nullptr};
  bool verifying_block{false};
  Buffer<float> verification_logits;
};
TextDecoder::TextDecoder(std::shared_ptr<DeviceWeights> w, std::size_t c,
                         AttentionMode attention)
    : impl_(std::make_unique<Impl>(std::move(w), c, attention)) {}
TextDecoder::~TextDecoder() = default;
std::vector<std::uint32_t> TextDecoder::Generate(
    std::span<const std::uint32_t> p, const float* a, std::size_t n,
    std::size_t m, const std::function<bool()>& c,
    const std::function<bool(std::span<const std::uint32_t>)>& cb, TextTrace* t,
    DFlash* draft) {
  return impl_->Generate(p, a, n, m, c, cb, t, {}, draft);
}

std::vector<std::uint32_t> TextDecoder::TraceTeacher(
    std::span<const std::uint32_t> prompt, const float* audio,
    std::size_t audio_tokens, std::span<const std::uint32_t> teacher,
    TextTrace& trace, const std::function<bool()>& cancelled) {
  if (teacher.empty())
    throw std::invalid_argument("teacher trace needs at least one ID");
  return impl_->Generate(prompt, audio, audio_tokens, teacher.size(), cancelled,
                         {}, &trace, teacher);
}

std::vector<float> TextDecoder::TraceVerification(
    std::span<const std::uint32_t> prompt, const float* audio,
    std::size_t audio_tokens, std::span<const std::uint32_t> inputs,
    const std::function<bool()>& cancelled) {
  if (inputs.empty() || inputs.size() > dflash::kBlock ||
      prompt.size() > impl_->capacity ||
      inputs.size() > impl_->capacity - prompt.size())
    throw std::invalid_argument("invalid target verification trace budget");
  for (auto id : inputs)
    if (id >= kVocab)
      throw std::invalid_argument(
          "verification input outside target vocabulary");
  // Rebuild the same complete prompt, then run one speculative input block.
  // Compare with ordinary M1 logits after exactly these previous teacher IDs.
  impl_->Generate(prompt, audio, audio_tokens, 1, cancelled, {}, nullptr);
  impl_->cancelled = cancelled;
  impl_->verifying_block = true;
  try {
    impl_->Embed(inputs);
    impl_->Run(inputs.size(), static_cast<std::uint32_t>(prompt.size()),
               nullptr, true);
    std::vector<float> result(inputs.size() * kVocab);
    Check(hipMemcpyAsync(result.data(), impl_->verification_logits.get(),
                         result.size() * sizeof(float), hipMemcpyDeviceToHost,
                         impl_->stream),
          "read target row logits");
    impl_->Fence();
    impl_->cancelled = {};
    impl_->verifying_block = false;
    return result;
  } catch (...) {
    (void)hipStreamSynchronize(impl_->stream);
    impl_->cancelled = {};
    impl_->verifying_block = false;
    throw;
  }
}

}  // namespace gufo::models::vibevoice::hip
