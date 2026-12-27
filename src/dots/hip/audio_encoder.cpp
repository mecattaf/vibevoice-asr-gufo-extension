// Derived from Gufo v0.41.0 src/models/qwen3_asr/{audio.cpp,
// hip/audio_encoder_runtime.cpp} (MIT, Copyright (c) 2026 gufo contributors;
// see THIRD_PARTY_NOTICES.md). Changes: one encoder for 24x1024 and 32x1280,
// the log-mel runs on the device, attention is windowed like the upstream
// cu_seqlens, long audio is convolved in batches, and the weights come from
// the shared DeviceWeights.
#include "audio_encoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>
#include <stdexcept>
#include <string>

#include "../../vibevoice/hip/blas.hpp"
#include "../prompt.hpp"
#include "audio_ops.hpp"

namespace gufo::models::dots::hip {
namespace {
namespace vh = vibevoice::hip;
using vh::Buffer;
using vh::Check;

constexpr std::size_t kConvBatch = 64;  // chunks per convolution launch
constexpr std::size_t kRowQuantum = 64;  // GEMM rows are rounded up to this
constexpr float kLayerNormEpsilon = 1.0e-5F;

std::size_t RoundUp(std::size_t value, std::size_t quantum) {
  return (value + quantum - 1U) / quantum * quantum;
}

// _get_feat_extract_output_lengths of the Qwen3 audio towers.
std::size_t ConvLength(std::size_t frames) {
  const std::size_t tail = frames % kChunkFrames;
  std::size_t tokens = frames / kChunkFrames * kConvTime;
  if (tail != 0U) {
    std::size_t length = (tail - 1U) / 2U + 1U;
    length = (length - 1U) / 2U + 1U;
    tokens += (length - 1U) / 2U + 1U;
  }
  return tokens;
}

double HertzToSlaneyMel(double hertz) {
  const double log_step = 27.0 / std::log(6.4);
  return hertz >= 1000.0 ? 15.0 + std::log(hertz / 1000.0) * log_step
                         : 3.0 * hertz / 200.0;
}
double SlaneyMelToHertz(double mel) {
  const double log_step = std::log(6.4) / 27.0;
  return mel >= 15.0 ? 1000.0 * std::exp(log_step * (mel - 15.0))
                     : 200.0 * mel / 3.0;
}

struct HostTables {
  std::vector<float> window, cosine, sine, filters;
  std::vector<int> bands;
};

// Hann window, DFT twiddles and the Slaney mel bank of WhisperFeatureExtractor
// (n_fft 400, 128 mels, 0..8000 Hz, norm slaney).
HostTables MakeHostTables() {
  HostTables t;
  t.window.resize(kFftSize);
  t.cosine.resize(kFftSize);
  t.sine.resize(kFftSize);
  for (std::size_t i = 0; i < kFftSize; ++i) {
    const double angle = 2.0 * std::numbers::pi * static_cast<double>(i) /
                         static_cast<double>(kFftSize);
    t.window[i] = static_cast<float>(0.5 - 0.5 * std::cos(angle));
    t.cosine[i] = static_cast<float>(std::cos(angle));
    t.sine[i] = static_cast<float>(-std::sin(angle));
  }
  std::vector<double> edges(kMelBins + 2U);
  const double low = HertzToSlaneyMel(0.0), high = HertzToSlaneyMel(8000.0);
  for (std::size_t i = 0; i < edges.size(); ++i)
    edges[i] = SlaneyMelToHertz(low + (high - low) * static_cast<double>(i) /
                                          static_cast<double>(kMelBins + 1U));
  t.filters.assign(kFrequencyBins * kMelBins, 0.0F);
  t.bands.assign(2U * kMelBins, 0);
  for (std::size_t mel = 0; mel < kMelBins; ++mel) {
    bool seen = false;
    for (std::size_t bin = 0; bin < kFrequencyBins; ++bin) {
      const double frequency = 8000.0 * static_cast<double>(bin) /
                               static_cast<double>(kFrequencyBins - 1U);
      const double left = edges[mel], center = edges[mel + 1U],
                   right = edges[mel + 2U];
      const double triangle =
          std::max(0.0, std::min((frequency - left) / (center - left),
                                 (right - frequency) / (right - center)));
      const float value = static_cast<float>(triangle * 2.0 / (right - left));
      t.filters[bin * kMelBins + mel] = value;
      if (value != 0.0F) {
        if (!seen)
          t.bands[2U * mel] = static_cast<int>(bin);
        seen = true;
        t.bands[2U * mel + 1U] = static_cast<int>(bin + 1U);
      }
    }
  }
  return t;
}

template<class T>
Buffer<T> UploadTable(const std::vector<T>& values) {
  Buffer<T> buffer(values.size());
  Check(hipMemcpy(buffer.get(), values.data(), values.size() * sizeof(T),
                  hipMemcpyHostToDevice),
        "upload dots audio table");
  return buffer;
}

struct Layer {
  const hip_bfloat16 *q, *qb, *k, *kb, *v, *vb, *o, *ob;
  const hip_bfloat16 *attention_norm, *attention_norm_bias;
  const hip_bfloat16 *fc1, *fc1_bias, *fc2, *fc2_bias;
  const hip_bfloat16 *final_norm, *final_norm_bias;
};
}  // namespace

struct AudioEncoder::Impl {
  Impl(std::shared_ptr<vh::DeviceWeights> w, const ModelConfig& c)
      : weights(std::move(w)),
        config(c),
        audio(c.audio),
        blas(stream),
        tables_host(MakeHostTables()) {
    if (audio.mel_bins != kMelBins || audio.conv_hidden != kConvChannels ||
        2U * audio.window != kChunkFrames || audio.hidden != audio.heads * kHeadDim ||
        audio.window_inference % kChunkFrames != 0U ||
        audio.window_inference == 0U)
      throw std::invalid_argument("unsupported dots audio tower geometry");
    window_tokens = audio.window_inference / kChunkFrames * kConvTime;
    window_buffer = UploadTable(tables_host.window);
    cosine_buffer = UploadTable(tables_host.cosine);
    sine_buffer = UploadTable(tables_host.sine);
    filter_buffer = UploadTable(tables_host.filters);
    band_buffer = UploadTable(tables_host.bands);
    mel_tables = {window_buffer.get(), cosine_buffer.get(), sine_buffer.get(),
                  filter_buffer.get(), band_buffer.get()};
    max_key.Reset(1);
    finite_flag.Reset(1);

    const std::size_t H = audio.hidden;
    conv1_w = weights->Bf16("thinker.audio_tower.conv2d1.weight", {480, 1, 3, 3});
    conv1_b = weights->Bf16("thinker.audio_tower.conv2d1.bias", {480});
    conv2_b = weights->Bf16("thinker.audio_tower.conv2d2.bias", {480});
    conv3_b = weights->Bf16("thinker.audio_tower.conv2d3.bias", {480});
    PackConvolution("thinker.audio_tower.conv2d2.weight", conv2_w);
    PackConvolution("thinker.audio_tower.conv2d3.weight", conv3_w);
    conv_out = weights->Bf16("thinker.audio_tower.conv_out.weight",
                             {H, kConvFlattened});
    for (std::size_t i = 0; i < audio.layers; ++i) {
      const auto name = [&](const char* suffix) {
        return "thinker.audio_tower.layers." + std::to_string(i) + "." + suffix;
      };
      const auto matrix = [&](const char* suffix, std::size_t rows,
                              std::size_t columns) {
        return weights->Bf16(name(suffix), {rows, columns});
      };
      const auto vector = [&](const char* suffix, std::size_t n) {
        return weights->Bf16(name(suffix), {n});
      };
      layers.push_back(Layer{
          matrix("self_attn.q_proj.weight", H, H), vector("self_attn.q_proj.bias", H),
          matrix("self_attn.k_proj.weight", H, H), vector("self_attn.k_proj.bias", H),
          matrix("self_attn.v_proj.weight", H, H), vector("self_attn.v_proj.bias", H),
          matrix("self_attn.out_proj.weight", H, H),
          vector("self_attn.out_proj.bias", H),
          vector("self_attn_layer_norm.weight", H),
          vector("self_attn_layer_norm.bias", H),
          matrix("fc1.weight", audio.intermediate, H),
          vector("fc1.bias", audio.intermediate),
          matrix("fc2.weight", H, audio.intermediate), vector("fc2.bias", H),
          vector("final_layer_norm.weight", H), vector("final_layer_norm.bias", H)});
    }
    ln_post = weights->Bf16("thinker.audio_tower.ln_post.weight", {H});
    ln_post_bias = weights->Bf16("thinker.audio_tower.ln_post.bias", {H});
    proj1 = weights->Bf16("thinker.audio_tower.proj1.weight", {H, H});
    proj1_bias = weights->Bf16("thinker.audio_tower.proj1.bias", {H});
    proj2 = weights->Bf16("thinker.audio_tower.proj2.weight", {audio.output, H});
    proj2_bias = weights->Bf16("thinker.audio_tower.proj2.bias", {audio.output});
    Check(hipStreamSynchronize(stream), "dots audio weights");
  }

  void PackConvolution(const char* name, Buffer<hip_bfloat16>& packed) {
    const auto* original = weights->Bf16(name, {480, 480, 3, 3});
    packed.Reset(480U * 480U * 9U);
    LaunchPackConvolutionWeights(original, packed.get(), stream);
    Check(hipStreamSynchronize(stream), "pack dots convolution weights");
  }

  void Stop(const std::function<bool()>& cancelled) {
    if (cancelled && cancelled())
      throw std::runtime_error("dots audio encoding cancelled");
  }

  void Gemm(const hip_bfloat16* weight, const void* input, float* output,
            std::size_t rows, std::size_t out, std::size_t in) {
    rows = RoundUp(rows, kRowQuantum);  // buffers hold the padding rows
    if (!lt.Run(weight, input, output, rows, out, in, stream))
      vh::LaunchGemmBf16(blas, weight, input, output, rows, out, in, stream);
  }

  void Reserve(std::size_t samples, std::size_t frames, std::size_t chunks,
               std::size_t tokens) {
    const std::size_t H = audio.hidden;
    const std::size_t rows = RoundUp(tokens, kRowQuantum);
    if (samples > pcm.size())
      pcm.Reset(samples);
    if (frames * kMelBins > log_mel.size())
      log_mel.Reset(frames * kMelBins);
    if (!chunk_input.size()) {
      chunk_input.Reset(kConvBatch * kMelBins * kChunkFrames);
      conv1.Reset(kConvBatch * kConvChannels * 64U * 50U);
      conv2.Reset(kConvBatch * kConvChannels * 32U * 25U);
      conv3.Reset(kConvBatch * kConvChannels * 16U * kConvTime);
      layout.Reset(RoundUp(kConvBatch * kConvTime, kRowQuantum) *
                   kConvFlattened);
    }
    const std::size_t conv_rows = RoundUp(chunks * kConvTime, kRowQuantum) + kRowQuantum;
    if (conv_rows * H > projected.size())
      projected.Reset(conv_rows * H);
    if (rows > capacity) {
      capacity = rows;
      hidden.Reset(rows * H);
      normalized.Reset(rows * std::max(H, audio.intermediate));
      q.Reset(rows * H);
      k.Reset(rows * H);
      v.Reset(rows * H);
      heads.Reset(AttentionHeadsSize(rows, audio.heads));
      attention.Reset(rows * H);
      projection.Reset(rows * std::max(H, audio.output));
      ffn.Reset(rows * audio.intermediate);
    }
  }

  const float* Encode(std::span<const float> samples,
                      const std::function<bool()>& cancelled,
                      AudioTrace* trace) {
    Stop(cancelled);
    const std::size_t frames = FrameCount(config.family, samples.size());
    const std::size_t tokens = AudioTokenCount(config.family, frames);
    if (frames == 0U || tokens == 0U || tokens != ConvLength(frames))
      throw std::invalid_argument("dots audio is too short to encode");
    // Upstream frames = samples / hop. A count beyond that means the
    // upstream zero-pads the waveform; one below means it cuts it.
    const std::size_t natural = samples.size() / kHopLength;
    const std::size_t used = frames == natural ? samples.size()
                                               : frames * kHopLength;
    if (used <= kFftSize / 2U)
      throw std::invalid_argument("dots audio is too short for reflect padding");
    const std::size_t chunks = (frames + kChunkFrames - 1U) / kChunkFrames;
    const std::size_t H = audio.hidden;
    Reserve(used, frames, chunks, tokens);
    try {
      Upload(samples.first(std::min(used, samples.size())), used);
      Check(hipMemsetAsync(max_key.get(), 0, sizeof(std::uint32_t), stream),
            "dots mel key");
      LaunchLogMel(pcm.get(), used, frames, mel_tables, log_mel.get(),
                   max_key.get(), stream);
      if (trace) {
        trace->mel.assign(frames * kMelBins, 0.0F);
        Buffer<float> normalized_mel(frames * kMelBins);
        LaunchNormalizedMel(log_mel.get(), max_key.get(), normalized_mel.get(),
                            frames, stream);
        Check(hipMemcpyAsync(trace->mel.data(), normalized_mel.get(),
                             trace->mel.size() * sizeof(float),
                             hipMemcpyDeviceToHost, stream),
              "copy dots mel");
        Check(hipStreamSynchronize(stream), "dots mel trace");
      }
      for (std::size_t first = 0; first < chunks; first += kConvBatch) {
        const std::size_t count = std::min(kConvBatch, chunks - first);
        LaunchChunkLogMel(log_mel.get(), max_key.get(), chunk_input.get(),
                          frames, first, count, stream);
        LaunchConvolution3x3(chunk_input.get(), conv1_w, conv1_b, conv1.get(),
                             count, 1, 128, 100, stream);
        LaunchConvolution3x3(conv1.get(), conv2_w.get(), conv2_b, conv2.get(),
                             count, 480, 64, 50, stream);
        LaunchConvolution3x3(conv2.get(), conv3_w.get(), conv3_b, conv3.get(),
                             count, 480, 32, 25, stream);
        LaunchConvOutputLayout(conv3.get(), layout.get(), count, stream);
        Gemm(conv_out, layout.get(), projected.get() + first * kConvTime * H,
             count * kConvTime, H, kConvFlattened);
        if (cancelled) {
          Check(hipStreamSynchronize(stream), "dots audio convolution");
          Stop(cancelled);
        }
      }
      if (trace) {
        trace->convolution.assign(tokens * H, 0.0F);
        Check(hipMemcpyAsync(trace->convolution.data(), projected.get(),
                             trace->convolution.size() * sizeof(float),
                             hipMemcpyDeviceToHost, stream),
              "copy dots convolution");
      }
      LaunchAddPosition(projected.get(), hidden.get(), tokens, H, stream);
      for (const Layer& layer : layers) {
        if (cancelled) {
          Check(hipStreamSynchronize(stream), "dots audio layer");
          Stop(cancelled);
        }
        LaunchLayerNormToBfloat16(hidden.get(), layer.attention_norm,
                                  layer.attention_norm_bias, normalized.get(),
                                  tokens, H, kLayerNormEpsilon, stream);
        Gemm(layer.q, normalized.get(), q.get(), tokens, H, H);
        Gemm(layer.k, normalized.get(), k.get(), tokens, H, H);
        Gemm(layer.v, normalized.get(), v.get(), tokens, H, H);
        LaunchSplitAttentionHeads({q.get(), k.get(), v.get()},
                                  {layer.qb, layer.kb, layer.vb}, heads.get(),
                                  tokens, audio.heads, stream);
        LaunchSelfAttention(heads.get(), attention.get(), tokens, audio.heads,
                            full_attention ? RoundUp(tokens, 8U) : window_tokens,
                            stream);
        Gemm(layer.o, attention.get(), projection.get(), tokens, H, H);
        LaunchBiasedResidualAddBfloat16(hidden.get(), projection.get(),
                                        layer.ob, tokens, H, stream);
        LaunchLayerNormToBfloat16(hidden.get(), layer.final_norm,
                                  layer.final_norm_bias, normalized.get(),
                                  tokens, H, kLayerNormEpsilon, stream);
        Gemm(layer.fc1, normalized.get(), ffn.get(), tokens, audio.intermediate,
             H);
        LaunchBiasGeluToBfloat16(ffn.get(), layer.fc1_bias, normalized.get(),
                                 tokens, audio.intermediate, stream);
        Gemm(layer.fc2, normalized.get(), projection.get(), tokens, H,
             audio.intermediate);
        LaunchBiasedResidualAddBfloat16(hidden.get(), projection.get(),
                                        layer.fc2_bias, tokens, H, stream);
      }
      LaunchLayerNormToBfloat16(hidden.get(), ln_post, ln_post_bias,
                                normalized.get(), tokens, H,
                                kLayerNormEpsilon, stream);
      Gemm(proj1, normalized.get(), projection.get(), tokens, H, H);
      LaunchBiasGeluToBfloat16(projection.get(), proj1_bias, normalized.get(),
                               tokens, H, stream);
      Gemm(proj2, normalized.get(), projection.get(), tokens, audio.output, H);
      LaunchBiasRoundBfloat16(projection.get(), proj2_bias, tokens,
                              audio.output, stream);
      std::uint32_t finite = 1U;
      Check(hipMemcpyAsync(finite_flag.get(), &finite, sizeof(finite),
                           hipMemcpyHostToDevice, stream),
            "dots finite flag");
      LaunchAllFinite(projection.get(), tokens * audio.output,
                      finite_flag.get(), stream);
      Check(hipMemcpyAsync(&finite, finite_flag.get(), sizeof(finite),
                           hipMemcpyDeviceToHost, stream),
            "dots finite result");
      if (trace) {
        trace->projected.assign(tokens * audio.output, 0.0F);
        Check(hipMemcpyAsync(trace->projected.data(), projection.get(),
                             trace->projected.size() * sizeof(float),
                             hipMemcpyDeviceToHost, stream),
              "copy dots audio features");
      }
      Check(hipStreamSynchronize(stream), "dots audio encoder");
      Check(hipGetLastError(), "dots audio kernel");
      if (finite == 0U)
        throw std::runtime_error(
            "dots audio encoder produced non-finite embeddings");
    } catch (...) {
      (void)hipStreamSynchronize(stream);
      throw;
    }
    last_tokens = tokens;
    return projection.get();
  }

  // Synchronous staged copy, so HIP never registers the caller's pages.
  void Upload(std::span<const float> samples, std::size_t used) {
    constexpr std::size_t kStage = 1U << 19;  // floats
    std::vector<float> stage(std::min(kStage, samples.size()));
    for (std::size_t at = 0; at < samples.size(); at += stage.size()) {
      const std::size_t n = std::min(stage.size(), samples.size() - at);
      std::memcpy(stage.data(), samples.data() + at, n * sizeof(float));
      Check(hipMemcpy(pcm.get() + at, stage.data(), n * sizeof(float),
                      hipMemcpyHostToDevice),
            "upload dots audio");
    }
    if (used > samples.size())
      Check(hipMemsetAsync(pcm.get() + samples.size(), 0,
                           (used - samples.size()) * sizeof(float), stream),
            "pad dots audio");
  }

  std::shared_ptr<vh::DeviceWeights> weights;
  ModelConfig config;
  AudioConfig audio;
  vh::Stream stream;
  vh::Blas blas;
  vh::GemmLt lt;
  HostTables tables_host;
  std::size_t window_tokens{}, capacity{}, last_tokens{};
  bool full_attention{false};
  Buffer<float> window_buffer, cosine_buffer, sine_buffer, filter_buffer;
  Buffer<int> band_buffer;
  MelTables mel_tables{};
  Buffer<std::uint32_t> max_key, finite_flag;
  const hip_bfloat16 *conv1_w{}, *conv1_b{}, *conv2_b{}, *conv3_b{}, *conv_out{};
  Buffer<hip_bfloat16> conv2_w, conv3_w;
  std::vector<Layer> layers;
  const hip_bfloat16 *ln_post{}, *ln_post_bias{}, *proj1{}, *proj1_bias{},
      *proj2{}, *proj2_bias{};
  Buffer<float> pcm, log_mel, projected, hidden, q, k, v, projection, ffn;
  Buffer<hip_bfloat16> chunk_input, conv1, conv2, conv3, layout, normalized,
      heads, attention;
};

AudioEncoder::AudioEncoder(std::shared_ptr<vibevoice::hip::DeviceWeights> weights,
                           const ModelConfig& config)
    : impl_(std::make_unique<Impl>(std::move(weights), config)) {}
AudioEncoder::~AudioEncoder() = default;
const float* AudioEncoder::Encode(std::span<const float> pcm16k,
                                  const std::function<bool()>& cancelled,
                                  AudioTrace* trace) {
  return impl_->Encode(pcm16k, cancelled, trace);
}
std::size_t AudioEncoder::tokens() const { return impl_->last_tokens; }
void AudioEncoder::SetFullAttention(bool full) { impl_->full_attention = full; }

}  // namespace gufo::models::dots::hip
