// The request flow follows src/vibevoice/runner.cpp of this extension.
#include "runner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <functional>
#include <gufo/ext/audio.hpp>
#include <mutex>
#include <stdexcept>

#include "../vibevoice/device_failure.hpp"
#include "../vibevoice/model_files.hpp"
#include "../vibevoice/request.hpp"
#include "hip/audio_encoder.hpp"
#include "hip/text_decoder.hpp"
#include "prompt.hpp"
#include "selector.hpp"
#include "tokenizer.hpp"
#include "transcript.hpp"

namespace gufo::models::dots {
namespace {
using Clock = std::chrono::steady_clock;
namespace vv = gufo::models::vibevoice;

double Millis(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}
constexpr std::uint64_t kMaximumAudioSeconds = 1200;  // upstream's own limit
// The encoder reflect-pads by half its 400-point FFT and needs more samples.
constexpr std::size_t kMinimumAudioSamples = 201;
constexpr std::size_t kMaximumNewTokens = 22000;
// Streaming re-decodes the whole output, so publish every few tokens only.
constexpr std::size_t kStreamStride = 16;

ModelConfig ReadConfig(const std::filesystem::path& directory) {
  return ParseConfig(vv::ReadJson(directory / "config.json"));
}

std::size_t CheckedContext(const ModelConfig& config, std::size_t context) {
  if (context == 0 || context > config.text.maximum_positions)
    throw std::invalid_argument(
        "--context must be between 1 and " +
        std::to_string(config.text.maximum_positions) + " for " +
        std::string(ModelName(config.family)));
  return context;
}

class Runner final : public ext::AsrRunner {
public:
  Runner(Family family, const ext::AsrRunnerOptions& options)
      : files_(std::make_shared<vv::ModelFiles>(
            options.model_root,
            [family](const json::Value& config) {
              if (ParseConfig(config).family != family)
                throw std::invalid_argument(
                    "checkpoint is not a " + std::string(ModelName(family)));
            })),
        config_(ReadConfig(options.model_root)),
        tokenizer_(std::make_shared<const Tokenizer>(options.model_root)),
        weights_(std::make_shared<vibevoice::hip::DeviceWeights>(files_)),
        encoder_(weights_, config_),
        context_capacity_(CheckedContext(config_, options.maximum_context_tokens)),
        decoder_(weights_, config_.text, context_capacity_) {
    if (!options.projector_path.empty())
      throw std::invalid_argument(std::string(ModelName(family)) +
                                  " does not take --mmproj");
    int device;
    vibevoice::hip::Check(hipGetDevice(&device), "dots current HIP device");
    hipDeviceProp_t prop{};
    vibevoice::hip::Check(hipGetDeviceProperties(&prop, device),
                          "dots HIP device properties");
    device_ = prop.name;
  }
  std::string ModelId() const override {
    return std::string(ModelName(config_.family));
  }
  std::string BackendName() const override { return "dots-native-hip"; }
  // For a request that names no budget; half the context leaves room for the
  // audio placeholders, as for VibeVoice.
  std::size_t DefaultNewTokens() const override {
    return std::clamp<std::size_t>(context_capacity_ / 2, 1, kMaximumNewTokens);
  }
  std::size_t MaximumNewTokens() const override { return kMaximumNewTokens; }
  std::uint64_t MaximumAudioSeconds() const override {
    return kMaximumAudioSeconds;
  }
  std::uint32_t InputSampleRate() const override { return kSampleRate; }

  bool Transcribe(const ext::TranscriptionRequest& request,
                  const ext::CancellationCheck& stopped,
                  ext::TranscriptionResult* result,
                  std::string* error) override {
    if (!result) {
      if (error)
        *error = "null dots transcription result";
      return false;
    }
    *result = {};
    const auto started = Clock::now();
    std::unique_lock lock(mutex_);
    result->timings.queue_ms = Millis(started);
    try {
      if (quarantined_)
        throw std::runtime_error(
            "dots HIP runner quarantined after execution failure; "
            "unload/reload required");
      if (stopped && stopped())
        throw std::runtime_error("dots transcription cancelled");
      if (request.max_new_tokens == 0)
        throw std::invalid_argument("dots token budget must be positive");
      const auto decode = Clock::now();
      std::vector<float> decoded_audio;
      std::span<const float> audio = request.pcm16k;
      if (audio.empty()) {
        if (request.wav.empty())
          throw std::invalid_argument("dots needs WAV or 16 kHz PCM audio");
        const core::AudioLimits limits{.max_channels = 8,
                                       .min_sample_rate = 8000,
                                       .max_sample_rate = 192000,
                                       .max_seconds = MaximumAudioSeconds(),
                                       .max_pcm_bits = 32,
                                       .downmix_mono = true};
        const auto decoded = core::DecodeAudio(request.wav, limits, stopped);
        decoded_audio =
            core::Resample(decoded.samples, decoded.sample_rate, kSampleRate);
        audio = decoded_audio;
      }
      result->sample_rate = kSampleRate;
      result->audio_samples = audio.size();
      result->timings.decode_audio_ms = Millis(decode);
      if (audio.size() < kMinimumAudioSamples ||
          audio.size() > kMaximumAudioSeconds * kSampleRate ||
          !std::ranges::all_of(audio,
                               [](float v) { return std::isfinite(v); })) {
        result->invalid_audio = true;
        throw std::invalid_argument(
            "dots audio must be finite, longer than " +
            std::to_string(kMinimumAudioSamples - 1) +
            " samples and at most " +
            std::to_string(kMaximumAudioSeconds) + " seconds");
      }
      const auto feature = Clock::now();
      result->mel_frames = FrameCount(config_.family, audio.size());
      Prompt prompt;
      try {
        // request.language and request.context are accepted and ignored:
        // upstream's prompt has no slot for either.
        prompt = BuildPrompt(config_, *tokenizer_, audio.size());
      } catch (const std::invalid_argument& e) {
        throw vv::InvalidPrompt(e.what());
      }
      result->timings.feature_extraction_ms = Millis(feature);
      if (prompt.audio_tokens == 0) {
        result->invalid_audio = true;
        throw std::invalid_argument("dots audio is too short to transcribe");
      }
      result->prompt_tokens = prompt.ids.size();
      if (prompt.ids.size() > context_capacity_ ||
          request.max_new_tokens > context_capacity_ - prompt.ids.size())
        throw vv::InvalidPrompt(
            "dots prompt of " + std::to_string(prompt.ids.size()) +
            " tokens plus output budget of " +
            std::to_string(request.max_new_tokens) + " exceeds --context " +
            std::to_string(context_capacity_));
      const std::function<bool()> cancelled = [&] {
        return stopped && stopped();
      };
      const auto encode = Clock::now();
      const float* embeddings = vv::DeviceStep(quarantined_, [&] {
        return encoder_.Encode(audio, cancelled);
      });
      result->timings.audio_encoder_ms = Millis(encode);
      result->audio_tokens = encoder_.tokens();
      if (result->audio_tokens != prompt.audio_tokens)
        throw std::logic_error("dots audio slot count differs from the prompt");

      std::string published;
      const auto publish = [&](std::span<const std::uint32_t> ids) {
        if (!request.on_text)
          return true;
        const auto text = CompletePrefixText(tokenizer_->Decode(ids, true));
        if (!text.starts_with(published))
          throw std::runtime_error("dots complete JSON prefix revised");
        if (text.size() == published.size())
          return true;
        published = text;
        return request.on_text(text);
      };
      const auto generate = Clock::now();
      TokenSelector selector(tokenizer_, config_, UpstreamPolicy(config_.family));
      auto& ids = result->generated_ids;
      auto logits = vv::DeviceStep(quarantined_, [&] {
        return decoder_.Prefill(prompt.ids, config_.audio_token, embeddings,
                                prompt.audio_tokens,
                                cancelled);
      });
      while (true) {
        ids.push_back(selector.Next(logits));
        if (selector.Finished() || ids.size() >= request.max_new_tokens)
          break;
        if (stopped && stopped())
          throw std::runtime_error("dots transcription cancelled");
        if (ids.size() % kStreamStride == 0 && !publish(ids))
          throw std::runtime_error("dots transcription cancelled");
        logits = vv::DeviceStep(quarantined_,
                                [&] { return decoder_.Step(ids.back()); });
      }
      result->timings.text_decoder_ms = Millis(generate);
      result->generated_token_count = ids.size();
      result->decoded = tokenizer_->Decode(ids, false);
      // The model's JSON output is documented as raw_model_text.
      result->report_raw_model_text = true;
      const auto plain = tokenizer_->Decode(ids, true);
      const bool complete = selector.Finished();
      result->incomplete = !complete;
      try {
        ParseTranscript(plain,
                        static_cast<double>(audio.size()) / kSampleRate, result);
        if (!result->segments.empty() && !result->segment_timestamp_source)
          result->segment_timestamp_source =
              ext::TranscriptionTimestampSource::kNative;
        result->alignment_status = complete ? "complete" : "partial";
      } catch (const std::exception& failure) {
        // No repaired JSON and no invented rows: keep the segments the model
        // finished and say so.
        result->segments.clear();
        result->segment_timestamp_source.reset();
        result->text = CompletePrefixText(plain);
        result->incomplete = true;
        result->alignment_status = "unavailable";
        result->timestamp_failure_reason =
            std::string("native structured output: ") + failure.what();
      }
      if (!complete)
        result->timestamp_failure_reason =
            "native decoder did not reach end-of-turn within output budget";
      if (request.on_text && (!result->text.starts_with(published) ||
                              (result->text.size() != published.size() &&
                               !request.on_text(result->text))))
        throw std::runtime_error(
            "dots output cancelled or final text revised");
      const ext::TranscriptionDeviceProof proof{.backend = "hip",
                                                .device_type = "gpu",
                                                .device_name = device_,
                                                .execution_verified = true,
                                                .cpu_fallback = false};
      result->inference_provenance = ext::TranscriptionInferenceProvenance{
          .source = std::string(ModelName(config_.family)) +
                    (config_.family == Family::kMini
                         ? ":native-hip:bf16-qwen3-asr-v1"
                         : ":native-hip:bf16-qwen3-omni-moe-v1"),
          .audio_encoder = proof,
          .text_decoder = proof};
      result->chunks = 1;
      result->timings.total_ms = Millis(started);
      return true;
    } catch (const core::AudioError& e) {
      result->invalid_audio = true;
      if (error)
        *error = e.what();
    } catch (const vv::InvalidPrompt& e) {
      vv::MarkInvalidPrompt(*result);
      if (error)
        *error = e.what();
    } catch (const std::exception& e) {
      if (error)
        *error = e.what();
    }
    result->timings.total_ms = Millis(started);
    return false;
  }

private:
  std::shared_ptr<vv::ModelFiles> files_;
  ModelConfig config_;
  std::shared_ptr<const Tokenizer> tokenizer_;
  std::shared_ptr<vibevoice::hip::DeviceWeights> weights_;
  hip::AudioEncoder encoder_;
  std::size_t context_capacity_;
  hip::TextDecoder decoder_;
  std::string device_;
  std::mutex mutex_;
  bool quarantined_{};
};
}  // namespace

std::unique_ptr<ext::AsrRunner> CreateRunner(
    Family family, const ext::AsrRunnerOptions& options, std::string* error) {
  try {
    return std::make_unique<Runner>(family, options);
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return {};
  }
}

bool Resolve(Family family, std::string_view directory, std::string* error) {
  try {
    const std::filesystem::path root(directory);
    if (ReadConfig(root).family != family)
      throw std::invalid_argument("checkpoint is not a " +
                                  std::string(ModelName(family)));
    for (const auto* file : {"tokenizer.json"})
      if (!std::filesystem::is_regular_file(root / file))
        throw std::invalid_argument(std::string("missing ") + file);
    if (!std::filesystem::is_regular_file(root / "model.safetensors.index.json") &&
        !std::filesystem::is_regular_file(root / "model.safetensors"))
      throw std::invalid_argument("missing safetensors weights");
    return true;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return false;
  }
}
}  // namespace gufo::models::dots
