#pragma once
#include <functional>

#include "device.hpp"
namespace gufo::models::vibevoice::hip {
class DFlash;
struct TextTrace {
  std::vector<float> layer0, logits;
  // Diagnostic-only raw logits, one vocabulary row per forced teacher step.
  // Each step runs the ordinary single-token decode using the preceding
  // teacher ID, so a teacher prefix never changes prefill arithmetic.
  std::vector<float> teacher_logits;
  std::size_t draft_cycles{0}, accepted_draft_tokens{0}, plain_steps{0};
};
class TextDecoder {
public:
  TextDecoder(std::shared_ptr<DeviceWeights> weights, std::size_t context,
              AttentionMode attention = AttentionMode::kEager);
  ~TextDecoder();
  std::vector<std::uint32_t> Generate(
      std::span<const std::uint32_t> prompt, const float* audio,
      std::size_t audio_tokens, std::size_t maximum_new_tokens,
      const std::function<bool()>& cancelled,
      const std::function<bool(std::span<const std::uint32_t>)>& on_tokens = {},
      TextTrace* trace = nullptr, DFlash* draft = nullptr);
  std::vector<std::uint32_t> TraceTeacher(
      std::span<const std::uint32_t> prompt, const float* audio,
      std::size_t audio_tokens, std::span<const std::uint32_t> teacher,
      TextTrace& trace, const std::function<bool()>& cancelled = {});
  std::vector<float> TraceVerification(
      std::span<const std::uint32_t> prompt, const float* audio,
      std::size_t audio_tokens, std::span<const std::uint32_t> inputs,
      const std::function<bool()>& cancelled = {});

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace gufo::models::vibevoice::hip
