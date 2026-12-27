// Prompt and TM2S time-marker layout, ported from dots.scribe (Apache-2.0,
// rednote-hilab): mini.py audio_span/chat_prompt and time_markers.py.
#include "prompt.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "prompt_text.hpp"

namespace gufo::models::dots {
namespace {
// Both families' audio encoders: each full second of 100 frames gives 13 slots,
// the remainder is reduced by three stride-2 steps, each rounded up.
std::size_t Slots(std::size_t frames) {
  return 13 * (frames / 100) + (frames % 100 + 7) / 8;
}
std::size_t CheckedFrames(Family family, std::size_t samples) {
  const auto frames = FrameCount(family, samples);
  if (frames == 0)
    throw std::invalid_argument("audio is shorter than one mel frame");
  return frames;
}
}  // namespace

std::size_t FrameCount(Family, std::size_t samples) {
  // Transformers' WhisperFeatureExtractor trims the mask to samples // hop.
  return samples / kHopLength;
}

std::size_t AudioTokenCount(Family, std::size_t frames) { return Slots(frames); }

std::vector<TimeMarker> TimeMarkers(Family family, std::size_t samples) {
  const auto frames = CheckedFrames(family, samples);
  const auto slots = Slots(frames);
  std::vector<TimeMarker> markers;
  if (family == Family::kMini) {
    // index = ceil(second * 100 * slots / frames), exact in integers.
    const std::size_t seconds = frames / 100;
    for (std::size_t s = 0; s <= seconds; s += 2) {
      const std::size_t index = (s * 100 * slots + frames - 1) / frames;
      if (index >= slots)
        break;
      markers.push_back({index, static_cast<std::uint32_t>(s)});
    }
  } else {
    // Same double arithmetic as time_marker_layout (duration_s = len / sr).
    const double duration = static_cast<double>(samples) / kSampleRate;
    const double frame_s = duration / static_cast<double>(slots);
    for (std::size_t i = 0;; ++i) {
      const double seconds = static_cast<double>(i) * 2.0;
      const double offset = std::ceil(seconds / frame_s - 1e-9);
      if (offset >= static_cast<double>(slots))
        break;
      markers.push_back({static_cast<std::size_t>(offset),
                         static_cast<std::uint32_t>(i * 2)});
    }
  }
  return markers;
}

Prompt BuildPrompt(const ModelConfig& config, const Tokenizer& tokenizer,
                   std::size_t samples, std::string_view context,
                   std::string_view language) {
  // Upstream's prompt has no place for hints or a language.
  if (!context.empty())
    throw std::invalid_argument("dots.scribe has no prompt slot for context");
  if (!language.empty())
    throw std::invalid_argument("dots.scribe has no prompt slot for language");
  const auto markers = TimeMarkers(config.family, samples);
  const auto slots = AudioTokenCount(config.family,
                                     FrameCount(config.family, samples));

  Prompt prompt;
  prompt.audio_tokens = slots;
  auto& ids = prompt.ids;
  const auto text = [&](std::string_view s) {
    const auto part = tokenizer.Encode(s);
    ids.insert(ids.end(), part.begin(), part.end());
  };
  const auto special = [&](std::string_view s) {
    ids.push_back(tokenizer.SpecialId(s));
  };
  const auto audio = [&] {
    special("<|audio_start|>");
    std::size_t previous = 0;
    for (const auto& m : markers) {
      ids.insert(ids.end(), m.slot - previous, config.audio_token);
      text(std::to_string(m.second));
      previous = m.slot;
    }
    ids.insert(ids.end(), slots - previous, config.audio_token);
    special("<|audio_end|>");
  };

  special("<|im_start|>");
  text(std::string("system\n") + kSystemPrompt);
  special("<|im_end|>");
  text("\n");
  special("<|im_start|>");
  text("user\n");
  if (config.family == Family::kMini) {
    audio();
    text(kUserPrompt);
  } else {
    text(kUserPrompt);
    audio();
  }
  special("<|im_end|>");
  text("\n");
  special("<|im_start|>");
  text("assistant\n");
  return prompt;
}

std::size_t DefaultTokenBudget(Family family, std::size_t samples) {
  const double duration = static_cast<double>(samples) / kSampleRate;
  if (family == Family::kMini) {
    // mini.py vllm_budgets: 22000, 44000 above 20 minutes.
    return duration > 20 * 60 ? 44000 : 22000;
  }
  // hf_runtime: min(22000, max(4096, int(duration_s * 18) + 2048)).
  const auto estimate = static_cast<std::size_t>(duration * 18) + 2048;
  return std::min<std::size_t>(22000, std::max<std::size_t>(4096, estimate));
}
}  // namespace gufo::models::dots
