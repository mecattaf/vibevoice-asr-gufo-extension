#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "config.hpp"
#include "tokenizer.hpp"

namespace gufo::models::dots {

// Mel frames of `samples` 16 kHz samples, as each upstream preprocessor counts.
std::size_t FrameCount(Family family, std::size_t samples);
// Audio encoder output slots for `frames` mel frames.
std::size_t AudioTokenCount(Family family, std::size_t frames);

// One time marker: written before audio slot `slot`.
struct TimeMarker {
  std::size_t slot{};
  std::uint32_t second{};
  bool operator==(const TimeMarker&) const = default;
};
// TM2S: a marker every two seconds, by each upstream's own exact rule.
std::vector<TimeMarker> TimeMarkers(Family family, std::size_t samples);

struct Prompt {
  std::vector<std::uint32_t> ids;  // audio_token repeated once per slot
  std::size_t audio_tokens{};
};
// Family-specific order: Mini places audio before the user text, Omni after.
// Upstream's prompt has no slot for a language or context hint, so there are
// no such parameters: the runner accepts those request fields and ignores them.
Prompt BuildPrompt(const ModelConfig& config, const Tokenizer& tokenizer,
                   std::size_t samples);
std::size_t DefaultTokenBudget(Family family, std::size_t samples);

}  // namespace gufo::models::dots
