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
// `context` is the caller's optional hint text (hotwords), `language` an
// optional ISO code; both follow the upstream prompt wording or are rejected
// with std::invalid_argument if upstream has no place for them.
Prompt BuildPrompt(const ModelConfig& config, const Tokenizer& tokenizer,
                   std::size_t samples, std::string_view context,
                   std::string_view language);
std::size_t DefaultTokenBudget(Family family, std::size_t samples);

}  // namespace gufo::models::dots
