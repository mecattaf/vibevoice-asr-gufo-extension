#pragma once

#include <stdexcept>
#include <utility>

#include "model_files.hpp"

namespace gufo::models::vibevoice {
inline constexpr std::size_t kVocabularySize = 152064;

// Only errors attributable to the supplied fields or token budget are
// request errors. Internal tokenizer and decoder invariants stay separate.
struct InvalidPrompt : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};

// Older SDKs only expose invalid_audio, which does not apply here.
template<class Result>
void MarkInvalidPrompt(Result& result) {
  if constexpr (requires { result.invalid_request = true; })
    result.invalid_request = true;
}

// Match exactly the spellings that the loaded Qwen tokenizer recognizes
// before BPE, including control tokens absent from HF's special-token list.
inline std::string PromptContext(
    std::string_view context, std::string_view language,
    std::span<const std::pair<std::string, std::uint32_t>> special_tokens) {
  constexpr std::size_t limit = 16384;
  if (context.size() > limit)
    throw InvalidPrompt("invalid VibeVoice prompt metadata");
  if (language.size() > 64 ||
      language.find_first_of("\r\n\0", 0, 3) != std::string_view::npos)
    throw InvalidPrompt("invalid VibeVoice language hint");
  for (const auto& token : special_tokens) {
    if (context.find(token.first) != std::string_view::npos ||
        language.find(token.first) != std::string_view::npos)
      throw InvalidPrompt(
          "VibeVoice context and language cannot contain special tokens");
  }
  std::string text(context);
  if (!language.empty()) {
    if (!text.empty())
      text += '\n';
    text += "Spoken language hint: ";
    text += language;
  }
  if (text.size() > limit)
    throw InvalidPrompt("invalid VibeVoice prompt metadata");
  return text;
}

// Validate before audio encoding and at the decoder boundary, where
// diagnostic callers can supply token IDs directly.
inline std::size_t ValidatePrompt(std::span<const std::uint32_t> prompt,
                                  std::size_t audio_tokens) {
  std::size_t start = prompt.size(), count = 0;
  for (std::size_t i = 0; i < prompt.size(); ++i) {
    if (prompt[i] >= kVocabularySize)
      throw std::invalid_argument("prompt ID out of vocabulary");
    if (prompt[i] == kAudioToken) {
      if (!count)
        start = i;
      else if (i != start + count)
        throw std::invalid_argument("non-contiguous audio placeholders");
      ++count;
    }
  }
  if (!count || count != audio_tokens)
    throw std::invalid_argument("audio placeholder count mismatch");
  return start;
}
}  // namespace gufo::models::vibevoice
