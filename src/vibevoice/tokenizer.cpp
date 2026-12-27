#include "tokenizer.hpp"

#include <array>
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
#include <stdexcept>

#include "request.hpp"
namespace gufo::models::vibevoice {
Tokenizer::Tokenizer(const std::filesystem::path& directory)
    : impl_(std::make_unique<common::QwenTokenizer>(directory /
                                                    "tokenizer.json")) {
  // The exact checkpoint assigns these three spellings to the injection slots.
  for (const auto& [spelling, id] :
       std::array<std::pair<std::string_view, std::uint32_t>, 3>{
           {{"<|object_ref_start|>", 151646},
            {"<|object_ref_end|>", 151647},
            {"<|box_start|>", 151648}}}) {
    const auto encoded = impl_->Encode(spelling, true);
    if (encoded != std::vector<std::uint32_t>{id})
      throw std::invalid_argument("unexpected VibeVoice audio special token");
  }
}
std::vector<std::uint32_t> Tokenizer::Encode(std::string_view text) const {
  return impl_->Encode(text, true);
}
std::vector<std::uint32_t> Tokenizer::Prompt(std::size_t count, double seconds,
                                             std::string_view input,
                                             std::string_view language) const {
  if (!count || !std::isfinite(seconds) || seconds <= 0)
    throw std::invalid_argument("invalid VibeVoice prompt metadata");
  const auto context = PromptContext(input, language, impl_->AddedTokens());
  const std::string prefix =
      "<|im_start|>system\nYou are a helpful assistant that transcribes audio "
      "input into text output in JSON "
      "format.<|im_end|>\n<|im_start|>user\n<|object_ref_start|>";
  auto ids = impl_->Encode(prefix, true);
  ids.insert(ids.end(), count, kAudioToken);
  std::ostringstream suffix;
  suffix.imbue(std::locale::classic());
  suffix << "<|object_ref_end|>\nThis is a " << std::fixed
         << std::setprecision(2) << seconds << " seconds audio";
  if (!context.empty())
    suffix << ", with extra info: " << context
           << "\n\nPlease transcribe it with these keys: Start time, End time, "
              "Speaker ID, Content";
  else
    suffix << ", please transcribe it with these keys: Start time, End time, "
              "Speaker ID, Content";
  suffix << "<|im_end|>\n";
  const auto tail = impl_->Encode(suffix.str(), true);
  ids.insert(ids.end(), tail.begin(), tail.end());
  ValidatePrompt(ids, count);
  return ids;
}
std::string Tokenizer::Decode(std::span<const std::uint32_t> ids,
                              bool skip) const {
  return impl_->Decode(ids, skip);
}
}  // namespace gufo::models::vibevoice
