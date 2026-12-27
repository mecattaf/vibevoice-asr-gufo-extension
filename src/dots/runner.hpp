#pragma once
#include <gufo/ext/asr.hpp>
#include <memory>
#include <string>
#include <string_view>

#include "config.hpp"

namespace gufo::models::dots {
// One runner class serves both families; each provider fixes the family.
std::unique_ptr<ext::AsrRunner> CreateRunner(
    Family family, const ext::AsrRunnerOptions& options, std::string* error);
// Config, tokenizer file and weight files only; maps and uploads nothing.
bool Resolve(Family family, std::string_view directory, std::string* error);
}  // namespace gufo::models::dots
