#pragma once

#include <gufo/ext/asr.hpp>
#include <string>
#include <string_view>

namespace gufo::models::dots {

// Parses the complete model JSON into result->segments/text with upstream's
// checked_result rules. Throws std::invalid_argument; never repairs output.
void ParseTranscript(std::string_view json, double duration_seconds,
                     ext::TranscriptionResult* result);
// Text of the segments completed so far in a JSON prefix (streaming).
// Monotonic: a longer prefix never revises what a shorter one returned.
std::string CompletePrefixText(std::string_view json);

}  // namespace gufo::models::dots
