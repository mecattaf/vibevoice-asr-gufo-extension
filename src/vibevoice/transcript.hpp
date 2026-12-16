#pragma once
#include <gufo/ext/asr.hpp>
#include <string_view>
namespace gufo::models::vibevoice {
// Strict native JSON preservation: no repair, word alignment or speaker
// filling. Times are passed on as the model wrote them. Gufo validates them
// against the audio: it clamps a bound at most one second outside, and for a
// worse one drops the times but keeps the text.
void ParseTranscript(std::string_view plain_decoded,
                     ext::TranscriptionResult* result);
// Only complete JSON object prefixes are exposed while generation continues.
// A malformed/incomplete suffix is left pending, never repaired into evidence.
std::string CompletePrefixText(std::string_view plain_decoded);
// The text to report when ParseTranscript fails: the complete records', as
// already streamed. If the model finished, what follows them is added as it
// wrote it, so that malformed JSON loses no speech.
std::string FallbackText(std::string_view plain_decoded, bool finished);
}  // namespace gufo::models::vibevoice
