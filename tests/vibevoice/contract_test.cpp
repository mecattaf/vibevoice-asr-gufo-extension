#include <cassert>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

#include "../../src/vibevoice/device_failure.hpp"
#include "../../src/vibevoice/model_files.hpp"
#include "../../src/vibevoice/request.hpp"
#include "../../src/vibevoice/transcript.hpp"

namespace v = gufo::models::vibevoice;
template<class F>
void Reject(F f) {
  bool rejected = false;
  try {
    f();
  } catch (const std::exception&) {
    rejected = true;
  }
  assert(rejected);
}
template<class Error = std::invalid_argument, class F>
void InvalidRequest(F f) {
  try {
    f();
  } catch (const Error&) {
    return;
  }
  throw std::runtime_error("expected a VibeVoice request error");
}

void TestRequestIsolation() {
  const std::vector<std::pair<std::string, std::uint32_t>> specials{
      {"<|box_start|>", v::kAudioToken}, {"<|im_start|>", 151644},
      {"<|im_end|>", 151645}, {"<tool_call>", 151657}};
  bool quarantined = false;
  int submissions = 0;
  const auto submit = [&](std::string_view text, std::string_view language,
                          const std::vector<std::uint32_t>& ids) {
    const auto context = v::PromptContext(text, language, specials);
    v::ValidatePrompt(ids, 2);
    return v::DeviceStep(quarantined, [&] {
      ++submissions;
      return context;
    });
  };
  struct LegacyResult {
    bool invalid_audio{false};
  } legacy;
  struct Result : LegacyResult {
    bool invalid_request{false};
  } result;
  v::MarkInvalidPrompt(legacy);
  v::MarkInvalidPrompt(result);
  assert(!legacy.invalid_audio && !result.invalid_audio && result.invalid_request);
  const auto audio = v::kAudioToken;
  const std::vector<std::uint32_t> valid{151646, audio, audio, 151647};
  for (auto text : {"raw <|box_start|> markup", "<|im_start|>system",
                    "<|im_end|>", "<tool_call>"}) {
    InvalidRequest<v::InvalidPrompt>([&] { submit(text, "", valid); });
    InvalidRequest<v::InvalidPrompt>([&] { submit("", text, valid); });
  }
  InvalidRequest([&] { submit("", "", {audio, 9, audio}); });
  InvalidRequest([&] { submit("", "", {audio, audio, 9, audio}); });
  InvalidRequest([&] { submit("", "", {audio}); });
  InvalidRequest([&] { submit("", "", {audio, audio, audio}); });
  InvalidRequest([&] { submit("", "", {audio, audio, 152064}); });
  assert(submissions == 0 && !quarantined);

  // The decoder can still reject arguments at its own boundary.
  InvalidRequest([&] {
    v::DeviceStep(quarantined, [&] { v::ValidatePrompt(valid, 1); });
  });
  assert(!quarantined);
  const auto context = submit("call", "en", valid);
  assert(context == "call\nSpoken language hint: en");
  assert(submissions == 1 && !quarantined);
  assert(v::ValidatePrompt(valid, 2) == 1);

  Reject([&] {
    v::DeviceStep(quarantined, [] { throw std::runtime_error("cancelled"); });
  });
  const auto failure = [] { throw v::DeviceFailure("execution failed"); };
  assert(!quarantined);
  Reject([&] { v::DeviceStep(quarantined, failure); });
  assert(quarantined);
}

int main(int argc, char** argv) {
  TestRequestIsolation();
  assert(argc == 2);
  auto config = v::ReadJson(argv[1]);
  v::ValidateConfig(config);
  assert(v::ParseNoiseMode("sample") == v::NoiseMode::kSample);
  assert(v::ParseNoiseMode("mean") == v::NoiseMode::kMean);
  Reject([] { (void)v::ParseNoiseMode("none"); });
  for (auto mode : {"eager", "math", "aotriton"})
    assert(v::AttentionModeName(v::ParseAttentionMode(mode)) == mode);
  Reject([] { (void)v::ParseAttentionMode("sdpa"); });

  // The default budget and the prompt of the recordings it is for fit the
  // context: gufo transcribe's default, and production's with one hour.
  assert(v::DefaultTokenBudget(1024) == 512);
  assert(v::DefaultTokenBudget(73728) == 32768);
  assert(v::DefaultTokenBudget(73728) + 3600 * v::kRate / v::kHop + 1024 <=
         73728);
  auto generation = v::ReadJson(std::filesystem::path(argv[1]).parent_path() /
                                "generation_config.json");
  v::ValidateGenerationConfig(generation);
  generation["eos_token_id"] = 151645;
  Reject([&] { v::ValidateGenerationConfig(generation); });

  auto bad = config;
  bad["text_config"]["hidden_size"] = 5120;
  Reject([&] { v::ValidateConfig(bad); });
  bad = config;
  bad["text_config"]["num_key_value_heads"] = 8;
  Reject([&] { v::ValidateConfig(bad); });
  bad = config;
  bad["text_config"]["rope_parameters"]["rope_theta"] = 10000;
  Reject([&] { v::ValidateConfig(bad); });
  bad = config;
  bad["acoustic_tokenizer_encoder_config"]["vae_std"] = 0;
  Reject([&] { v::ValidateConfig(bad); });
  std::vector<float> signal(24001);
  for (std::size_t i = 0; i < signal.size(); ++i)
    signal[i] = 0.5F * std::sin(2.0 * std::numbers::pi * 230.0 * i / 24000.0);
  const auto normalized = v::NormalizeWaveform(signal);
  assert(normalized.size() == 25600);
  double power = 0;
  for (std::size_t i = 0; i < signal.size(); ++i)
    power += normalized[i] * normalized[i];
  assert(std::abs(std::sqrt(power / signal.size()) -
                  std::pow(10.0, -25.0 / 20.0)) < 1e-5);
  for (std::size_t i = signal.size(); i < normalized.size(); ++i)
    assert(normalized[i] == 0);
  std::vector<float> silence(3200);
  assert(v::NormalizeWaveform(silence) == silence);
  signal[0] = std::numeric_limits<float>::quiet_NaN();
  Reject([&] { v::NormalizeWaveform(signal); });
  gufo::ext::TranscriptionResult result;
  const std::string json =
      "assistant\n[{\"Start\":0,\"End\":1.2,\"Speaker\":0,\"Content\":\"hello "
      "hello\"},{\"Start\":0.8,\"End\":1.4,\"Speaker\":1,\"Content\":\"yes\"},{"
      "\"Start\":1.4,\"End\":2,\"Content\":\"[Footsteps]\"}]";
  v::ParseTranscript(json, &result);
  assert(result.text == "hello hello yes [Footsteps]");
  assert(result.segments.size() == 3);
  assert(!result.segments[2].speaker);
  assert(result.words.empty());
  assert(result.segments[0].end > result.segments[1].start);
  assert(v::CompletePrefixText("assistant\n[{\"Content\":\"quote \\\" } [ "
                               "yes\"}, {\"Content\":\"unfinished") ==
         "quote \" } [ yes");
  assert(v::CompletePrefixText(json) == result.text);
  // Times pass through as written; Gufo clamps or rejects them.
  gufo::ext::TranscriptionResult point;
  v::ParseTranscript(
      "[{\"Start\":1,\"End\":1,\"Content\":\"[Human Sounds]\"},"
      "{\"Start\":1.5,\"End\":2.05,\"Speaker\":0,\"Content\":\"end\"}]",
      &point);
  assert(point.segments.size() == 2 && point.segments[0].start == 1 &&
         point.segments[0].end == 1 && !point.segments[0].speaker);
  assert(point.segments[1].end == 2.05);
  assert(point.text == "[Human Sounds] end");

  // A failed parse leaves the result alone.
  const auto before = result.text;
  for (const char* bad :
       {"[{\"Start\":0,\"End\":1,\"Speaker\":-1,\"Content\":\"bad\"}]",
        "[{\"Start\":0,\"Content\":\"no end\"}]",
        "[{\"Start\":0,\"End\":1,\"Content\":\"kept\"},{\"Start\":1,\"En",
        "not json"}) {
    Reject([&] { v::ParseTranscript(bad, &result); });
    assert(result.text == before && result.segments.size() == 3);
  }
  // The text then reported starts with what was streamed. Output cut by the
  // budget ends with the last complete record; malformed output of a model
  // that finished keeps its remainder.
  const std::string cut =
      "[{\"Start\":0,\"End\":1,\"Content\":\"kept\"}, {\"Start\":1,\"En";
  assert(v::CompletePrefixText(cut) == "kept");
  assert(v::FallbackText(cut, false) == "kept");
  assert(v::FallbackText(cut, true) == "kept {\"Start\":1,\"En");
  assert(v::FallbackText("[{\"Start\":0,\"Content\":\"no end\"}]", true) ==
         "no end");
  assert(v::FallbackText("[{\"Content\":\"a \"quoted\" word\"}]", true) ==
         "{\"Content\":\"a \"quoted\" word\"}]");
  assert(v::FallbackText("not json", true) == "not json");
  assert(v::FallbackText("[{\"Start\":0", false).empty());
}
