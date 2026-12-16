#include <cassert>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

#include "../../src/vibevoice/model_files.hpp"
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
int main(int argc, char** argv) {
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
