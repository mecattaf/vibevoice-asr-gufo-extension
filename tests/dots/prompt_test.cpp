// Layout checks need no checkpoint. Prompt IDs need GUFO_DOTS_MINI_MODEL /
// GUFO_DOTS_OMNI_MODEL (tokenizer.json). `prompt_test <fixtures> diff` reads
// "mini|omni samples" lines from stdin and prints the layout and a hash of the
// prompt IDs for tests/dots/diff_tm2s.py to compare with dots.scribe.
#include <cstdlib>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

#include "../../src/dots/prompt.hpp"

using namespace gufo::models::dots;
namespace {
int failures = 0;
void Check(bool ok, const char* what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << "\n";
    ++failures;
  }
}
ModelConfig Config(const std::string& fixtures, const char* family) {
  std::ifstream in(fixtures + "/" + family + "/config.json");
  std::stringstream text;
  text << in.rdbuf();
  return ParseConfig(gufo::json::parse(text.str()));
}
const char* Env(const char* name) {
  const char* v = std::getenv(name);
  return v && *v ? v : nullptr;
}
std::uint64_t Hash(const std::vector<std::uint32_t>& ids) {
  std::uint64_t h = 1469598103934665603ULL;
  for (auto id : ids)
    h = (h ^ id) * 1099511628211ULL;
  return h;
}
void Layouts() {
  // Values from dots.scribe audio_span / time_marker_layout.
  Check(FrameCount(Family::kMini, 160000) == 1000, "frames");
  Check(AudioTokenCount(Family::kMini, 1000) == 130, "slots 10 s");
  Check(AudioTokenCount(Family::kOmni, 1) == 1 && AudioTokenCount(Family::kOmni, 8) == 1 &&
            AudioTokenCount(Family::kOmni, 9) == 2 && AudioTokenCount(Family::kOmni, 100) == 13,
        "slots small");
  const auto mini = TimeMarkers(Family::kMini, 160000);
  Check(mini.size() == 5 && mini[0] == TimeMarker{0, 0} && mini[1] == TimeMarker{26, 2} &&
            mini[4] == TimeMarker{104, 8},
        "mini 10 s markers");
  const auto omni = TimeMarkers(Family::kOmni, 160000);
  Check(omni.size() == 5 && omni[1] == TimeMarker{26, 2}, "omni 10 s markers");
  // Under 2 s: the single marker "0" at slot 0.
  Check(TimeMarkers(Family::kMini, 16000) == std::vector<TimeMarker>{{0, 0}}, "1 s");
  bool threw = false;
  try {
    (void)TimeMarkers(Family::kMini, 100);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Check(threw, "no frames");
  Check(DefaultTokenBudget(Family::kOmni, 16000) == 4096 &&
            DefaultTokenBudget(Family::kOmni, 16000 * 600) == 12848 &&
            DefaultTokenBudget(Family::kOmni, 16000 * 1200) == 22000 &&
            DefaultTokenBudget(Family::kMini, 16000 * 1200) == 22000 &&
            DefaultTokenBudget(Family::kMini, 16000 * 1201) == 44000,
        "budgets");
}
void Prompts(const std::string& fixtures, const char* family, const char* env) {
  const auto* directory = Env(env);
  if (!directory)
    return;
  const auto config = Config(fixtures, family);
  const Tokenizer tokenizer(directory);
  const auto p = BuildPrompt(config, tokenizer, 160000, "", "");
  std::size_t pads = 0, digits = 0;
  for (auto id : p.ids) {
    pads += id == config.audio_token;
    digits += id >= 15 && id <= 24;
  }
  Check(pads == 130 && p.audio_tokens == 130, "audio slots");
  Check(digits >= 5, "marker digits");
  bool threw = false;
  try {
    (void)BuildPrompt(config, tokenizer, 160000, "hotword", "");
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Check(threw, "context rejected");
  threw = false;
  try {
    (void)BuildPrompt(config, tokenizer, 160000, "", "en");
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Check(threw, "language rejected");
}
void Diff(const std::string& fixtures) {
  const ModelConfig configs[] = {Config(fixtures, "mini"), Config(fixtures, "omni")};
  std::unique_ptr<Tokenizer> tokenizers[2];
  if (const auto* d = Env("GUFO_DOTS_MINI_MODEL")) tokenizers[0] = std::make_unique<Tokenizer>(d);
  if (const auto* d = Env("GUFO_DOTS_OMNI_MODEL")) tokenizers[1] = std::make_unique<Tokenizer>(d);
  std::string family;
  std::size_t samples;
  while (std::cin >> family >> samples) {
    const int k = family == "mini" ? 0 : 1;
    const auto f = k ? Family::kOmni : Family::kMini;
    std::cout << AudioTokenCount(f, FrameCount(f, samples));
    for (const auto& m : TimeMarkers(f, samples))
      std::cout << ' ' << m.slot << ':' << m.second;
    if (tokenizers[k]) {
      const auto p = BuildPrompt(configs[k], *tokenizers[k], samples, "", "");
      std::cout << " | " << p.ids.size() << ' ' << Hash(p.ids);
    }
    std::cout << '\n';
  }
}
}  // namespace

int main(int argc, char** argv) {
  const std::string fixtures = argc > 1 ? argv[1] : ".";
  if (argc > 2 && std::string(argv[2]) == "diff") {
    Diff(fixtures);
    return 0;
  }
  Layouts();
  Prompts(fixtures, "mini", "GUFO_DOTS_MINI_MODEL");
  Prompts(fixtures, "omni", "GUFO_DOTS_OMNI_MODEL");
  if (failures)
    return 1;
  std::cout << "dots prompt ok\n";
  return 0;
}
