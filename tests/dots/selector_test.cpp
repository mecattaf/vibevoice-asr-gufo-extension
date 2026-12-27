// Needs GUFO_DOTS_MINI_MODEL (tokenizer.json) and the fixtures' mini config;
// skipped (77) otherwise. `selector_test <fixtures> diff` reads
// "<seed> <steps> <guard 0|1> <grammar 0|1> <id,id,...>" lines from stdin and
// prints the chosen IDs, for tests/dots/diff_tm2s.py to compare with
// dots.scribe's TextGuard and XGrammar. The logits are a hash of (seed, step,
// token) plus a bonus on the scripted token of each step.
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <sstream>
#include <string>

#include "../../src/dots/selector.hpp"

using namespace gufo::models::dots;
namespace {
int failures = 0;
void Check(bool ok, const char* what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << "\n";
    ++failures;
  }
}
std::uint64_t Mix(std::uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}
void Fill(std::vector<float>& logits, std::uint64_t seed, std::uint64_t step,
          long script) {
  const std::uint64_t base = Mix(seed) + step * 0xD1B54A32D192ED03ULL;
  for (std::size_t i = 0; i < logits.size(); ++i)
    logits[i] = static_cast<float>(Mix(base + i) >> 40) / 16777216.0F * 4.0F - 2.0F;
  if (script >= 0)
    logits[script] += 10.0F;
}
ModelConfig Config(const std::string& fixtures) {
  std::ifstream in(fixtures + "/mini/config.json");
  std::stringstream text;
  text << in.rdbuf();
  return ParseConfig(gufo::json::parse(text.str()));
}
void Diff(const ModelConfig& config, std::shared_ptr<const Tokenizer> tokenizer) {
  std::string line;
  std::vector<float> logits(config.text.vocabulary);
  while (std::getline(std::cin, line)) {
    std::istringstream in(line);
    std::uint64_t seed, steps;
    int guard, grammar;
    std::string script;
    in >> seed >> steps >> guard >> grammar >> script;
    std::vector<long> ids;
    std::istringstream list(script);
    for (std::string t; std::getline(list, t, ',');)
      ids.push_back(std::stol(t));
    TokenSelector selector(tokenizer, config, {guard != 0, grammar != 0});
    std::string out;
    try {
      for (std::uint64_t s = 0; s < steps && !selector.Finished(); ++s) {
        Fill(logits, seed, s, s < ids.size() ? ids[s] : -1);
        out += std::to_string(selector.Next(logits)) + ' ';
      }
    } catch (const std::exception& e) {
      out += "ERR";
    }
    std::cout << out << '\n';
  }
}
using Ids = std::vector<std::uint32_t>;
void Run(const ModelConfig& config, const std::shared_ptr<const Tokenizer>& tokenizer) {
  Check(UpstreamPolicy(Family::kMini).guard && UpstreamPolicy(Family::kMini).grammar &&
            !UpstreamPolicy(Family::kOmni).guard && !UpstreamPolicy(Family::kOmni).grammar,
        "upstream policy");
  const std::string doc =
      R"({"speaker_count":1,"segments":[{"speaker":"speaker_0","start_s":0.42,"end_s":2.18,"text":"hello \"you\" é é"}]})";
  auto ids = tokenizer->Encode(doc);
  ids.push_back(config.stops[1]);
  // Even with all the mass elsewhere, the grammar forces the document.
  TokenSelector selector(tokenizer, config, UpstreamPolicy(Family::kMini));
  std::vector<float> logits(config.text.vocabulary);
  std::size_t forced = 0;
  for (std::size_t step = 0; step < ids.size() && !selector.Finished(); ++step) {
    Fill(logits, 1, step, ids[step]);
    const auto got = selector.Next(logits);
    forced += got == ids[step];
  }
  Check(selector.Finished() && forced == ids.size(), "scripted document accepted");
  // The stop token is refused until the object is complete.
  TokenSelector early(tokenizer, config, UpstreamPolicy(Family::kMini));
  std::fill(logits.begin(), logits.end(), 0.0F);
  logits[config.stops[1]] = 100.0F;
  Check(early.Next(logits) != config.stops[1], "no stop before the end");
  // Speed per step, selector only: the scripted document (argmax allowed)
  // against noise (argmax mostly refused, so the vocabulary is scanned).
  const auto time = [&](const char* what, bool scripted) {
    std::vector<std::vector<float>> steps(ids.size(), std::vector<float>(config.text.vocabulary));
    for (std::size_t i = 0; i < steps.size(); ++i)
      Fill(steps[i], 3, i, scripted ? static_cast<long>(ids[i]) : -1);
    double micros = 0;
    std::size_t count = 0;
    for (int rep = 0; rep < 20; ++rep) {
      TokenSelector s(tokenizer, config, UpstreamPolicy(Family::kMini));
      const auto begin = std::chrono::steady_clock::now();
      for (std::size_t i = 0; i < steps.size() && !s.Finished(); ++i, ++count)
        (void)s.Next(steps[i]);
      micros += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count();
    }
    std::cerr << what << ": " << micros / count << " us per step\n";
  };
  time("argmax allowed", true);
  time("argmax refused", false);
}
}  // namespace

int main(int argc, char** argv) {
  const char* directory = std::getenv("GUFO_DOTS_MINI_MODEL");
  if (!directory || !*directory)
    return 77;
  const std::string fixtures = argc > 1 ? argv[1] : ".";
  const auto config = Config(fixtures);
  const auto tokenizer = std::make_shared<const Tokenizer>(directory);
  if (argc > 2 && std::string(argv[2]) == "diff") {
    Diff(config, tokenizer);
    return 0;
  }
  Run(config, tokenizer);
  if (failures)
    return 1;
  std::cout << "dots selector ok\n";
  return 0;
}
