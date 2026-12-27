// argv[1]: tests/dots/fixtures (mini, omni and qwen3_asr config.json; the
// qwen3_asr one is dots.scribe-mini's with max_position_embeddings 65536, the
// value the ordinary Qwen3-ASR-1.7B config carries). VibeVoice's fixture is
// read from ../../vibevoice/fixtures.
#include <cstdlib>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <sstream>

#include "../../src/dots/config.hpp"

namespace fs = std::filesystem;
using namespace gufo::models::dots;
namespace json = gufo::json;

namespace {
int failures = 0;
void Check(bool ok, const char* what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << "\n";
    ++failures;
  }
}
std::string Read(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream out;
  out << in.rdbuf();
  return out.str();
}
bool Throws(const json::Value& value) {
  try {
    (void)ParseConfig(value);
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}
fs::path Scratch(const std::string& text) {
  static int n = 0;
  const auto dir = fs::temp_directory_path() /
                   ("dots-config-test-" + std::to_string(::getpid()) + "-" +
                    std::to_string(n++));
  fs::create_directories(dir);
  std::ofstream(dir / "config.json", std::ios::binary) << text;
  return dir;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2)
    return 2;
  const fs::path fixtures = argv[1];
  const auto mini = fixtures / "mini", omni = fixtures / "omni",
             qwen = fixtures / "qwen3_asr",
             vibe = fixtures / ".." / ".." / "vibevoice" / "fixtures";

  const auto m = ParseConfig(json::parse(Read(mini / "config.json")));
  Check(m.family == Family::kMini && m.text.layers == 28 &&
            m.text.experts == 0 && m.audio.layers == 24 &&
            m.text.maximum_positions == 81920 && m.audio_token == 151676U,
        "mini geometry");
  const auto o = ParseConfig(json::parse(Read(omni / "config.json")));
  Check(o.family == Family::kOmni && o.text.layers == 48 &&
            o.text.experts == 128 && o.text.experts_per_token == 8 &&
            o.audio.layers == 32 && o.audio.hidden == 1280 &&
            o.audio_token == 151675U,
        "omni geometry");
  Check(ModelName(Family::kMini) == "dots-scribe-mini" &&
            ModelName(Family::kOmni) == "dots-scribe",
        "model names");

  // Each probe accepts exactly its own checkpoint.
  Check(ProbeMini(mini.string()) && !ProbeOmni(mini.string()), "mini probe");
  Check(ProbeOmni(omni.string()) && !ProbeMini(omni.string()), "omni probe");
  Check(!ProbeMini(qwen.string()) && !ProbeOmni(qwen.string()),
        "ordinary Qwen3-ASR is not a dots checkpoint");
  Check(!ProbeMini(vibe.string()) && !ProbeOmni(vibe.string()),
        "VibeVoice is not a dots checkpoint");
  Check(!ProbeMini("/nonexistent/dots") && !ProbeOmni(""), "missing directory");

  // Unreadable, malformed and oversized metadata never throw and never match.
  Check(!ProbeMini(Scratch("{not json").string()), "malformed json");
  Check(!ProbeOmni(Scratch("[]").string()), "non-object json");
  Check(!ProbeMini(Scratch(std::string(2U << 20U, ' ') + Read(mini / "config.json"))
                       .string()),
        "oversized config");

  // Strict: one wrong value anywhere in the geometry rejects the config.
  auto root = json::parse(Read(mini / "config.json"));
  Check(!Throws(root), "unmodified mini parses");
  root["thinker_config"]["text_config"]["num_hidden_layers"] = 27;
  Check(Throws(root), "mini layer count");
  root = json::parse(Read(mini / "config.json"));
  root["thinker_config"]["audio_config"]["encoder_attention_heads"] = 8;
  Check(Throws(root), "mini audio heads");
  root = json::parse(Read(mini / "config.json"));
  root["dtype"] = "float16";
  Check(Throws(root), "dtype");
  root = json::parse(Read(mini / "config.json"));
  root["model_type"] = "qwen3_omni_moe";
  Check(Throws(root), "mini config under the omni model type");
  root = json::parse(Read(omni / "config.json"));
  root["thinker_config"]["text_config"]["num_experts"] = 64;
  Check(Throws(root), "omni expert count");
  root = json::parse(Read(omni / "config.json"));
  root["thinker_config"]["text_config"]["use_sliding_window"] = true;
  Check(Throws(root), "omni sliding window");
  // Ordinary Qwen3-Omni checkpoints share the thinker geometry; the keys of
  // their speech output keep them out of both probes.
  for (const char* key : {"talker_config", "code2wav_config", "tts_bos_token_id",
                          "tts_eos_token_id", "tts_pad_token_id"}) {
    root = json::parse(Read(omni / "config.json"));
    root[key] = 1;
    Check(Throws(root), key);
  }
  root = json::parse(Read(omni / "config.json"));
  root["enable_audio_output"] = true;
  Check(Throws(root), "omni audio output");
  Check(Throws(json::parse("{}")) && Throws(json::parse("[1]")), "empty config");
  Check(Throws(json::parse(Read(qwen / "config.json"))), "ordinary Qwen3-ASR");
  Check(Throws(json::parse(Read(vibe / "config.json"))), "VibeVoice config");

  if (failures)
    return 1;
  std::cout << "dots config ok\n";
}
