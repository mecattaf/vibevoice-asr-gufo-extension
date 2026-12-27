#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/json.hpp>
#include <string_view>

namespace gufo::models::dots {

// kMini: dots.scribe-mini, qwen3_asr (dense Qwen3 decoder).
// kOmni: dots.scribe, qwen3_omni_moe thinker (Qwen3 MoE decoder).
enum class Family { kMini, kOmni };

struct AudioConfig {
  std::size_t layers{}, hidden{}, heads{}, intermediate{};
  std::size_t mel_bins{}, conv_hidden{}, output{};
  std::size_t window{}, window_inference{};
};

struct TextConfig {
  std::size_t layers{}, hidden{}, intermediate{};
  std::size_t query_heads{}, key_heads{}, head_dim{}, vocabulary{};
  std::size_t maximum_positions{};
  // Zero experts means every layer has the dense feed-forward block.
  std::size_t experts{}, experts_per_token{}, expert_intermediate{};
  float rope_theta{}, epsilon{};
};

struct ModelConfig {
  Family family{};
  AudioConfig audio;
  TextConfig text;
  std::uint32_t audio_token{}, audio_start{}, audio_end{};
  std::array<std::uint32_t, 2> stops{151643U, 151645U};
};

inline constexpr std::uint32_t kSampleRate = 16000;
inline constexpr std::size_t kHopLength = 160;

// Strict: throws std::invalid_argument on any geometry this code was not
// written for. Reads config.json only.
ModelConfig ParseConfig(const gufo::json::Value& config);
std::string_view ModelName(Family family);  // dots-scribe-mini | dots-scribe
bool ProbeMini(std::string_view directory);
bool ProbeOmni(std::string_view directory);

}  // namespace gufo::models::dots
