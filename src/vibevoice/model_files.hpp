#pragma once

#include <algorithm>
#include <filesystem>
#include <functional>
#include <gufo/ext/json.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/safetensors.hpp>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::vibevoice {

inline constexpr std::size_t kHidden = 3584;
inline constexpr std::size_t kHop = 3200;
inline constexpr std::uint32_t kRate = 24000;
inline constexpr std::uint32_t kAudioToken = 151648;
inline constexpr std::uint32_t kEosToken = 151643;

// The output budget of a request that names none, fitted to --context. The
// prompt holds 7.5 tokens per second of audio and the model writes 6.7 to 8.7,
// so half the context serves the longest recording that fits it. 32768 tokens
// are enough for the one-hour maximum.
constexpr std::size_t DefaultTokenBudget(std::size_t context) {
  return std::min<std::size_t>(context / 2, 32768);
}

struct TensorView {
  gufo::safetensors::Dtype dtype{};
  std::vector<std::uint64_t> shape;
  std::span<const std::byte> bytes;
};

gufo::json::Value ReadJson(const std::filesystem::path& path);
void ValidateConfig(const gufo::json::Value& config);
void ValidateGenerationConfig(const gufo::json::Value& config);
bool Probe(std::string_view directory);
enum class NoiseMode { kSample, kMean };
NoiseMode ParseNoiseMode(std::string_view value);
enum class AttentionMode { kEager, kMath, kAotriton };
AttentionMode ParseAttentionMode(std::string_view value);
std::string_view AttentionModeName(AttentionMode mode);

// Owns immutable mappings; discovery reads only bounded metadata, never HIP.
class ModelFiles {
public:
  using ConfigValidator = std::function<void(const gufo::json::Value&)>;
  // Validates the offline config and EOS contract, then maps every shard.
  explicit ModelFiles(std::filesystem::path directory);
  // A checkpoint directory of another kind (the DFlash2 draft) supplies its
  // own strict config validation.
  ModelFiles(std::filesystem::path directory, ConfigValidator validator);
  // Optional native components can be installed as one namespaced file. A
  // complete, component-specific tensor validator is mandatory; no config
  // from the target model's directory is interpreted as component metadata.
  static std::shared_ptr<ModelFiles> OpenSingleSafetensors(
      const std::filesystem::path& file,
      const std::function<void(const ModelFiles&)>& validator);

  ModelFiles(const ModelFiles&) = delete;
  ModelFiles& operator=(const ModelFiles&) = delete;
  TensorView Find(std::string_view name) const;
  bool Contains(std::string_view name) const;
  std::size_t TensorCount() const { return tensors_.size(); }
  const std::filesystem::path& directory() const { return directory_; }

private:
  struct SingleFileTag {};
  ModelFiles(const std::filesystem::path& file, SingleFileTag);
  void AddShard(const std::filesystem::path& file);
  struct Shard {
    gufo::platform::ReadOnlyMappedFile mapping;
    gufo::safetensors::Header header;
  };
  struct Location {
    std::size_t shard, tensor;
  };
  std::filesystem::path directory_;
  std::vector<Shard> shards_;
  std::map<std::string, Location, std::less<>> tensors_;
};

// Exact documented preprocessing: mono24k, -25dBFS RMS, peak protection,
// right padding to hop3200. The return preserves the original sample count.
std::vector<float> NormalizeWaveform(std::span<const float> audio);

}  // namespace gufo::models::vibevoice
