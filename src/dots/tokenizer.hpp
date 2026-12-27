#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::dots {

// Qwen byte-level BPE over the checkpoint's own files. Encode never turns
// text into special tokens: callers insert special IDs themselves.
class Tokenizer {
public:
  explicit Tokenizer(const std::filesystem::path& directory);
  ~Tokenizer();
  std::vector<std::uint32_t> Encode(std::string_view text) const;
  std::string Decode(std::span<const std::uint32_t> ids,
                     bool skip_special) const;
  // Raw bytes of one ordinary token; empty for special and unused IDs.
  std::string_view TokenBytes(std::uint32_t id) const;
  bool IsSpecial(std::uint32_t id) const;
  std::uint32_t SpecialId(std::string_view token) const;  // throws if absent
  std::size_t size() const;  // one past the largest known ID

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::dots
