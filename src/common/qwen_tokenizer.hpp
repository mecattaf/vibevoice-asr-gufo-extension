#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gufo::common {

// Qwen3-family byte-level BPE read from a checkpoint's tokenizer.json (NFC,
// the Qwen3 split, plain byte level). Any other pipeline is rejected with
// std::invalid_argument so IDs never silently differ from the reference.
// Derived from Gufo's Qwen tokenizer (MIT); see qwen_tokenizer.cpp.
class QwenTokenizer {
public:
  explicit QwenTokenizer(const std::filesystem::path& tokenizer_json);

  // With `parse_special` an added token spelled in the text becomes its ID
  // (the earliest match, the longest at the same start); otherwise it is BPE.
  std::vector<std::uint32_t> Encode(std::string_view text,
                                    bool parse_special) const;
  // Bytes of the IDs in order. `skip_special` drops added tokens the file
  // flags special; unknown IDs decode to nothing.
  std::string Decode(std::span<const std::uint32_t> ids,
                     bool skip_special) const;
  // Raw bytes of one ordinary token; empty for added tokens and unknown IDs.
  std::string_view TokenBytes(std::uint32_t id) const;
  // Added token flagged special.
  bool IsSpecial(std::uint32_t id) const;
  std::optional<std::uint32_t> Find(std::string_view added_token) const;
  // Added tokens matched before BPE, in file order.
  const std::vector<std::pair<std::string, std::uint32_t>>& AddedTokens()
      const {
    return added_;
  }
  std::size_t size() const { return decoded_.size(); }

private:
  struct PairHash {
    std::size_t operator()(
        const std::pair<std::uint32_t, std::uint32_t>& p) const noexcept {
      return (static_cast<std::size_t>(p.first) << 32) ^ p.second;
    }
  };
  struct Merge {
    std::uint32_t rank, token;
  };
  std::vector<std::uint32_t> BpeMergeChunk(std::string_view chunk) const;
  std::vector<std::uint32_t> BpeEncodeText(std::string_view text) const;

  std::vector<std::string> decoded_;  // by ID; added tokens keep their text
  std::vector<std::uint8_t> kind_;    // 0 unknown, 1 ordinary, 2 added, 3 special
  std::unordered_map<std::string, std::uint32_t> token_to_id_;
  std::unordered_map<std::pair<std::uint32_t, std::uint32_t>, Merge, PairHash>
      merges_;
  std::vector<std::pair<std::string, std::uint32_t>> added_;
  std::array<std::uint32_t, 256> byte_tokens_{};
};

}  // namespace gufo::common
