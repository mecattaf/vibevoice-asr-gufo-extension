#pragma once

#include <cstdint>
#include <memory>
#include <span>

#include "config.hpp"
#include "tokenizer.hpp"

namespace gufo::models::dots {

// Upstream's decoding contract over raw logits: the repetition guard, then
// the compact-JSON schema mask, then argmax (lowest ID wins ties). Either
// stage can be disabled where upstream's own runtime for that family has none.
struct SelectorPolicy {
  bool guard{true};
  bool grammar{true};
};
SelectorPolicy UpstreamPolicy(Family family);

class TokenSelector {
public:
  TokenSelector(std::shared_ptr<const Tokenizer> tokenizer,
                const ModelConfig& config, SelectorPolicy policy);
  ~TokenSelector();
  // Chooses, records and returns the next token. Never modifies `logits`.
  // Throws std::runtime_error on a non-finite winner or an empty mask.
  std::uint32_t Next(std::span<const float> logits);
  bool Finished() const;  // a stop token was accepted
  void Reset();

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::dots
