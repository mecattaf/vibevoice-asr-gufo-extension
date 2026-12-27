#include "tokenizer.hpp"

#include <stdexcept>
#include <string>

#include "../common/qwen_tokenizer.hpp"

namespace gufo::models::dots {
struct Tokenizer::Impl {
  explicit Impl(const std::filesystem::path& directory)
      : bpe(directory / "tokenizer.json") {}
  common::QwenTokenizer bpe;
};

Tokenizer::Tokenizer(const std::filesystem::path& directory)
    : impl_(std::make_unique<Impl>(directory)) {}
Tokenizer::~Tokenizer() = default;

std::vector<std::uint32_t> Tokenizer::Encode(std::string_view text) const {
  return impl_->bpe.Encode(text, false);
}
std::string Tokenizer::Decode(std::span<const std::uint32_t> ids,
                              bool skip_special) const {
  return impl_->bpe.Decode(ids, skip_special);
}
std::string_view Tokenizer::TokenBytes(std::uint32_t id) const {
  return impl_->bpe.TokenBytes(id);
}
bool Tokenizer::IsSpecial(std::uint32_t id) const {
  return impl_->bpe.IsSpecial(id);
}
std::uint32_t Tokenizer::SpecialId(std::string_view token) const {
  if (const auto id = impl_->bpe.Find(token))
    return *id;
  throw std::invalid_argument("tokenizer has no token " + std::string(token));
}
std::size_t Tokenizer::size() const { return impl_->bpe.size(); }
}  // namespace gufo::models::dots
