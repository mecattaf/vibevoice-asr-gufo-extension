// Qwen byte-level BPE for tokenizer.json checkpoints.
//
// Derived from Gufo's src/families/qwen/text/tokenizer.cpp (MIT, Copyright
// (c) 2026 gufo contributors; see LICENSE.gufo), trimmed to the NFC + Qwen3
// split + byte-level BPE pipeline that the VibeVoice-ASR and dots.scribe
// checkpoints ship. The split, merge order and special-token scan are
// unchanged so the IDs are identical.
#include "qwen_tokenizer.hpp"

#include <unicode/bytestream.h>
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>

#include <algorithm>
#include <array>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_map>

namespace gufo::common {
namespace {
using TokenId = std::uint32_t;
constexpr TokenId kInvalid = 0xFFFFFFFFU;

std::string ByteToGpt2Utf8(std::uint8_t b) {
  static const auto b2u_map = []() {
    std::array<std::string, 256> table;
    for (int i = '!'; i <= '~'; ++i) {
      table[i] = std::string(1, static_cast<char>(i));
    }
    for (int i = 161; i <= 172; ++i) {
      char buf[3] = {static_cast<char>(0xC0 | (i >> 6)),
                     static_cast<char>(0x80 | (i & 0x3F)), 0};
      table[i] = buf;
    }
    for (int i = 174; i <= 255; ++i) {
      char buf[3] = {static_cast<char>(0xC0 | (i >> 6)),
                     static_cast<char>(0x80 | (i & 0x3F)), 0};
      table[i] = buf;
    }
    int n = 0;
    for (int i = 0; i < 256; ++i) {
      if ((i < '!' || i > '~') && (i < 161 || i > 172) &&
          (i < 174 || i > 255)) {
        const int cp = 256 + n;
        char buf[3] = {static_cast<char>(0xC0 | (cp >> 6)),
                       static_cast<char>(0x80 | (cp & 0x3F)), 0};
        table[i] = buf;
        ++n;
      }
    }
    return table;
  }();
  return b2u_map[b];
}

std::string UnescapeGpt2Bytes(std::string_view text) {
  static const auto u2b_map = []() {
    std::unordered_map<char32_t, std::uint8_t> m;
    for (int b = '!'; b <= '~'; ++b) {
      m[static_cast<char32_t>(b)] = static_cast<std::uint8_t>(b);
    }
    for (int b = 161; b <= 172; ++b) {
      m[static_cast<char32_t>(b)] = static_cast<std::uint8_t>(b);
    }
    for (int b = 174; b <= 255; ++b) {
      m[static_cast<char32_t>(b)] = static_cast<std::uint8_t>(b);
    }
    int n = 0;
    for (int b = 0; b < 256; ++b) {
      if ((b < '!' || b > '~') && (b < 161 || b > 172) &&
          (b < 174 || b > 255)) {
        m[static_cast<char32_t>(256 + n)] = static_cast<std::uint8_t>(b);
        ++n;
      }
    }
    return m;
  }();

  std::string result;
  result.reserve(text.size());

  std::size_t i = 0;
  while (i < text.size()) {
    const auto b0 = static_cast<unsigned char>(text[i]);
    char32_t cp = b0;
    std::size_t len = 1;

    if ((b0 & 0xE0) == 0xC0 && i + 1 < text.size()) {
      cp =
          ((b0 & 0x1F) << 6) | (static_cast<unsigned char>(text[i + 1]) & 0x3F);
      len = 2;
    } else if ((b0 & 0xF0) == 0xE0 && i + 2 < text.size()) {
      cp = ((b0 & 0x0F) << 12) |
           ((static_cast<unsigned char>(text[i + 1]) & 0x3F) << 6) |
           (static_cast<unsigned char>(text[i + 2]) & 0x3F);
      len = 3;
    } else if ((b0 & 0xF8) == 0xF0 && i + 3 < text.size()) {
      cp = ((b0 & 0x07) << 18) |
           ((static_cast<unsigned char>(text[i + 1]) & 0x3F) << 12) |
           ((static_cast<unsigned char>(text[i + 2]) & 0x3F) << 6) |
           (static_cast<unsigned char>(text[i + 3]) & 0x3F);
      len = 4;
    }

    auto it = u2b_map.find(cp);
    if (it != u2b_map.end()) {
      result.push_back(static_cast<char>(it->second));
    } else {
      result.append(text.substr(i, len));
    }
    i += len;
  }

  return result;
}

struct Utf8CodePoint {
  UChar32 value{0};
  std::size_t length{1};
};

Utf8CodePoint DecodeUtf8(std::string_view text, std::size_t offset) noexcept {
  const auto first = static_cast<std::uint8_t>(text[offset]);
  if (first < 0x80U) {
    return {.value = first, .length = 1};
  }

  std::size_t length = 0;
  UChar32 value = 0;
  if ((first & 0xE0U) == 0xC0U) {
    length = 2;
    value = static_cast<UChar32>(first & 0x1FU);
  } else if ((first & 0xF0U) == 0xE0U) {
    length = 3;
    value = static_cast<UChar32>(first & 0x0FU);
  } else if ((first & 0xF8U) == 0xF0U) {
    length = 4;
    value = static_cast<UChar32>(first & 0x07U);
  } else {
    return {.value = first, .length = 1};
  }
  if (offset + length > text.size()) {
    return {.value = first, .length = 1};
  }
  for (std::size_t index = 1; index < length; ++index) {
    const auto byte = static_cast<std::uint8_t>(text[offset + index]);
    if ((byte & 0xC0U) != 0x80U) {
      return {.value = first, .length = 1};
    }
    value = static_cast<UChar32>((value << 6U) | (byte & 0x3FU));
  }
  return {.value = value, .length = length};
}

bool IsUnicodeLetter(UChar32 value) noexcept {
  return (U_GET_GC_MASK(value) & U_GC_L_MASK) != 0;
}

bool IsUnicodeNumber(UChar32 value) noexcept {
  const auto category = static_cast<UCharCategory>(u_charType(value));
  return category == U_DECIMAL_DIGIT_NUMBER || category == U_LETTER_NUMBER ||
         category == U_OTHER_NUMBER;
}

bool IsUnicodeWhitespace(UChar32 value) noexcept {
  return u_isUWhiteSpace(value) != 0;
}

bool IsNewline(UChar32 value) noexcept {
  return value == '\r' || value == '\n';
}

std::size_t Qwen3ContractionEnd(std::string_view text,
                                 std::size_t offset) noexcept {
  if (text[offset] != '\'') {
    return offset;
  }
  constexpr std::array<std::string_view, 7> kSuffixes = {
      "s", "t", "re", "ve", "m", "ll", "d",
  };
  for (const std::string_view suffix : kSuffixes) {
    std::size_t end = offset + 1;
    bool matches = true;
    for (const char letter : suffix) {
      if (end == text.size()) {
        matches = false;
        break;
      }
      const auto next = DecodeUtf8(text, end);
      if (u_foldCase(next.value, U_FOLD_CASE_DEFAULT) != letter) {
        matches = false;
        break;
      }
      end += next.length;
    }
    if (matches) {
      return end;
    }
  }
  return offset;
}

// The Qwen3 tokenizer.json split (words are letters only), after NFC.
std::size_t Qwen3PieceEnd(std::string_view text, std::size_t offset) {
  const auto word = [](UChar32 value) noexcept {
    return IsUnicodeLetter(value);
  };
  if (const std::size_t contraction = Qwen3ContractionEnd(text, offset);
      contraction != offset) {
    return contraction;
  }

  const Utf8CodePoint first = DecodeUtf8(text, offset);
  if (word(first.value)) {
    std::size_t end = offset + first.length;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (!word(next.value)) {
        break;
      }
      end += next.length;
    }
    return end;
  }

  if (!IsNewline(first.value) && !IsUnicodeLetter(first.value) &&
      !IsUnicodeNumber(first.value) && offset + first.length < text.size()) {
    const Utf8CodePoint next = DecodeUtf8(text, offset + first.length);
    if (word(next.value)) {
      std::size_t end = offset + first.length + next.length;
      while (end < text.size()) {
        const Utf8CodePoint letter = DecodeUtf8(text, end);
        if (!word(letter.value)) {
          break;
        }
        end += letter.length;
      }
      return end;
    }
  }

  if (IsUnicodeNumber(first.value)) {
    return offset + first.length;
  }

  std::size_t punctuation_start = offset;
  if (first.value == ' ' && offset + first.length < text.size()) {
    const Utf8CodePoint next = DecodeUtf8(text, offset + first.length);
    if (!IsUnicodeWhitespace(next.value) && !word(next.value) &&
        !IsUnicodeNumber(next.value)) {
      punctuation_start += first.length;
    }
  }
  const Utf8CodePoint punctuation = DecodeUtf8(text, punctuation_start);
  if (!IsUnicodeWhitespace(punctuation.value) && !word(punctuation.value) &&
      !IsUnicodeNumber(punctuation.value)) {
    std::size_t end = punctuation_start;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (IsUnicodeWhitespace(next.value) || word(next.value) ||
          IsUnicodeNumber(next.value)) {
        break;
      }
      end += next.length;
    }
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (!IsNewline(next.value)) {
        break;
      }
      end += next.length;
    }
    return end;
  }

  if (IsUnicodeWhitespace(first.value)) {
    std::size_t end = offset;
    std::size_t last_start = offset;
    std::size_t last_newline_end = offset;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (!IsUnicodeWhitespace(next.value)) {
        break;
      }
      last_start = end;
      end += next.length;
      if (IsNewline(next.value)) {
        last_newline_end = end;
      }
    }
    if (last_newline_end != offset) {
      return last_newline_end;
    }
    // \s+(?!\S) consumes all trailing whitespace, but backtracks one
    // codepoint before non-whitespace so the next piece can own its prefix.
    return end < text.size() && last_start > offset ? last_start : end;
  }

  return offset + first.length;
}

bool IsNullOr(const json::Value* value, auto&& accepted) {
  return value == nullptr || value->is_null() || accepted(*value);
}
bool IsFalse(const json::Value* value) {
  return IsNullOr(
      value, [](const json::Value& v) { return v.is_bool() && !v.as_bool(); });
}
bool HasType(const json::Value* value, std::string_view type) {
  return value && value->is_object() && value->member_str("type") == type;
}
bool IsEmptyString(const json::Value& v) {
  return v.is_string() && v.str().empty();
}

// The tokenizer.json split of Qwen3-Reranker, VibeVoice-ASR and dots.scribe.
constexpr std::string_view kQwen3SplitRegex =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

// Only the pipeline PieceEnd implements; any other would encode differently
// from the reference tokenizer.
void CheckPipeline(const json::Value& root, const json::Value& model) {
  const auto* normalizer = root.find("normalizer");
  const auto* pre = root.find("pre_tokenizer");
  const auto* stages = HasType(pre, "Sequence") ? pre->find("pretokenizers")
                                                : nullptr;
  if (!HasType(normalizer, "NFC") || normalizer->size() != 1)
    throw std::invalid_argument("tokenizer.json normalizer is not NFC");
  if (!stages || !stages->is_array() || stages->size() != 2)
    throw std::invalid_argument(
        "tokenizer.json pre-tokenizer is not the Qwen3 split and byte level");
  const auto& split = stages->items()[0];
  const auto* pattern = HasType(&split, "Split") ? split.find("pattern") : nullptr;
  const auto* regex = pattern ? pattern->find("Regex") : nullptr;
  if (!regex || !regex->is_string() || regex->str() != kQwen3SplitRegex ||
      split.member_str("behavior") != "Isolated" ||
      !IsFalse(split.find("invert")))
    throw std::invalid_argument("tokenizer.json split is not the Qwen3 pattern");
  const auto& byte_level = stages->items()[1];
  if (!HasType(&byte_level, "ByteLevel") ||
      !IsFalse(byte_level.find("add_prefix_space")) ||
      !IsFalse(byte_level.find("use_regex")))
    throw std::invalid_argument(
        "tokenizer.json pre-tokenizer does not end in plain byte level");
  const auto never = [](const json::Value&) { return false; };
  if (!IsNullOr(model.find("dropout"), never) ||
      !IsNullOr(model.find("unk_token"), never) ||
      !IsNullOr(model.find("continuing_subword_prefix"), IsEmptyString) ||
      !IsNullOr(model.find("end_of_word_suffix"), IsEmptyString) ||
      !IsFalse(model.find("byte_fallback")) ||
      !IsFalse(model.find("ignore_merges")))
    throw std::invalid_argument("tokenizer.json BPE options are not the defaults");
}

std::size_t IdOf(const json::Value& value) {
  constexpr auto kBad = std::numeric_limits<std::size_t>::max();
  const auto id = value.as_size(kBad);
  if (id >= (1U << 24U))
    throw std::invalid_argument("tokenizer.json token id out of range");
  return id;
}
}  // namespace

QwenTokenizer::QwenTokenizer(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot open " + path.string());
  std::string text;
  std::array<char, 1 << 16> block{};
  while (in.read(block.data(), block.size()) || in.gcount()) {
    text.append(block.data(), static_cast<std::size_t>(in.gcount()));
    if (text.size() > (64U << 20U))
      throw std::invalid_argument("oversized " + path.string());
  }
  const auto root = json::parse(text);
  const auto* model = root.find("model");
  if (!model || model->member_str("type") != "BPE")
    throw std::invalid_argument("tokenizer.json is not a BPE tokenizer");
  const auto* vocab = model->find("vocab");
  const auto* merges = model->find("merges");
  if (!vocab || !vocab->is_object() || !merges || !merges->is_array())
    throw std::invalid_argument("tokenizer.json misses its vocabulary or merges");
  CheckPipeline(root, *model);

  const auto place = [&](std::size_t id, const std::string& token,
                         std::uint8_t kind) {
    if (id >= decoded_.size()) {
      decoded_.resize(id + 1);
      kind_.resize(id + 1, 0);
    }
    if (kind_[id] && decoded_[id] != token)
      throw std::invalid_argument("tokenizer.json gives id " +
                                  std::to_string(id) + " two tokens");
    decoded_[id] = token;
    kind_[id] = std::max(kind_[id], kind);
    token_to_id_[token] = static_cast<std::uint32_t>(id);
  };
  std::vector<std::string> raw;  // GPT-2 spelling by ID, for decoding
  for (const auto& [token, id] : vocab->members())
    place(IdOf(id), token, 1);
  raw = decoded_;
  for (std::size_t i = 0; i < decoded_.size(); ++i)
    if (kind_[i] == 1)
      decoded_[i] = UnescapeGpt2Bytes(raw[i]);
  if (const auto* added = root.find("added_tokens")) {
    if (!added->is_array())
      throw std::invalid_argument("tokenizer.json added_tokens is not an array");
    for (const auto& entry : added->items()) {
      const auto* id = entry.find("id");
      const auto* content = entry.find("content");
      if (!id || !content || !content->is_string() || content->str().empty() ||
          !IsFalse(entry.find("lstrip")) || !IsFalse(entry.find("rstrip")) ||
          !IsFalse(entry.find("single_word")))
        throw std::invalid_argument("tokenizer.json has an unsupported added token");
      const auto* special = entry.find("special");
      const auto index = IdOf(*id);
      if (index < kind_.size() && kind_[index] == 1 && raw[index] != content->str())
        throw std::invalid_argument("tokenizer.json added token replaces a token");
      place(index, content->str(), special && special->as_bool() ? 3 : 2);
      added_.emplace_back(content->str(), static_cast<std::uint32_t>(index));
    }
  }
  for (std::size_t b = 0; b < 256; ++b) {
    const auto found = token_to_id_.find(ByteToGpt2Utf8(static_cast<std::uint8_t>(b)));
    byte_tokens_[b] = found == token_to_id_.end() ? kInvalid : found->second;
  }
  merges_.reserve(merges->size());
  std::uint32_t rank = 0;
  for (const auto& m : merges->items()) {
    std::string left, right;
    if (m.is_string()) {
      const auto space = m.str().find(' ');
      if (space == std::string::npos)
        throw std::invalid_argument("tokenizer.json has an invalid merge");
      left = m.str().substr(0, space);
      right = m.str().substr(space + 1);
    } else if (m.is_array() && m.size() == 2 && m.items()[0].is_string() &&
               m.items()[1].is_string()) {
      left = m.items()[0].str();
      right = m.items()[1].str();
    } else {
      throw std::invalid_argument("tokenizer.json has an invalid merge");
    }
    const auto a = token_to_id_.find(left);
    const auto b = token_to_id_.find(right);
    if (a == token_to_id_.end() || b == token_to_id_.end())
      throw std::invalid_argument("tokenizer.json merge names an unknown token");
    const auto merged = token_to_id_.find(left + right);
    merges_[{a->second, b->second}] = {
        rank, merged == token_to_id_.end() ? kInvalid : merged->second};
    ++rank;
  }
}

std::vector<std::uint32_t> QwenTokenizer::BpeMergeChunk(
    std::string_view chunk) const {
  if (chunk.empty()) {
    return {};
  }

  // Initial tokenization at byte level
  std::vector<std::uint32_t> word_tokens;
  word_tokens.reserve(chunk.size());

  for (const unsigned char c : chunk) {
    const std::uint32_t tid = byte_tokens_[c];
    if (tid != kInvalid) {
      word_tokens.push_back(tid);
    }
  }

  if (word_tokens.size() <= 1) {
    return word_tokens;
  }

  // Merge the lowest-ranked adjacent pair repeatedly, leftmost first on a
  // tie. Rescanning the whole word per merge is quadratic in the piece, and
  // pre-tokenizer pieces are unbounded (a run of letters or of spaces is one
  // piece), so hold the symbols in a linked list and the candidate pairs in a
  // heap. Stale entries are discarded when popped.
  constexpr std::size_t kNoSymbol = std::numeric_limits<std::size_t>::max();
  const std::size_t count = word_tokens.size();
  std::vector<std::size_t> previous(count);
  std::vector<std::size_t> following(count);
  for (std::size_t i = 0; i < count; ++i) {
    previous[i] = i == 0 ? kNoSymbol : i - 1;
    following[i] = i + 1 < count ? i + 1 : kNoSymbol;
  }

  struct Candidate {
    std::uint32_t rank;
    std::size_t index;  ///< Left symbol; also the left-to-right tie-break.
    std::uint32_t left;
    std::uint32_t right;
  };
  const auto later = [](const Candidate& a, const Candidate& b) {
    return a.rank != b.rank ? a.rank > b.rank : a.index > b.index;
  };
  std::priority_queue<Candidate, std::vector<Candidate>, decltype(later)>
      candidates(later);

  const auto offer = [&](std::size_t index, std::size_t right) {
    const auto merge =
        merges_.find({word_tokens[index], word_tokens[right]});
    if (merge != merges_.end()) {
      candidates.push({
          .rank = merge->second.rank,
          .index = index,
          .left = word_tokens[index],
          .right = word_tokens[right],
      });
    }
  };

  for (std::size_t i = 0; i + 1 < count; ++i) {
    offer(i, i + 1);
  }

  while (!candidates.empty()) {
    const Candidate best = candidates.top();
    candidates.pop();
    const std::size_t right = following[best.index];
    if (word_tokens[best.index] != best.left || right == kNoSymbol ||
        word_tokens[right] != best.right) {
      continue;  // A neighbouring merge already replaced this pair.
    }

    const auto merge = merges_.find({best.left, best.right});
    if (merge == merges_.end() || merge->second.token == kInvalid) {
      break;  // Ranked pair with no vocabulary entry: stop merging.
    }

    word_tokens[best.index] = merge->second.token;
    const std::size_t after = following[right];
    following[best.index] = after;
    if (after != kNoSymbol) {
      previous[after] = best.index;
    }
    word_tokens[right] = kInvalid;

    if (previous[best.index] != kNoSymbol) {
      offer(previous[best.index], best.index);
    }
    if (after != kNoSymbol) {
      offer(best.index, after);
    }
  }

  std::vector<std::uint32_t> merged;
  merged.reserve(count);
  for (std::size_t i = 0; i != kNoSymbol; i = following[i]) {
    merged.push_back(word_tokens[i]);
  }
  return merged;
}

std::vector<std::uint32_t> QwenTokenizer::BpeEncodeText(
    std::string_view text) const {
  // NFC first; ASCII needs neither conversion nor allocation.
  std::string normalized;
  if (std::ranges::any_of(text,
                          [](unsigned char byte) { return byte >= 0x80; })) {
    UErrorCode status = U_ZERO_ERROR;
    const auto* nfc = icu::Normalizer2::getNFCInstance(status);
    if (U_FAILURE(status))
      throw std::runtime_error("could not initialize Qwen NFC normalization");
    icu::StringByteSink<std::string> sink(&normalized);
    nfc->normalizeUTF8(0, icu::StringPiece(text), sink, nullptr, status);
    if (U_FAILURE(status))
      throw std::runtime_error("Qwen NFC normalization failed");
    text = normalized;
  }
  std::vector<std::uint32_t> tokens;
  // Request-local memo of short repeated pieces in long inputs.
  std::unordered_map<std::string_view, std::vector<std::uint32_t>> pieces;
  const bool memo = text.size() >= 1024;
  std::size_t offset = 0;
  while (offset < text.size()) {
    const auto end = Qwen3PieceEnd(text, offset);
    const auto piece = text.substr(offset, end - offset);
    const bool small = memo && piece.size() > 1 && piece.size() <= 64;
    if (small)
      if (const auto found = pieces.find(piece); found != pieces.end()) {
        tokens.insert(tokens.end(), found->second.begin(), found->second.end());
        offset = end;
        continue;
      }
    auto merged = BpeMergeChunk(piece);
    tokens.insert(tokens.end(), merged.begin(), merged.end());
    if (small && pieces.size() < 128)
      pieces.emplace(piece, std::move(merged));
    offset = end;
  }
  return tokens;
}

std::vector<std::uint32_t> QwenTokenizer::Encode(std::string_view text,
                                                 bool parse_special) const {
  if (text.empty())
    return {};
  if (!parse_special || added_.empty())
    return BpeEncodeText(text);
  // Each added token keeps its next occurrence and re-searches only once the
  // cursor has passed it, so the text is walked once overall.
  std::vector<std::uint32_t> tokens;
  std::vector<std::size_t> next(added_.size());
  for (std::size_t i = 0; i < added_.size(); ++i)
    next[i] = text.find(added_[i].first);
  std::size_t pos = 0;
  while (pos < text.size()) {
    std::size_t at = std::string_view::npos;
    std::size_t best = 0;
    for (std::size_t i = 0; i < added_.size(); ++i) {
      if (next[i] != std::string_view::npos && next[i] < pos)
        next[i] = text.find(added_[i].first, pos);
      if (next[i] == std::string_view::npos)
        continue;
      if (at == std::string_view::npos || next[i] < at ||
          (next[i] == at &&
           added_[i].first.size() > added_[best].first.size())) {
        at = next[i];
        best = i;
      }
    }
    if (at == std::string_view::npos) {
      const auto rest = BpeEncodeText(text.substr(pos));
      tokens.insert(tokens.end(), rest.begin(), rest.end());
      break;
    }
    if (at > pos) {
      const auto chunk = BpeEncodeText(text.substr(pos, at - pos));
      tokens.insert(tokens.end(), chunk.begin(), chunk.end());
    }
    tokens.push_back(added_[best].second);
    pos = at + added_[best].first.size();
  }
  return tokens;
}

std::string QwenTokenizer::Decode(std::span<const std::uint32_t> ids,
                                  bool skip_special) const {
  std::string out;
  for (const auto id : ids)
    if (id < kind_.size() && kind_[id] && !(skip_special && kind_[id] == 3))
      out += decoded_[id];
  return out;
}

std::string_view QwenTokenizer::TokenBytes(std::uint32_t id) const {
  return id < kind_.size() && kind_[id] == 1 ? std::string_view(decoded_[id])
                                              : std::string_view{};
}

bool QwenTokenizer::IsSpecial(std::uint32_t id) const {
  return id < kind_.size() && kind_[id] == 3;
}

std::optional<std::uint32_t> QwenTokenizer::Find(
    std::string_view added_token) const {
  for (const auto& [name, id] : added_)
    if (name == added_token)
      return id;
  return std::nullopt;
}

}  // namespace gufo::common
