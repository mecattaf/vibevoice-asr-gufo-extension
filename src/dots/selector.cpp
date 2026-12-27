// Ported from dots.scribe (Apache-2.0, studio-dots-ai): mini_decoding.py
// TextGuard/loop_penalties, plus a byte-level automaton for the compact JSON
// schema it hands to XGrammar (any_whitespace=False, separators "," and ":").
#include "selector.hpp"

#include <algorithm>
#include <array>
#include <optional>
#include <cmath>
#include <deque>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::dots {
namespace {
// Literal runs of the fixed structure. Each ends in the phase named after it.
constexpr std::string_view kLiterals[] = {
    R"({"speaker_count":)",       // 0 -> integer, then 1
    R"(,"segments":[)",           // 1 -> first array element
    R"({"speaker":"speaker_)",    // 2 -> speaker digits
    R"(,"start_s":)",             // 3 -> number, then 4
    R"(,"end_s":)",               // 4 -> number, then 5
    R"(,"text":")",               // 5 -> string body
    "}",                          // 6 -> after a segment
    "}",                          // 7 -> done
};

enum Phase : std::uint8_t {
  kLit,         // matching kLiterals[lit] at pos
  kNumMinus,    // "-" read, a digit must follow
  kNumZero,     // "0" read (complete)
  kNumInt,      // digits (complete)
  kNumDot,      // "." read, a digit must follow
  kNumFrac,     // fraction digits (complete)
  kNumExp,      // "e" read: sign or digit
  kNumExpSign,  // sign read: a digit must follow
  kNumExpInt,   // exponent digits (complete)
  kArrayFirst,  // after "[": a segment or "]"
  kAfterSeg,    // after a segment: "," or "]"
  kSpeakerFirst,
  kSpeakerLast,   // one non-zero digit read: another digit or the quote
  kSpeakerClose,  // "0" read: the quote only
  kString,
  kEscape,
  kHex,   // `left` hex digits remain
  kUtf8,  // `left` continuation bytes remain, the next in [lo, hi]
  kDone,
};

struct State {
  Phase phase{kLit};
  std::uint8_t lit{0}, pos{0}, left{0}, lo{0}, hi{0};
  bool integer{false};
};

bool Digit(unsigned char c) { return c >= '0' && c <= '9'; }

void EnterLiteral(State& s, int lit, int pos) {
  s.phase = kLit;
  s.lit = static_cast<std::uint8_t>(lit);
  s.pos = static_cast<std::uint8_t>(pos);
}

// The literal just ended: move to the phase it leads into.
void Finish(State& s) {
  switch (s.lit) {
  case 0:
    s = State{};
    s.phase = kNumMinus;
    s.integer = true;
    s.lit = 1;
    s.pos = 255;  // marks "no digit yet": see the number entry rule
    break;
  case 1: s.phase = kArrayFirst; break;
  case 2: s.phase = kSpeakerFirst; break;
  case 3:
  case 4: {
    const auto next = static_cast<std::uint8_t>(s.lit + 1);
    s = State{};
    s.phase = kNumMinus;
    s.lit = next;
    s.pos = 255;
    break;
  }
  case 5: s.phase = kString; break;
  case 6: s.phase = kAfterSeg; break;
  default: s.phase = kDone; break;
  }
}


// Feeds one byte; false if the grammar cannot continue with it.
bool Step(State& s, unsigned char c) {
  switch (s.phase) {
  case kLit:
    if (c != static_cast<unsigned char>(kLiterals[s.lit][s.pos]))
      return false;
    if (++s.pos == kLiterals[s.lit].size())
      Finish(s);
    return true;
  case kNumMinus:
    // pos == 255: nothing read yet. Reached again only after a "-".
    if (c == '-' && s.pos == 255) {
      s.pos = 254;
      return true;
    }
    if (c == '0') {
      s.phase = kNumZero;
      return true;
    }
    if (c >= '1' && c <= '9') {
      s.phase = kNumInt;
      return true;
    }
    return false;
  case kNumZero:
  case kNumInt:
  case kNumFrac:
  case kNumExpInt:
    if (c == ',') {
      EnterLiteral(s, s.lit, 1);
      return true;
    }
    if (s.phase == kNumInt && Digit(c))
      return true;
    if (s.phase == kNumFrac && Digit(c))
      return true;
    if (s.phase == kNumExpInt && Digit(c))
      return true;
    if (s.integer)
      return false;
    if ((s.phase == kNumZero || s.phase == kNumInt) && c == '.') {
      s.phase = kNumDot;
      return true;
    }
    if (s.phase != kNumExpInt && (c == 'e' || c == 'E')) {
      s.phase = kNumExp;
      return true;
    }
    return false;
  case kNumDot:
    if (!Digit(c))
      return false;
    s.phase = kNumFrac;
    return true;
  case kNumExp:
    if (c == '+' || c == '-') {
      s.phase = kNumExpSign;
      return true;
    }
    if (!Digit(c))
      return false;
    s.phase = kNumExpInt;
    return true;
  case kNumExpSign:
    if (!Digit(c))
      return false;
    s.phase = kNumExpInt;
    return true;
  case kArrayFirst:
    if (c == '{') {
      EnterLiteral(s, 2, 1);
      return true;
    }
    if (c == ']') {
      EnterLiteral(s, 7, 0);
      return true;
    }
    return false;
  case kAfterSeg:
    if (c == ',') {
      EnterLiteral(s, 2, 0);
      return true;
    }
    if (c == ']') {
      EnterLiteral(s, 7, 0);
      return true;
    }
    return false;
  case kSpeakerFirst:
    if (c == '0') {
      s.phase = kSpeakerClose;
      return true;
    }
    if (c >= '1' && c <= '9') {
      s.phase = kSpeakerLast;
      return true;
    }
    return false;
  case kSpeakerLast:
    if (Digit(c)) {
      s.phase = kSpeakerClose;
      return true;
    }
    [[fallthrough]];
  case kSpeakerClose:
    if (c != '"')
      return false;
    EnterLiteral(s, 3, 0);
    return true;
  case kString:
    if (c == '"') {
      EnterLiteral(s, 6, 0);
      return true;
    }
    if (c == '\\') {
      s.phase = kEscape;
      return true;
    }
    if (c < 0x20)
      return false;
    if (c < 0x80)
      return true;
    // UTF-8 lead bytes and the range of the first continuation byte.
    s.phase = kUtf8;
    s.lo = 0x80;
    s.hi = 0xbf;
    if (c >= 0xc2 && c <= 0xdf) {
      s.left = 1;
    } else if (c >= 0xe0 && c <= 0xef) {
      s.left = 2;
      if (c == 0xe0)
        s.lo = 0xa0;
      if (c == 0xed)
        s.hi = 0x9f;
    } else if (c >= 0xf0 && c <= 0xf4) {
      s.left = 3;
      if (c == 0xf0)
        s.lo = 0x90;
      if (c == 0xf4)
        s.hi = 0x8f;
    } else {
      return false;
    }
    return true;
  case kEscape:
    if (c == 'u') {
      s.phase = kHex;
      s.left = 4;
      return true;
    }
    if (c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' ||
        c == 'n' || c == 'r' || c == 't') {
      s.phase = kString;
      return true;
    }
    return false;
  case kHex:
    if (!(Digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')))
      return false;
    if (--s.left == 0)
      s.phase = kString;
    return true;
  case kUtf8:
    if (c < s.lo || c > s.hi)
      return false;
    s.lo = 0x80;
    s.hi = 0xbf;
    if (--s.left == 0)
      s.phase = kString;
    return true;
  case kDone:
    return false;
  }
  return false;
}

std::vector<std::uint32_t> Tail(const std::vector<std::uint32_t>& v,
                                std::size_t n) {
  return {v.end() - static_cast<std::ptrdiff_t>(std::min(n, v.size())),
          v.end()};
}

// loop_penalties(): tokens is the recent text of the current value.
void LoopPenalties(const std::vector<std::uint32_t>& tokens,
                   std::vector<std::pair<std::uint32_t, float>>& out) {
  const auto put = [&](std::uint32_t token, float penalty) {
    for (auto& [t, p] : out)
      if (t == token) {
        p = penalty;
        return;
      }
    out.emplace_back(token, penalty);
  };
  if (tokens.size() >= 24) {
    const auto window = Tail(tokens, 32);
    for (std::size_t k = window.size() - 3; k < window.size(); ++k) {
      const auto token = window[k];
      if (std::count(window.begin(), window.end(), token) >= 12)
        put(token, 25.0F);
    }
  }
  for (std::size_t period = 1;
       period <= std::min<std::size_t>(16, tokens.size() / 3); ++period) {
    const std::size_t copies = period == 1 ? 4 : 3;
    if (tokens.size() < period * copies)
      continue;
    bool same = true;
    const std::size_t end = tokens.size();
    for (std::size_t k = 0; k < period * copies && same; ++k)
      same = tokens[end - period * copies + k] == tokens[end - period + k % period];
    if (same)
      put(tokens[end - period], 50.0F);
  }
}
}  // namespace

SelectorPolicy UpstreamPolicy(Family family) {
  // Mini: TextGuard and XGrammar in both its Transformers and vLLM runtimes.
  // Omni: hf_runtime.py generate() and client.py's request carry neither; the
  // 30B is plain greedy decoding to the stop tokens (reference: HF).
  return family == Family::kMini ? SelectorPolicy{true, true}
                                 : SelectorPolicy{false, false};
}

struct TokenSelector::Impl {
  std::shared_ptr<const Tokenizer> tokenizer;
  std::array<std::uint32_t, 2> stops;
  std::size_t vocabulary;
  SelectorPolicy policy;
  // Per token, what the grammar sees. Added tokens (<|im_start|>, <blank12>,
  // ...) count as their literal text, as XGrammar's TokenizerInfo does; IDs
  // beyond the tokenizer have no bytes and are never allowed.
  std::vector<std::string_view> bytes;
  std::deque<std::string> literals;
  std::uint32_t text_key{}, speaker_key{}, separator{};
  std::vector<float> penalty;  // per token, zero except where flagged
  std::vector<std::uint32_t> flagged;

  // Guard state.
  std::vector<std::uint32_t> ids;
  std::vector<std::size_t> starts;
  std::optional<std::size_t> text_start;
  bool escaped{false};
  // Grammar state.
  State state;
  bool finished{false};

  std::uint32_t Single(std::string_view text) const {
    const auto encoded = tokenizer->Encode(text);
    if (encoded.size() != 1)
      throw std::runtime_error("tokenizer has no single token for " +
                               std::string(text));
    return encoded[0];
  }

  void Advance(std::uint32_t token) {
    ids.push_back(token);
    if (text_start) {
      for (const char c : tokenizer->TokenBytes(token)) {
        if (escaped) {
          escaped = false;
        } else if (c == '\\') {
          escaped = true;
        } else if (c == '"') {
          text_start.reset();
          break;
        }
      }
    } else if (token == separator && ids.size() >= 2) {
      const auto previous = ids[ids.size() - 2];
      if (previous == text_key)
        text_start = ids.size();
      else if (previous == speaker_key)
        starts.push_back(ids.size() - 2);
    }
  }

  void Penalties(std::vector<std::pair<std::uint32_t, float>>& out) const {
    if (text_start) {
      const auto from = std::max(*text_start, ids.size() > 48 ? ids.size() - 48 : 0);
      LoopPenalties({ids.begin() + static_cast<std::ptrdiff_t>(from), ids.end()},
                    out);
    }
    if (starts.size() >= 3) {
      const auto a = starts[starts.size() - 3];
      const auto b = starts[starts.size() - 2];
      const auto c = starts[starts.size() - 1];
      const auto n = ids.size() - c;
      if (n >= 10 && n < c - b && b - a == c - b &&
          std::equal(ids.begin() + a, ids.begin() + b, ids.begin() + b) &&
          std::equal(ids.begin() + c, ids.end(), ids.begin() + b)) {
        const auto token = ids[b + n];
        bool replaced = false;
        for (auto& [t, p] : out)
          if (t == token) {
            p = 50.0F;
            replaced = true;
          }
        if (!replaced)
          out.emplace_back(token, 50.0F);
      }
    }
  }

  bool IsStop(std::uint32_t t) const { return t == stops[0] || t == stops[1]; }

  bool Allowed(std::uint32_t token) const {
    if (IsStop(token))
      return state.phase == kDone;
    if (token >= bytes.size() || bytes[token].empty())
      return false;
    State copy = state;
    for (const char c : bytes[token])
      if (!Step(copy, static_cast<unsigned char>(c)))
        return false;
    return true;
  }
};

TokenSelector::TokenSelector(std::shared_ptr<const Tokenizer> tokenizer,
                             const ModelConfig& config, SelectorPolicy policy)
    : impl_(std::make_unique<Impl>()) {
  if (!tokenizer)
    throw std::invalid_argument("null tokenizer");
  auto& d = *impl_;
  d.tokenizer = std::move(tokenizer);
  d.stops = config.stops;
  d.vocabulary = config.text.vocabulary;
  d.policy = policy;
  d.penalty.assign(d.vocabulary, 0.0F);
  if (policy.grammar) {
    d.bytes.resize(std::min(d.vocabulary, d.tokenizer->size()));
    for (std::size_t i = 0; i < d.bytes.size(); ++i) {
      const auto id = static_cast<std::uint32_t>(i);
      d.bytes[i] = d.tokenizer->TokenBytes(id);
      if (d.bytes[i].empty() && d.tokenizer->IsSpecial(id)) {
        const std::uint32_t one[] = {id};
        d.literals.push_back(d.tokenizer->Decode(one, false));
        d.bytes[i] = d.literals.back();
      }
    }
  }
  if (policy.guard) {
    d.text_key = d.Single("text");
    d.speaker_key = d.Single("speaker");
    d.separator = d.Single("\":\"");
  }
}
TokenSelector::~TokenSelector() = default;

bool TokenSelector::Finished() const { return impl_->finished; }

void TokenSelector::Reset() {
  auto& d = *impl_;
  d.ids.clear();
  d.starts.clear();
  d.text_start.reset();
  d.escaped = false;
  d.state = State{};
  d.finished = false;
}

std::uint32_t TokenSelector::Next(std::span<const float> logits) {
  auto& d = *impl_;
  if (d.finished)
    throw std::runtime_error("selector already finished");
  if (logits.size() != d.vocabulary)
    throw std::invalid_argument("logits do not match the vocabulary size");

  std::vector<std::pair<std::uint32_t, float>> penalties;
  if (d.policy.guard) {
    d.Penalties(penalties);
    for (const auto& [t, p] : penalties)
      if (t < d.vocabulary)
        d.penalty[t] = p;
  }
  struct Clear {
    Impl& d;
    const std::vector<std::pair<std::uint32_t, float>>& list;
    ~Clear() {
      for (const auto& [t, p] : list)
        if (t < d.vocabulary)
          d.penalty[t] = 0.0F;
    }
  } clear{d, penalties};

  const float* x = logits.data();
  const float* pen = d.penalty.data();
  const std::size_t n = logits.size();
  // Highest value, lowest ID on ties; NaN anywhere is an error.
  float best = -std::numeric_limits<float>::infinity();
  std::uint32_t winner = 0;
  bool have = false;
  for (std::size_t i = 0; i < n; ++i) {
    const float v = x[i] - pen[i];
    if (std::isnan(v))
      throw std::runtime_error("non-finite logit");
    if (v > best || (!have && v >= best)) {
      best = v;
      winner = static_cast<std::uint32_t>(i);
      have = true;
    }
  }
  if (d.policy.grammar && !(have && d.Allowed(winner))) {
    // The argmax is not allowed: scan for the best allowed token, testing
    // the grammar only where a token would take the lead.
    have = false;
    best = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
      const float v = x[i] - pen[i];
      if ((v > best || (!have && v >= best)) && v != -std::numeric_limits<float>::infinity() &&
          d.Allowed(static_cast<std::uint32_t>(i))) {
        best = v;
        winner = static_cast<std::uint32_t>(i);
        have = true;
      }
    }
    if (!have)
      throw std::runtime_error("no token is allowed by the grammar");
  }
  if (!have || !std::isfinite(best))
    throw std::runtime_error("non-finite winning logit");

  if (d.policy.guard)
    d.Advance(winner);
  if (d.IsStop(winner)) {
    d.finished = true;
  } else if (d.policy.grammar) {
    for (const char c : d.bytes[winner])
      Step(d.state, static_cast<unsigned char>(c));
  }
  return winner;
}
}  // namespace gufo::models::dots
