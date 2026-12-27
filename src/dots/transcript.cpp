// Ported from dots.scribe (Apache-2.0, studio-dots-ai): mini.py checked_result
// over schema.py parse_scribe_json. Every segment must survive upstream's own
// cleaning, otherwise the result is an error (never a repaired transcript).
#include "transcript.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <gufo/ext/json.hpp>
#include <optional>
#include <stdexcept>
#include <vector>

namespace gufo::models::dots {
namespace {
using json::Value;

[[noreturn]] void Fail(const char* what) { throw std::invalid_argument(what); }

// Length of a Python str.isspace() code point at s[i...], or 0.
std::size_t SpaceAt(std::string_view s, std::size_t i) {
  const auto b = [&](std::size_t k) {
    return i + k < s.size() ? static_cast<unsigned char>(s[i + k]) : 0U;
  };
  const unsigned c = b(0);
  if ((c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x20))
    return 1;
  if (c == 0xc2 && (b(1) == 0x85 || b(1) == 0xa0))
    return 2;
  if (c == 0xe1 && b(1) == 0x9a && b(2) == 0x80)
    return 3;
  if (c == 0xe2 && b(1) == 0x80 &&
      ((b(2) >= 0x80 && b(2) <= 0x8a) || b(2) == 0xa8 || b(2) == 0xa9 ||
       b(2) == 0xaf))
    return 3;
  if (c == 0xe2 && b(1) == 0x81 && b(2) == 0x9f)
    return 3;
  if (c == 0xe3 && b(1) == 0x80 && b(2) == 0x80)
    return 3;
  return 0;
}
std::string Strip(std::string_view s) {
  std::size_t first = 0;
  while (first < s.size()) {
    const auto n = SpaceAt(s, first);
    if (!n)
      break;
    first += n;
  }
  std::size_t last = s.size();
  while (last > first) {
    // Step back to the start of the previous code point.
    std::size_t p = last - 1;
    while (p > first && (static_cast<unsigned char>(s[p]) & 0xc0) == 0x80)
      --p;
    if (SpaceAt(s.substr(0, last), p) != last - p)
      break;
    last = p;
  }
  return std::string(s.substr(first, last - first));
}

// The last member wins, as in Python's json.loads.
const Value* Member(const Value& object, const char* key) {
  const Value* found = nullptr;
  for (const auto& [k, v] : object.members())
    if (k == key)
      found = &v;
  return found;
}

// float(value) of upstream's _coerce_finite_float, for numbers and plain
// decimal strings; anything else (bool, null, other text) is None.
std::optional<double> Coerce(const Value* v) {
  if (!v)
    return {};
  double x = 0;
  if (v->is_number()) {
    x = v->as_double();
  } else if (v->is_string()) {
    auto s = Strip(v->str());
    // float() accepts underscores between digits ("1_0").
    for (std::size_t i = s.find('_'); i != std::string::npos; i = s.find('_', i)) {
      if (i == 0 || i + 1 >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i - 1])) ||
          !std::isdigit(static_cast<unsigned char>(s[i + 1])))
        return {};
      s.erase(i, 1);
    }
    if (s.empty() ||
        s.find_first_not_of("+-.0123456789eE") != std::string::npos)
      return {};
    char* end = nullptr;
    x = std::strtod(s.c_str(), &end);
    if (end != s.c_str() + s.size())
      return {};
  } else {
    return {};
  }
  if (!std::isfinite(x))
    return {};
  return x;
}

// Python round(x, 2): correctly rounded decimal, ties to even.
double Round2(double x) {
  char buffer[512];
  std::snprintf(buffer, sizeof buffer, "%.2f", x);
  return std::strtod(buffer, nullptr);
}

void Append(std::string& text, std::string_view piece) {
  if (!text.empty())
    text += ' ';
  text.append(piece);
}
}  // namespace

void ParseTranscript(std::string_view raw, double duration,
                     ext::TranscriptionResult* result) {
  if (!result)
    Fail("null transcript destination");
  const auto root = json::parse(raw);
  if (!root.is_object())
    Fail("Missing transcript segments");
  const auto* list = Member(root, "segments");
  if (!list || !list->is_array())
    Fail("Missing transcript segments");

  std::vector<ext::TranscriptionSegment> segments;
  // The text keeps the model's own order, so that the prefix published while
  // streaming (CompletePrefixText) is always a prefix of the final text; only
  // the segments are sorted.
  std::string joined;
  for (const auto& item : list->items()) {
    if (!item.is_object())
      Fail("Incomplete or malformed segment");
    const auto* text = Member(item, "text");
    if (!text || !text->is_string())
      Fail("Incomplete or malformed segment");
    const auto body = Strip(text->str());
    const auto* speaker = Member(item, "speaker");
    std::string label = speaker && speaker->is_string() ? Strip(speaker->str())
                                                        : std::string();
    if (label.empty())
      label = "speaker_0";
    const auto* a = Member(item, "start_s");
    const auto* b = Member(item, "end_s");
    const auto start = Coerce(a ? a : Member(item, "start"));
    const auto end = Coerce(b ? b : Member(item, "end"));
    if (!start || !end || body.empty())
      Fail("Incomplete or malformed segment");
    const double s = std::max(0.0, Round2(*start));
    const double e = std::max(s, Round2(*end));
    if (e <= s)
      Fail("Incomplete or malformed segment");
    if (s >= duration || e > duration + 1)
      Fail("Timestamp outside the recording");
    Append(joined, body);
    segments.push_back({s, e, body, label});
  }
  std::stable_sort(segments.begin(), segments.end(),
                   [](const auto& x, const auto& y) {
                     return x.start != y.start ? x.start < y.start
                                               : x.end < y.end;
                   });
  for (auto& segment : segments)
    segment.end = std::min(segment.end, duration);
  result->text = std::move(joined);
  result->segments = std::move(segments);
  result->segment_timestamp_source = ext::TranscriptionTimestampSource::kNative;
}

std::string CompletePrefixText(std::string_view json) {
  std::string text;
  std::size_t depth = 0, first = 0;
  bool quoted = false, escaped = false;
  for (std::size_t i = 0; i < json.size(); ++i) {
    const char c = json[i];
    if (quoted) {
      if (escaped)
        escaped = false;
      else if (c == '\\')
        escaped = true;
      else if (c == '"')
        quoted = false;
    } else if (c == '"') {
      quoted = true;
    } else if (c == '{' || c == '[') {
      if (++depth == 3 && c == '{')
        first = i;
    } else if (c == '}' || c == ']') {
      if (depth == 0)
        break;
      if (depth-- == 3 && c == '}') {
        try {
          const auto row = json::parse(json.substr(first, i + 1 - first));
          const auto* t = Member(row, "text");
          if (t && t->is_string()) {
            const auto body = Strip(t->str());
            if (!body.empty())
              Append(text, body);
          }
        } catch (const std::exception&) {
          // A malformed segment adds nothing; the final parse reports it.
        }
      }
    }
  }
  return text;
}
}  // namespace gufo::models::dots
