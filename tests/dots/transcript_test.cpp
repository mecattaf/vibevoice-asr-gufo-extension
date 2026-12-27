// No checkpoint needed. `transcript_test <fixtures> diff` reads one JSON line
// {"raw": "...", "duration": 12.5} per case from stdin and prints the parsed
// result (or ERR) for tests/dots/diff_tm2s.py to compare with checked_result.
#include <cstdio>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <string>

#include "../../src/dots/transcript.hpp"

using namespace gufo::models::dots;
namespace {
int failures = 0;
void Check(bool ok, const char* what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << "\n";
    ++failures;
  }
}
bool Throws(const std::string& raw, double duration) {
  gufo::ext::TranscriptionResult r;
  try {
    ParseTranscript(raw, duration, &r);
  } catch (const std::invalid_argument&) {
    return true;
  } catch (const std::exception&) {
    return true;
  }
  return false;
}
std::string Hex(const std::string& s) {
  std::string out;
  char b[3];
  for (unsigned char c : s) {
    std::snprintf(b, sizeof b, "%02x", c);
    out += b;
  }
  return out;
}
void Diff() {
  std::string line;
  while (std::getline(std::cin, line)) {
    const auto row = gufo::json::parse(line);
    gufo::ext::TranscriptionResult r;
    try {
      ParseTranscript(row.find("raw")->str(), row.find("duration")->as_double(), &r);
    } catch (const std::exception&) {
      std::cout << "ERR\n";
      continue;
    }
    std::cout << "OK " << r.segments.size();
    char b[96];
    for (const auto& s : r.segments) {
      std::snprintf(b, sizeof b, " %.17g %.17g ", s.start, s.end);
      std::cout << b << *s.speaker << ' ' << Hex(s.text);
    }
    std::cout << '\n';
  }
}
void Cases() {
  const std::string one =
      R"({"speaker_count":2,"segments":[{"speaker":"speaker_1","start_s":2.5,"end_s":3.0,"text":" b "},{"speaker":"speaker_0","start_s":0.42,"end_s":2.18,"text":"a"}]})";
  gufo::ext::TranscriptionResult r;
  ParseTranscript(one, 10.0, &r);
  Check(r.segments.size() == 2 && r.segments[0].text == "a" &&
            r.segments[0].start == 0.42 && r.segments[1].text == "b" &&
            *r.segments[1].speaker == "speaker_1" && r.text == "b a",
        "segments sorted by start, text in the model's order and stripped");
  // Equal starts, longer turn first: the text must still extend the prefix
  // published while streaming.
  const std::string overlap =
      R"({"speaker_count":2,"segments":[{"speaker":"speaker_0","start_s":5.0,"end_s":9.0,"text":"long turn"},{"speaker":"speaker_1","start_s":5.0,"end_s":6.0,"text":"overlap"}]})";
  ParseTranscript(overlap, 10.0, &r);
  Check(r.segments[0].text == "overlap" && r.text == "long turn overlap" &&
            r.text.starts_with(CompletePrefixText(overlap)),
        "text extends the streamed prefix when segments are reordered");
  Check(r.segment_timestamp_source == gufo::ext::TranscriptionTimestampSource::kNative,
        "native timestamps");
  ParseTranscript(R"({"speaker_count":1,"segments":[{"speaker":"speaker_0","start_s":9,"end_s":10.5,"text":"x"}]})",
                  10.0, &r);
  Check(r.segments[0].end == 10.0, "end clamped to the duration");
  const auto seg = [](const char* a, const char* b, const char* t) {
    return std::string(R"({"speaker_count":1,"segments":[{"speaker":"speaker_0","start_s":)") +
           a + R"(,"end_s":)" + b + R"(,"text":")" + t + R"("}]})";
  };
  Check(Throws(seg("10", "10.5", "x"), 10.0), "start at the duration");
  Check(Throws(seg("1", "11.01", "x"), 10.0), "end beyond duration + 1");
  Check(!Throws(seg("1", "11", "x"), 10.0), "end exactly duration + 1");
  Check(Throws(seg("1", "1.004", "x"), 10.0), "rounds to an empty segment");
  Check(Throws(seg("1", "2", " "), 10.0), "blank text");
  Check(Throws(seg("1", "2", "x") + " junk", 10.0), "trailing text");
  Check(Throws(R"({"segments":{}})", 10.0) && Throws("[]", 10.0) && Throws("{", 10.0),
        "no segments");
  Check(!Throws(R"({"speaker_count":0,"segments":[]})", 10.0), "empty list");
  Check(Throws(R"({"segments":[1]})", 10.0), "non-object segment");
  Check(CompletePrefixText(R"({"speaker_count":2,"segments":[{"speaker":"speaker_0","start_s":0,"end_s":1,"text":"hello"},{"speaker":"speaker_1","start_s":1,"end_s":2,"text":"wor)") ==
            "hello",
        "prefix text");
}
}  // namespace

int main(int argc, char** argv) {
  if (argc > 2 && std::string(argv[2]) == "diff") {
    Diff();
    return 0;
  }
  Cases();
  if (failures)
    return 1;
  std::cout << "dots transcript ok\n";
  return 0;
}
