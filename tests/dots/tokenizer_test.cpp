// Needs checkpoints: GUFO_DOTS_MINI_MODEL and GUFO_DOTS_OMNI_MODEL name
// directories holding tokenizer.json; skipped (77) when neither is set.
// The expected IDs below come from the Hugging Face `tokenizers` library on
// the same tokenizer.json files.
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../src/dots/tokenizer.hpp"

using gufo::models::dots::Tokenizer;
namespace {
int failures = 0;
void Check(bool ok, const char* what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << "\n";
    ++failures;
  }
}
using Ids = std::vector<std::uint32_t>;
void Run(const char* directory) {
  const Tokenizer tokenizer(directory);
  Check(tokenizer.Encode("") == Ids{}, "empty text");
  Check(tokenizer.Encode("Hello, world!") == Ids{9707, 11, 1879, 0}, "ascii");
  Check(tokenizer.Encode("0") == Ids{15} && tokenizer.Encode("2") == Ids{17},
        "TM2S digits are plain tokens");
  // Special spellings in the text stay BPE; callers insert special IDs.
  const auto text = tokenizer.Encode("<|im_start|>");
  Check(text.size() > 1, "special spelling is not parsed");
  const auto start = tokenizer.SpecialId("<|im_start|>");
  const auto end = tokenizer.SpecialId("<|im_end|>");
  Check(start == 151644U && end == 151645U, "special IDs");
  Check(tokenizer.IsSpecial(start) && !tokenizer.IsSpecial(9707), "IsSpecial");
  Check(tokenizer.TokenBytes(9707) == "Hello" && tokenizer.TokenBytes(start).empty(),
        "TokenBytes");
  const Ids ids{start, 9707, end};
  Check(tokenizer.Decode(ids, false) == "<|im_start|>Hello<|im_end|>", "decode");
  Check(tokenizer.Decode(ids, true) == "Hello", "decode skipping special");
  const std::string mixed = "Zażółć gęślą jaźń 你好，世界 \xF0\x9F\x98\x80 e\xCC\x81";
  Check(tokenizer.Decode(tokenizer.Encode(mixed), false) ==
            "Zażółć gęślą jaźń 你好，世界 \xF0\x9F\x98\x80 \xC3\xA9",
        "round trip is NFC");
  bool threw = false;
  try {
    (void)tokenizer.SpecialId("<|no_such_token|>");
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Check(threw, "unknown special token throws");
  Check(tokenizer.size() > 151675, "vocabulary size");
  const auto pad = tokenizer.SpecialId("<|audio_pad|>");
  Check(pad == 151675U || pad == 151676U, "audio pad ID");
}
}  // namespace

int main() {
  bool ran = false;
  for (const char* name : {"GUFO_DOTS_MINI_MODEL", "GUFO_DOTS_OMNI_MODEL"})
    if (const char* directory = std::getenv(name); directory && *directory) {
      Run(directory);
      ran = true;
    }
  if (!ran)
    return 77;
  if (failures)
    return 1;
  std::cout << "dots tokenizer ok\n";
}
