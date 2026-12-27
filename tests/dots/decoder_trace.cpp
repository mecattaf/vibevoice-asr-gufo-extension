// GPU diagnostic for the dots text decoder, run by hand with model files:
//   dots_decoder_trace --model DIR [--reference DIR] [--context N]
//     [--layers N] [--bench-prompt N] [--bench-steps N] [--skip-checks]
// Compares greedy text against reference token IDs when --reference holds
// text_prompt_ids.npy, text_first_logits.npy and text_greedy_ids.npy, checks
// that prefill chunking, an audio scatter and prefill-versus-step agree, and
// prints prefill and decode throughput. Not a ctest test.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "../../src/dots/hip/text_decoder.hpp"
#include "../../src/vibevoice/model_files.hpp"

namespace d = gufo::models::dots;
// Read straight from config.json so the trace links nothing but the decoder.
namespace {
double Num(const gufo::json::Value& o, const char* key, double fallback = -1) {
  const auto* v = o.find(key);
  if (!v) {
    if (fallback < 0)
      throw std::invalid_argument(std::string("config misses ") + key);
    return fallback;
  }
  return v->as_double();
}
}  // namespace
namespace dh = gufo::models::dots::hip;
namespace v = gufo::models::vibevoice;
namespace vh = gufo::models::vibevoice::hip;
namespace {
using Clock = std::chrono::steady_clock;
double Seconds(Clock::time_point a) {
  return std::chrono::duration<double>(Clock::now() - a).count();
}

struct Npy {
  std::vector<char> data;
  std::string descr;
  std::size_t count{};
};
bool ReadNpy(const std::string& path, Npy& out) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return false;
  char magic[10];
  in.read(magic, 10);
  const std::size_t header = static_cast<unsigned char>(magic[8]) |
                             (static_cast<unsigned char>(magic[9]) << 8);
  std::string text(header, ' ');
  in.read(text.data(), header);
  const auto at = text.find("'descr':");
  const auto q = text.find('\'', at + 8);
  out.descr = text.substr(q + 1, text.find('\'', q + 1) - q - 1);
  out.data.assign(std::istreambuf_iterator<char>(in), {});
  out.count = out.data.size() / (out.descr == "<i8" ? 8 : 4);
  return true;
}

struct Diff {
  float max_abs{};
  std::size_t argmax_a{}, argmax_b{};
  std::size_t top10_overlap{};
};
std::vector<std::size_t> Top(const std::vector<float>& x, std::size_t n) {
  std::vector<std::size_t> idx(x.size());
  for (std::size_t i = 0; i < idx.size(); ++i)
    idx[i] = i;
  std::partial_sort(idx.begin(), idx.begin() + n, idx.end(),
                    [&](auto a, auto b) { return x[a] > x[b]; });
  idx.resize(n);
  return idx;
}
Diff Compare(const std::vector<float>& a, const std::vector<float>& b) {
  Diff r;
  for (std::size_t i = 0; i < a.size(); ++i)
    r.max_abs = std::max(r.max_abs, std::fabs(a[i] - b[i]));
  const auto ta = Top(a, 10), tb = Top(b, 10);
  r.argmax_a = ta[0];
  r.argmax_b = tb[0];
  for (auto x : ta)
    r.top10_overlap += std::count(tb.begin(), tb.end(), x);
  return r;
}
bool Finite(const std::vector<float>& x) {
  for (float f : x)
    if (!std::isfinite(f))
      return false;
  return true;
}
std::uint32_t Argmax(std::span<const float> x) {
  return static_cast<std::uint32_t>(std::max_element(x.begin(), x.end()) -
                                    x.begin());
}
std::vector<float> Copy(std::span<const float> x) {
  return {x.begin(), x.end()};
}
int failures = 0;
void Expect(bool ok, const char* what) {
  std::printf("%s: %s\n", ok ? "PASS" : "FAIL", what);
  failures += !ok;
}
}  // namespace

int main(int argc, char** argv) {
  std::map<std::string, std::string> arg;
  for (int i = 1; i + 1 < argc; i += 2)
    arg[argv[i]] = argv[i + 1];
  for (int i = 1; i < argc; ++i)
    if (std::string(argv[i]) == "--skip-checks")
      arg["--skip-checks"] = "1";
  try {
    const std::string dir = arg.at("--model");
    const auto root = v::ReadJson(dir + "/config.json");
    const auto& thinker = *root.find("thinker_config");
    const auto& tc = *thinker.find("text_config");
    d::TextConfig tcfg;
    tcfg.layers = Num(tc, "num_hidden_layers");
    tcfg.hidden = Num(tc, "hidden_size");
    tcfg.intermediate = Num(tc, "intermediate_size", 0);
    tcfg.query_heads = Num(tc, "num_attention_heads");
    tcfg.key_heads = Num(tc, "num_key_value_heads");
    tcfg.head_dim = Num(tc, "head_dim");
    tcfg.vocabulary = Num(tc, "vocab_size");
    tcfg.experts = Num(tc, "num_experts", 0);
    tcfg.experts_per_token = Num(tc, "num_experts_per_tok", 0);
    tcfg.expert_intermediate = Num(tc, "moe_intermediate_size", 0);
    tcfg.rope_theta = Num(tc, "rope_theta", 1e6);
    tcfg.epsilon = Num(tc, "rms_norm_eps");
    struct { d::TextConfig text; std::uint32_t audio_token; } config{
        tcfg, static_cast<std::uint32_t>(Num(thinker, "audio_token_id"))};
    if (arg.count("--layers"))
      config.text.layers = std::stoul(arg["--layers"]);
    const std::size_t context =
        arg.count("--context") ? std::stoul(arg["--context"]) : 4096;
    auto t0 = Clock::now();
    auto files = std::make_shared<v::ModelFiles>(
        dir, [](const gufo::json::Value&) {});
    auto weights = std::make_shared<vh::DeviceWeights>(files);
    dh::TextDecoder decoder(weights, config.text, context);
    std::printf("load %.1f s, resident %.2f GiB, %zu layers, %s\n", Seconds(t0),
                decoder.ResidentBytes() / 1073741824.0, config.text.layers,
                config.text.experts ? "moe" : "dense");

    std::vector<std::uint32_t> prompt;
    Npy ref_prompt, ref_logits, ref_greedy;
    const std::string ref = arg.count("--reference") ? arg["--reference"] : "";
    const bool have_ref = !ref.empty() &&
                          ReadNpy(ref + "/text_prompt_ids.npy", ref_prompt) &&
                          ReadNpy(ref + "/text_first_logits.npy", ref_logits) &&
                          ReadNpy(ref + "/text_greedy_ids.npy", ref_greedy);
    if (have_ref)
      for (std::size_t i = 0; i < ref_prompt.count; ++i)
        prompt.push_back(static_cast<std::uint32_t>(
            reinterpret_cast<const std::int64_t*>(ref_prompt.data.data())[i]));
    else  // Qwen chat prefix; token IDs only need to be valid.
      prompt = {151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645,
                198, 151644, 872, 198, 7985, 825, 2805, 11652, 911, 279, 9396,
                13, 151645, 198, 151644, 77091, 198};
    std::printf("prompt %zu tokens, reference %s\n", prompt.size(),
                have_ref ? "found" : "absent");
    const auto none = [] { return false; };

    if (!arg.count("--skip-checks")) {
      // 1. Reference text continuation.
      auto logits = Copy(decoder.Prefill(prompt, 0xFFFFFFFFU, nullptr, 0, none));
      Expect(Finite(logits), "prefill logits finite");
      if (have_ref) {
        const auto* r = reinterpret_cast<const float*>(ref_logits.data.data());
        std::vector<float> want(r, r + ref_logits.count);
        const auto df = Compare(logits, want);
        std::printf("first logits vs reference: max|diff| %.4f argmax %zu/%zu "
                    "top10 overlap %zu\n", df.max_abs, df.argmax_a, df.argmax_b,
                    df.top10_overlap);
        Expect(df.argmax_a == df.argmax_b, "first-token argmax matches reference");
      }
      std::vector<std::uint32_t> gen;
      for (int i = 0; i < 32; ++i) {
        const auto next = Argmax(logits);
        gen.push_back(next);
        logits = Copy(decoder.Step(next));
      }
      std::printf("greedy:");
      for (auto t : gen)
        std::printf(" %u", t);
      std::printf("\n");
      if (have_ref) {
        // The reference sets min_new_tokens=32, which suppresses a stop token
        // that greedy decoding would emit; compare up to our first stop.
        const auto* g =
            reinterpret_cast<const std::int64_t*>(ref_greedy.data.data());
        std::size_t same = 0, limit = std::min<std::size_t>(gen.size(), ref_greedy.count);
        for (std::size_t i = 0; i < limit; ++i)
          if (gen[i] == 151643U || gen[i] == 151645U) {
            limit = i;
            break;
          }
        while (same < limit && std::int64_t(gen[same]) == g[same])
          ++same;
        std::printf("greedy matches reference for %zu of %zu tokens before the "
                    "first stop token\n", same, limit);
        Expect(same == limit, "greedy continuation equals reference IDs");
      }

      // 2. Chunk invariance with an audio scatter, across the 1024 boundary.
      const auto vocab = config.text.vocabulary;
      const std::size_t pads = 300, H = config.text.hidden;
      std::vector<std::uint32_t> big;
      for (int rep = 0; rep < 12; ++rep)
        big.insert(big.end(), prompt.begin(), prompt.end());
      big.insert(big.begin() + 100, pads, config.audio_token);
      for (std::size_t i = 0; i < big.size(); ++i)
        if (big[i] >= vocab)
          big[i] = 1000 + i;
      std::vector<float> host(pads * H);
      for (std::size_t i = 0; i < host.size(); ++i)
        host[i] = 0.5F * std::sin(0.001F * float(i % 977) + float(i / H) * 0.01F);
      vh::Buffer<float> audio(host.size());
      vh::Check(hipMemcpy(audio.get(), host.data(), host.size() * 4,
                          hipMemcpyHostToDevice),
                "upload test audio");
      std::vector<std::vector<float>> by;
      for (std::size_t chunk : {1024U, 512U, 333U, 64U}) {
        decoder.SetPrefillChunk(chunk);
        by.push_back(Copy(decoder.Prefill(big, config.audio_token, audio.get(),
                                          pads, none)));
        std::printf("chunk %zu: argmax %u finite %d\n", chunk, Argmax(by.back()),
                    Finite(by.back()));
      }
      for (std::size_t i = 1; i < by.size(); ++i) {
        const auto df = Compare(by[0], by[i]);
        std::printf("  chunk variant %zu vs 1024: max|diff| %.4f top10 %zu\n", i,
                    df.max_abs, df.top10_overlap);
        Expect(df.argmax_a == df.argmax_b && df.top10_overlap >= 9,
               "prefill chunk invariance (argmax, top-10)");
      }
      decoder.SetPrefillChunk(1024);
      // 3. prefill(N) versus prefill(N-1) + Step.
      auto full = Copy(decoder.Prefill(big, config.audio_token, audio.get(), pads,
                                       none));
      std::vector<std::uint32_t> head(big.begin(), big.end() - 1);
      decoder.Prefill(head, config.audio_token, audio.get(), pads, none);
      auto stepped = Copy(decoder.Step(big.back()));
      const auto df = Compare(full, stepped);
      std::printf("prefill(N) vs prefill(N-1)+step: max|diff| %.4f top10 %zu\n",
                  df.max_abs, df.top10_overlap);
      Expect(df.argmax_a == df.argmax_b && df.top10_overlap >= 9,
             "prefill versus single-token step agree");
    }

    // 3b. Clip fixtures: prompt with the audio features the reference tower
    // produced, scattered over the audio pads, then greedy decode.
    if (arg.count("--clip") && !ref.empty()) {
      const std::string name = arg["--clip"];
      Npy ids, feat, first, greedy;
      if (!ReadNpy(ref + "/" + name + "_prompt_ids.npy", ids) ||
          !ReadNpy(ref + "/" + name + "_audio_features.npy", feat) ||
          !ReadNpy(ref + "/" + name + "_first_logits.npy", first) ||
          !ReadNpy(ref + "/" + name + "_greedy_ids.npy", greedy))
        throw std::runtime_error("missing clip fixtures for " + name);
      std::vector<std::uint32_t> cp;
      for (std::size_t i = 0; i < ids.count; ++i)
        cp.push_back(static_cast<std::uint32_t>(
            reinterpret_cast<const std::int64_t*>(ids.data.data())[i]));
      const std::size_t slots = feat.count / config.text.hidden;
      vh::Buffer<float> dev(feat.count);
      vh::Check(hipMemcpy(dev.get(), feat.data.data(), feat.count * 4,
                          hipMemcpyHostToDevice),
                "upload clip audio");
      t0 = Clock::now();
      auto lg = Copy(decoder.Prefill(cp, config.audio_token, dev.get(), slots,
                                     none));
      const double pt = Seconds(t0);
      const auto* r = reinterpret_cast<const float*>(first.data.data());
      const auto df = Compare(lg, std::vector<float>(r, r + first.count));
      std::printf("%s: prompt %zu tokens (%zu audio) prefill %.2f s; first "
                  "logits max|diff| %.4f argmax %zu/%zu top10 %zu\n",
                  name.c_str(), cp.size(), slots, pt, df.max_abs, df.argmax_a,
                  df.argmax_b, df.top10_overlap);
      const auto* g = reinterpret_cast<const std::int64_t*>(greedy.data.data());
      std::size_t same = 0, produced = 0;
      bool diverged = false;
      t0 = Clock::now();
      for (; produced < greedy.count; ++produced) {
        const auto next = Argmax(lg);
        if (!diverged && std::int64_t(next) == g[produced])
          ++same;
        else if (!diverged) {
          diverged = true;
          std::printf("  first divergence at %zu: ours %u (logit %.3f) reference "
                      "%lld (logit %.3f)\n", produced, next, lg[next],
                      static_cast<long long>(g[produced]),
                      lg[static_cast<std::size_t>(g[produced])]);
          break;
        }
        if (next == 151643U || next == 151645U)
          break;
        lg = Copy(decoder.Step(next));
      }
      std::printf("%s: greedy matches reference for %zu of %zu tokens, %.1f "
                  "tokens/s\n", name.c_str(), same, greedy.count,
                  produced / Seconds(t0));
      Expect(same == greedy.count, "clip greedy transcript equals reference IDs");
    }

    // 4. Throughput.
    const std::size_t bench_prompt =
        arg.count("--bench-prompt") ? std::stoul(arg["--bench-prompt"]) : 0;
    const std::size_t bench_steps =
        arg.count("--bench-steps") ? std::stoul(arg["--bench-steps"]) : 256;
    std::vector<std::uint32_t> text;
    const std::size_t n = std::min(bench_prompt ? bench_prompt : 4096,
                                   context - bench_steps - 1);
    for (std::size_t i = 0; i < n; ++i)
      text.push_back(prompt[i % prompt.size()]);
    decoder.SetPrefillChunk(1024);
    t0 = Clock::now();
    auto logits = Copy(decoder.Prefill(text, 0xFFFFFFFFU, nullptr, 0, none));
    const auto pre = Seconds(t0);
    std::printf("prefill %zu tokens: %.2f s, %.0f tokens/s\n", n, pre, n / pre);
    t0 = Clock::now();
    for (std::size_t i = 0; i < bench_steps; ++i)
      logits = Copy(decoder.Step(Argmax(logits)));
    const auto dec = Seconds(t0);
    std::printf("decode %zu steps at context %zu: %.2f s, %.1f tokens/s\n",
                bench_steps, n, dec, bench_steps / dec);
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "OK", failures);
    return failures ? 1 : 0;
  } catch (const std::exception& e) {
    std::printf("error: %s\n", e.what());
    return 2;
  }
}
