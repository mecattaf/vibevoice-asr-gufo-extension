// GPU diagnostic for the dots log-mel frontend and audio tower, run by hand
// with model files:
//   dots_encoder_trace --model DIR --reference DIR [--clip 10|30]
//     [--pcm FILE.npy] [--features FILE.npy] [--full 0|1] [--bench N] [--minutes M]
// Compares mel, the convolution output and the projected audio features with
// the reference arrays clipNN_{pcm,mel,conv,audio_features}.npy (cosine, max
// absolute error, relative L2), times the encoder, and with --minutes feeds
// the clip tiled to that length to check long audio. Not a ctest test.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "../../src/dots/config.hpp"
#include "../../src/dots/hip/audio_encoder.hpp"
#include "../../src/dots/hip/audio_ops.hpp"
#include "../../src/vibevoice/hip/audio_ops.hpp"
#include "../../src/vibevoice/model_files.hpp"

namespace d = gufo::models::dots;
namespace dh = gufo::models::dots::hip;
namespace v = gufo::models::vibevoice;
namespace vh = gufo::models::vibevoice::hip;
namespace {
using Clock = std::chrono::steady_clock;
double Seconds(Clock::time_point a) {
  return std::chrono::duration<double>(Clock::now() - a).count();
}

bool ReadNpy(const std::string& path, std::vector<float>& out,
             std::vector<std::size_t>& shape) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return false;
  char magic[10];
  in.read(magic, 10);
  const std::size_t header = static_cast<unsigned char>(magic[8]) |
                             (static_cast<unsigned char>(magic[9]) << 8);
  std::string text(header, ' ');
  in.read(text.data(), header);
  if (text.find("<f4") == std::string::npos)
    return false;
  const auto open = text.find('(', text.find("shape"));
  const auto close = text.find(')', open);
  shape.clear();
  for (std::size_t at = open + 1; at < close;) {
    const auto comma = text.find(',', at);
    const auto end = std::min(comma, close);
    if (end > at && text.find_first_of("0123456789", at) < end)
      shape.push_back(std::stoul(text.substr(at, end - at)));
    at = end + 1;
  }
  std::vector<char> raw((std::istreambuf_iterator<char>(in)), {});
  out.resize(raw.size() / 4);
  std::memcpy(out.data(), raw.data(), out.size() * 4);
  return true;
}

void Compare(const char* name, const std::vector<float>& got,
             const std::vector<float>& want) {
  if (got.size() != want.size()) {
    std::fprintf(stderr, "%-10s SIZE MISMATCH got %zu want %zu\n", name, got.size(),
                want.size());
    return;
  }
  double dot = 0, a2 = 0, b2 = 0, diff2 = 0, max_abs = 0, mean_abs = 0;
  std::size_t at = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double a = got[i], b = want[i], e = std::abs(a - b);
    dot += a * b;
    a2 += a * a;
    b2 += b * b;
    diff2 += e * e;
    mean_abs += e;
    if (e > max_abs) {
      max_abs = e;
      at = i;
    }
  }
  std::fprintf(stderr, 
      "%-10s n=%zu cosine %.6f max_abs %.5f (at %zu: got %.5f want %.5f) "
      "mean_abs %.6f rel_l2 %.5f ref_rms %.4f\n",
      name, got.size(), dot / std::sqrt(a2 * b2), max_abs, at, got[at],
      want[at], mean_abs / got.size(), std::sqrt(diff2 / b2),
      std::sqrt(b2 / got.size()));
}
}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  std::map<std::string, std::string> arg;
  for (int i = 1; i + 1 < argc; i += 2)
    arg[argv[i]] = argv[i + 1];
  try {
    const std::string dir = arg.at("--model");
    const std::string ref = arg.count("--reference") ? arg["--reference"] : "";
    const std::string clip = arg.count("--clip") ? arg["--clip"] : "10";
    const auto config =
        d::ParseConfig(v::ReadJson(std::filesystem::path(dir) / "config.json"));
    std::fprintf(stderr, "family %s, %zu layers x %zu wide, %zu heads\n",
                std::string(d::ModelName(config.family)).c_str(),
                config.audio.layers, config.audio.hidden, config.audio.heads);

    std::vector<float> pcm, sink;
    std::vector<std::size_t> shape;
    const std::string pcm_path =
        arg.count("--pcm") ? arg["--pcm"] : ref + "/clip" + clip + "_pcm.npy";
    if (!ReadNpy(pcm_path, pcm, shape))
      throw std::runtime_error("cannot read " + pcm_path);
    std::fprintf(stderr, "pcm %zu samples (%.2f s)\n", pcm.size(), pcm.size() / 16000.0);

    if (arg.count("--probe")) {
      float* probe = nullptr;
      std::uint32_t* flag = nullptr;
      hipMalloc(reinterpret_cast<void**>(&probe), 64 * sizeof(float));
      hipMalloc(reinterpret_cast<void**>(&flag), 4);
      hipMemset(probe, 0, 64 * sizeof(float));
      hipMemset(flag, 1, 4);
      {
        void* out = nullptr;
        hipMalloc(&out, 256);
        std::fprintf(stderr, "probe: launching vibevoice FloatToBfloat16\n");
        vh::FloatToBfloat16(probe, out, 64, nullptr);
        std::fprintf(stderr, "probe: vibevoice sync %d\n", static_cast<int>(hipDeviceSynchronize()));
      }
      std::fprintf(stderr, "probe: launching AllFinite\n");
      dh::LaunchAllFinite(probe, 64, flag, nullptr);
      std::fprintf(stderr, "probe: launched, sync %d\n", static_cast<int>(hipDeviceSynchronize()));
    }
    auto t0 = Clock::now();
    auto files = std::make_shared<v::ModelFiles>(
        dir, [](const gufo::json::Value&) {});
    auto weights = std::make_shared<vh::DeviceWeights>(files);
    dh::AudioEncoder encoder(weights, config);
    std::fprintf(stderr, "load %.1f s, resident %.2f GiB\n", Seconds(t0),
                weights->Bytes() / 1073741824.0);

    if (arg.count("--full"))
      encoder.SetFullAttention(arg["--full"] == "1");
    dh::AudioTrace trace;
    t0 = Clock::now();
    const float* out = encoder.Encode(pcm, {}, &trace);
    std::fprintf(stderr, "encode (first call, with trace) %.3f s, %zu tokens\n",
                Seconds(t0), encoder.tokens());
    (void)out;
    if (!ref.empty()) {
      std::vector<float> want;
      if (ReadNpy(ref + "/clip" + clip + "_mel.npy", want, shape))
        Compare("mel", trace.mel, want);
      if (ReadNpy(ref + "/clip" + clip + "_conv.npy", want, shape))
        Compare("conv", trace.convolution, want);
      if (ReadNpy(arg.count("--features")
                      ? arg["--features"]
                      : ref + "/clip" + clip + "_audio_features.npy",
                  want, shape)) {
        Compare("features", trace.projected, want);
        // Cosine by groups of 13 tokens (one 100-frame chunk each).
        const std::size_t width = config.audio.output;
        std::fprintf(stderr, "features cosine per 13-token chunk:");
        for (std::size_t at = 0; at * width < want.size(); at += 13) {
          double dot = 0, a2 = 0, b2 = 0;
          for (std::size_t i = at * width;
               i < std::min(want.size(), (at + 13) * width); ++i) {
            dot += double(trace.projected[i]) * want[i];
            a2 += double(trace.projected[i]) * trace.projected[i];
            b2 += double(want[i]) * want[i];
          }
          std::fprintf(stderr, " %.3f", dot / std::sqrt(a2 * b2));
        }
        std::fprintf(stderr, "\n");
      }
    }
    if (arg.count("--bench")) {
      const int n = std::stoi(arg["--bench"]);
      for (int i = 0; i < n; ++i) {
        t0 = Clock::now();
        encoder.Encode(pcm, {});
        std::fprintf(stderr, "encode %.3f s\n", Seconds(t0));
      }
    }
    if (arg.count("--minutes")) {
      const std::size_t target =
          static_cast<std::size_t>(std::stod(arg["--minutes"]) * 60 * 16000);
      std::vector<float> longer;
      while (longer.size() < target)
        longer.insert(longer.end(), pcm.begin(), pcm.end());
      longer.resize(target);
      for (int i = 0; i < 2; ++i) {
        t0 = Clock::now();
        encoder.Encode(longer, {});
        std::fprintf(stderr, "long %.1f min: %.3f s, %zu tokens\n", target / 960000.0,
                    Seconds(t0), encoder.tokens());
      }
      // The first 30 s of the long input must equal a short encode of them
      // wherever attention windows and mel context agree; report only.
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
