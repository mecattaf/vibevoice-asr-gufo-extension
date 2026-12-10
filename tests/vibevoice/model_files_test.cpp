#include "../../src/vibevoice/model_files.hpp"

#include <cassert>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace v = gufo::models::vibevoice;
namespace {
// A real minimal BF16 safetensors file, not a mock Find implementation.
void WriteTensorFile(const std::filesystem::path& path) {
  std::string header =
      "{\"model.weight\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":["
      "0,2]}}";
  while (header.size() % 8)
    header += ' ';
  std::ofstream file(path, std::ios::binary);
  const std::uint64_t size = header.size();
  for (int i = 0; i < 8; ++i)
    file.put(static_cast<char>(size >> (i * 8)));
  file << header;
  file.put('\x80');
  file.put('\x3f');
}
bool Rejected(const std::filesystem::path& directory) {
  try {
    v::ModelFiles files(directory);
  } catch (const std::exception&) {
    return true;
  }
  return false;
}
}  // namespace

// argv: the pinned checkpoint's config.json and generation_config.json.
int main(int argc, char** argv) {
  assert(argc == 3);
  auto pattern = (std::filesystem::temp_directory_path() /
                  "vibevoice-model-files-XXXXXX")
                     .string();
  const auto* name = ::mkdtemp(pattern.data());
  assert(name);
  const auto directory = std::filesystem::path(name);
  struct Cleanup {
    std::filesystem::path path;
    ~Cleanup() { std::filesystem::remove_all(path); }
  } cleanup{directory};
  std::filesystem::copy_file(argv[1], directory / "config.json");
  std::filesystem::copy_file(argv[2], directory / "generation_config.json");
  WriteTensorFile(directory / "model.safetensors");

  v::ModelFiles files(directory);
  assert(v::Probe(directory.string()));
  assert(files.TensorCount() == 1 && files.directory() == directory);
  assert(files.Contains("model.weight") && !files.Contains("other.weight"));
  const auto tensor = files.Find("model.weight");
  assert(tensor.shape == std::vector<std::uint64_t>{1});
  assert(tensor.dtype == gufo::safetensors::Dtype::kBF16);
  assert(tensor.bytes.size() == 2);
  assert(tensor.bytes[0] == std::byte{0x80} &&
         tensor.bytes[1] == std::byte{0x3f});
  bool missing = false;
  try {
    (void)files.Find("other.weight");
  } catch (const std::invalid_argument&) {
    missing = true;
  }
  assert(missing);

  // The generation config carries the EOS contract; without it the snapshot
  // is refused.
  std::filesystem::remove(directory / "generation_config.json");
  assert(Rejected(directory) && !v::Probe(directory.string()));
  std::filesystem::copy_file(argv[2], directory / "generation_config.json");
  // Another model's configuration is refused.
  {
    std::ofstream config(directory / "config.json", std::ios::trunc);
    config << "{\"model_type\":\"other\"}";
  }
  assert(Rejected(directory) && !v::Probe(directory.string()));
}
