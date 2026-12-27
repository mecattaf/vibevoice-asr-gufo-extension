#include <gufo/ext/generated/vibevoice_asr_constants.hpp>
#include <gufo/ext/registry.hpp>

#include "config.hpp"
#include "runner.hpp"

namespace {
namespace model = gufo::models::dots;
using model::Family;

std::unique_ptr<gufo::ext::AsrRunner> CreateMini(
    const gufo::ext::AsrRunnerOptions& options, std::string* error) {
  return model::CreateRunner(Family::kMini, options, error);
}
std::unique_ptr<gufo::ext::AsrRunner> CreateOmni(
    const gufo::ext::AsrRunnerOptions& options, std::string* error) {
  return model::CreateRunner(Family::kOmni, options, error);
}
bool ResolveMini(std::string_view directory, std::string* error) {
  return model::Resolve(Family::kMini, directory, error);
}
bool ResolveOmni(std::string_view directory, std::string* error) {
  return model::Resolve(Family::kOmni, directory, error);
}
}  // namespace

void dots_scribe_mini_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_vibevoice_asr::kProvider_dots_scribe_mini);
  registry.AddAsrProvider({.id = "dots-scribe-mini",
                           .probe = &model::ProbeMini,
                           .resolve = &ResolveMini,
                           .create_with_options = &CreateMini});
}

void dots_scribe_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_vibevoice_asr::kProvider_dots_scribe);
  registry.AddAsrProvider({.id = "dots-scribe",
                           .probe = &model::ProbeOmni,
                           .resolve = &ResolveOmni,
                           .create_with_options = &CreateOmni});
}
