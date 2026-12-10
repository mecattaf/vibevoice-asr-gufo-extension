#include <gufo/ext/registry.hpp>

// Extension entry. The one provider registers through its own entry,
// vibevoice_asr_provider_register, in the HIP module target.
void vibevoice_asr_register(gufo::ext::Registry&) {}
