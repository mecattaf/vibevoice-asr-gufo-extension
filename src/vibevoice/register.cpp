#include <gufo/ext/registry.hpp>

// Extension entry. The providers register through their own entries in the HIP
// module target: vibevoice_asr_provider_register (src/vibevoice/provider.cpp)
// and the two dots ones (src/dots/provider.cpp).
void vibevoice_asr_register(gufo::ext::Registry&) {}
