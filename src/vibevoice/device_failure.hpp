#pragma once

#include <stdexcept>

namespace gufo::models::vibevoice {

// Only failed device operations and unsafe execution state require a reload.
// Bad input, caller callbacks and normal cancellation can also throw during
// decoding and must leave the next request usable.
struct DeviceFailure : std::runtime_error {
  using std::runtime_error::runtime_error;
};

template<class F>
auto DeviceStep(bool& quarantined, F step) {
  try {
    return step();
  } catch (const DeviceFailure&) {
    quarantined = true;
    throw;
  }
}
}  // namespace gufo::models::vibevoice
