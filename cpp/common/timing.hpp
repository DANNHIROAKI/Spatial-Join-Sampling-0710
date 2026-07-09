#pragma once

#include <chrono>

namespace sjsx {

class Timer {
 public:
  using Clock = std::chrono::steady_clock;
  Timer() : t0_(Clock::now()) {}
  void Reset() { t0_ = Clock::now(); }
  double Seconds() const {
    return std::chrono::duration_cast<std::chrono::duration<double>>(Clock::now() - t0_).count();
  }
 private:
  Clock::time_point t0_;
};

}  // namespace sjsx
