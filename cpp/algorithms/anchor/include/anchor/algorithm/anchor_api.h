#pragma once

#include "anchor/core/rng.h"
#include "anchor/core/types.h"

#include <chrono>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>

namespace anchor {

class IJoinEnumerator;

class PhaseRecorder final {
 public:
  using Clock = std::chrono::steady_clock;

  class ScopedPhase final {
   public:
    ScopedPhase(PhaseRecorder* owner, std::string name)
        : owner_(owner), name_(std::move(name)), start_(Clock::now()) {}
    ScopedPhase(const ScopedPhase&) = delete;
    ScopedPhase& operator=(const ScopedPhase&) = delete;
    ScopedPhase(ScopedPhase&& other) noexcept
        : owner_(other.owner_), name_(std::move(other.name_)), start_(other.start_) {
      other.owner_ = nullptr;
    }
    ScopedPhase& operator=(ScopedPhase&& other) noexcept {
      if (this == &other) return *this;
      Finalize();
      owner_ = other.owner_;
      name_ = std::move(other.name_);
      start_ = other.start_;
      other.owner_ = nullptr;
      return *this;
    }
    ~ScopedPhase() { Finalize(); }

   private:
    void Finalize() {
      if (owner_ == nullptr) return;
      const auto end = Clock::now();
      owner_->Add(name_, std::chrono::duration_cast<std::chrono::nanoseconds>(end - start_).count());
      owner_ = nullptr;
    }

    PhaseRecorder* owner_ = nullptr;
    std::string name_;
    Clock::time_point start_{};
  };

  ScopedPhase Scoped(std::string name) { return ScopedPhase(this, std::move(name)); }

  void Clear() { phase_ns_.clear(); }

  void Add(const std::string& name, i64 ns) { phase_ns_[name] += ns; }

  const std::unordered_map<std::string, i64>& phase_ns() const noexcept { return phase_ns_; }

 private:
  std::unordered_map<std::string, i64> phase_ns_;
};

template <int Dim, class T>
class IAnchorSampler {
 public:
  using DatasetT = Dataset<Dim, T>;
  virtual ~IAnchorSampler() = default;

  virtual Method method() const noexcept = 0;
  virtual Variant variant() const noexcept = 0;
  virtual std::string_view Name() const noexcept = 0;

  virtual void Reset() = 0;
  virtual bool Build(const DatasetT& ds, const Config& cfg, PhaseRecorder* phases, std::string* err) = 0;
  virtual bool Count(const Config& cfg,
                     Rng* rng,
                     CountResult* out,
                     PhaseRecorder* phases,
                     std::string* err) = 0;
  virtual bool Sample(const Config& cfg,
                      Rng* rng,
                      SampleResult* out,
                      PhaseRecorder* phases,
                      std::string* err) = 0;
  virtual std::unique_ptr<IJoinEnumerator> Enumerate(const Config& cfg,
                                                     PhaseRecorder* phases,
                                                     std::string* err) = 0;
};

}  // namespace anchor

