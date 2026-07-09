#pragma once

#include "anchor/core/rng.h"
#include "anchor/core/types.h"

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

namespace anchor {
namespace sampling {

// Exact discrete sampler for positive integer weights.  The implementation uses
// an integer alias table when unsigned __int128 is available and falls back to
// exact prefix sampling otherwise.  No floating-point probabilities are used.
class ExactIntegerAlias final {
 public:
  ExactIntegerAlias() = default;

  void Clear() {
    cut_.clear();
    alias_.clear();
    prefix_fallback_.clear();
    total_ = 0;
    use_prefix_fallback_ = false;
  }

  bool Empty() const noexcept { return Size() == 0U; }
  usize Size() const noexcept { return use_prefix_fallback_ ? prefix_fallback_.size() : cut_.size(); }
  u64 TotalWeight() const noexcept { return total_; }

  bool BuildFromU64(Span<const u64> weights, std::string* err = nullptr) {
    u64 sum = 0U;
    bool any_positive = false;
    for (u64 w : weights) {
      any_positive = any_positive || (w > 0U);
      if (!CheckedAddU64(sum, w, &sum)) {
        if (err) *err = "ExactIntegerAlias::BuildFromU64: cumulative weight overflow";
        Clear();
        return false;
      }
    }
    if (!any_positive) {
      if (err) *err = "ExactIntegerAlias::BuildFromU64: all weights are zero";
      return false;
    }
    return BuildFromU64KnownTotal(weights, sum, err);
  }

  bool BuildFromU64KnownTotal(Span<const u64> weights, u64 known_total, std::string* err = nullptr) {
    Clear();
    if (weights.empty()) {
      if (err) *err = "ExactIntegerAlias::BuildFromU64KnownTotal: empty weights";
      return false;
    }
    if (known_total == 0U) {
      if (err) *err = "ExactIntegerAlias::BuildFromU64KnownTotal: total weight is zero";
      return false;
    }
    u64 checked_total = 0U;
    bool any_positive = false;
    for (u64 w : weights) {
      any_positive = any_positive || (w > 0U);
      if (!CheckedAddU64(checked_total, w, &checked_total)) {
        if (err) *err = "ExactIntegerAlias::BuildFromU64KnownTotal: cumulative weight overflow";
        Clear();
        return false;
      }
    }
    if (!any_positive) {
      if (err) *err = "ExactIntegerAlias::BuildFromU64KnownTotal: all weights are zero";
      Clear();
      return false;
    }
    if (checked_total != known_total) {
      if (err) *err = "ExactIntegerAlias::BuildFromU64KnownTotal: known_total does not match sum(weights)";
      Clear();
      return false;
    }

    total_ = known_total;

#if defined(__SIZEOF_INT128__)
    use_prefix_fallback_ = false;
    if (weights.size() > static_cast<usize>(std::numeric_limits<u32>::max())) {
      if (err) *err = "ExactIntegerAlias::BuildFromU64KnownTotal: too many weights for u32 alias table";
      Clear();
      return false;
    }

    cut_.resize(weights.size());
    alias_.resize(weights.size());

    // GCC/Clang expose 128-bit integers as a well-supported extension; use a
    // narrow diagnostic scope so WARNINGS=ON builds remain useful elsewhere.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpedantic"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#endif
    using Wide = unsigned __int128;
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
    const Wide column_mass = static_cast<Wide>(total_);
    const Wide n = static_cast<Wide>(weights.size());

    std::vector<Wide> scaled(weights.size(), 0);
    std::vector<u32> small;
    std::vector<u32> large;
    small.reserve(weights.size());
    large.reserve(weights.size());

    for (usize i = 0; i < weights.size(); ++i) {
      scaled[i] = static_cast<Wide>(weights[i]) * n;
      if (scaled[i] < column_mass) {
        small.push_back(static_cast<u32>(i));
      } else {
        large.push_back(static_cast<u32>(i));
      }
    }

    while (!small.empty() && !large.empty()) {
      const u32 s32 = small.back();
      small.pop_back();
      const u32 l32 = large.back();
      large.pop_back();
      const usize s = static_cast<usize>(s32);
      const usize l = static_cast<usize>(l32);

      cut_[s] = static_cast<u64>(scaled[s]);
      alias_[s] = l32;

      scaled[l] = scaled[l] + scaled[s] - column_mass;
      if (scaled[l] < column_mass) {
        small.push_back(l32);
      } else {
        large.push_back(l32);
      }
    }

    for (u32 i32 : small) {
      const usize i = static_cast<usize>(i32);
      cut_[i] = total_;
      alias_[i] = i32;
    }
    for (u32 i32 : large) {
      const usize i = static_cast<usize>(i32);
      cut_[i] = total_;
      alias_[i] = i32;
    }
#else
    use_prefix_fallback_ = true;
    prefix_fallback_.reserve(weights.size());
    u64 running = 0U;
    for (u64 w : weights) {
      CheckedAddU64(running, w, &running);
      prefix_fallback_.push_back(running);
    }
#endif

    return true;
  }

  usize Sample(Rng* rng) const noexcept {
    ANCHOR_DASSERT(rng != nullptr);
    ANCHOR_DASSERT(total_ > 0U);
    ANCHOR_DASSERT(Size() > 0U);

    if (use_prefix_fallback_) {
      const u64 target = rng->UniformU64(total_);
      const auto it = std::upper_bound(prefix_fallback_.begin(), prefix_fallback_.end(), target);
      ANCHOR_DASSERT(it != prefix_fallback_.end());
      return static_cast<usize>(it - prefix_fallback_.begin());
    }

    if (cut_.size() == 1U) return 0U;
    const usize column = static_cast<usize>(rng->UniformU64(static_cast<u64>(cut_.size())));
    const u64 ticket = rng->UniformU64(total_);
    return (ticket < cut_[column]) ? column : static_cast<usize>(alias_[column]);
  }

 private:
  std::vector<u64> cut_;
  std::vector<u32> alias_;
  std::vector<u64> prefix_fallback_;
  u64 total_ = 0U;
  bool use_prefix_fallback_ = false;
};

}  // namespace sampling
}  // namespace anchor
