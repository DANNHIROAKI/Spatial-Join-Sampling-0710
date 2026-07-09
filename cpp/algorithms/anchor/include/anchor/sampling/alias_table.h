#pragma once

#include "anchor/core/rng.h"
#include "anchor/core/types.h"

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

namespace anchor {
namespace sampling {

// API-compatible exact discrete sampler.
//
// Historical callers use the name `AliasTable`, but this implementation is not
// the classic floating-point alias method. It stores exact cumulative integer
// weights and samples via one unbiased integer draw plus `upper_bound`.
class AliasTable final {
 public:
  AliasTable() = default;

  void Clear() {
    prefix_.clear();
    total_ = 0;
  }

  bool Empty() const noexcept { return prefix_.empty(); }
  usize Size() const noexcept { return prefix_.size(); }
  u64 TotalWeight() const noexcept { return total_; }

  bool BuildFromU64(Span<const u64> weights, std::string* err = nullptr) {
    Clear();
    if (weights.empty()) {
      if (err) *err = "AliasTable::BuildFromU64: empty weights";
      return false;
    }

    prefix_.reserve(weights.size());
    u64 running = 0;
    bool any_positive = false;
    for (u64 w : weights) {
      if (w > 0) any_positive = true;
      if (!CheckedAddU64(running, w, &running)) {
        if (err) *err = "AliasTable::BuildFromU64: cumulative weight overflow";
        Clear();
        return false;
      }
      prefix_.push_back(running);
    }

    if (!any_positive) {
      if (err) *err = "AliasTable::BuildFromU64: all weights are zero";
      Clear();
      return false;
    }

    total_ = running;
    ANCHOR_DASSERT(total_ > 0);
    return true;
  }

  usize Sample(Rng* rng) const noexcept {
    ANCHOR_DASSERT(rng != nullptr);
    ANCHOR_DASSERT(total_ > 0);
    const u64 target = rng->UniformU64(total_);
    const auto it = std::upper_bound(prefix_.begin(), prefix_.end(), target);
    ANCHOR_DASSERT(it != prefix_.end());
    return static_cast<usize>(it - prefix_.begin());
  }

 private:
  std::vector<u64> prefix_{};
  u64 total_ = 0;
};

using ExactDiscretePrefixSampler = AliasTable;

}  // namespace sampling
}  // namespace anchor
