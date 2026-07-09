#pragma once

#include "anchor/core/types.h"

#include <algorithm>
#include <vector>

namespace anchor {

namespace join {
struct JoinStats;
template <int Dim, class T>
class PlaneScanJoinStream;
enum class SideTieBreak;
struct PlaneScanOptions;
}  // namespace join

class IJoinEnumerator {
 public:
  virtual ~IJoinEnumerator() = default;
  virtual void Reset() = 0;
  virtual bool Next(PairId* out) = 0;
  virtual const join::JoinStats& Stats() const noexcept = 0;
};

namespace join {

struct JoinStats {
  u64 pairs_produced = 0;
  u64 predicate_checks = 0;
};

enum class SideTieBreak {
  RBeforeS = 0,
  SBeforeR = 1,
};

// Half-open plane-scan enumerator options.  END-before-START is enforced by
// the event ordering below, so boundary-touching boxes are not reported as
// overlaps.  The side tie-break is only a deterministic uniqueness convention
// for equal-left START events; it is compatible with, but not identical to,
// the recursive ANCHOR ownership decomposition.
struct PlaneScanOptions {
  int axis = 0;
  SideTieBreak side_order = SideTieBreak::RBeforeS;
};

template <int Dim, class T>
class PlaneScanJoinStream final {
 public:
  PlaneScanJoinStream(const Relation<Dim, T>& R,
                      const Relation<Dim, T>& S,
                      const PlaneScanOptions& opt)
      : R_(R), S_(S), opt_(opt) {
    BuildEvents();
    Reset();
  }

  void Reset() {
    cursor_ = 0;
    active_R_.clear();
    active_S_.clear();
    pending_.clear();
    pending_pos_ = 0;
    stats_ = JoinStats{};
  }

  bool Next(PairId* out) {
    ANCHOR_DASSERT(out != nullptr);
    while (true) {
      if (pending_pos_ < pending_.size()) {
        *out = pending_[pending_pos_++];
        ++stats_.pairs_produced;
        return true;
      }
      if (cursor_ >= events_.size()) return false;

      const Event ev = events_[cursor_++];
      Prune(ev.coord);
      pending_.clear();
      pending_pos_ = 0;

      if (ev.from_R) {
        const auto& box = R_.boxes[static_cast<usize>(ev.idx)];
        for (u32 sidx : active_S_) {
          ++stats_.predicate_checks;
          if (box.Intersects(S_.boxes[static_cast<usize>(sidx)])) {
            pending_.push_back(PairId{R_.GetId(static_cast<usize>(ev.idx)),
                                      S_.GetId(static_cast<usize>(sidx))});
          }
        }
        active_R_.push_back(ev.idx);
      } else {
        const auto& box = S_.boxes[static_cast<usize>(ev.idx)];
        for (u32 ridx : active_R_) {
          ++stats_.predicate_checks;
          if (R_.boxes[static_cast<usize>(ridx)].Intersects(box)) {
            pending_.push_back(PairId{R_.GetId(static_cast<usize>(ridx)),
                                      S_.GetId(static_cast<usize>(ev.idx))});
          }
        }
        active_S_.push_back(ev.idx);
      }
    }
  }

  const JoinStats& Stats() const noexcept { return stats_; }

 private:
  struct Event final {
    T coord{};
    u32 idx = 0;
    bool from_R = true;
  };

  void BuildEvents() {
    const int axis = NormalizeAxis(opt_.axis);
    events_.clear();
    events_.reserve(R_.boxes.size() + S_.boxes.size());

    for (usize i = 0; i < R_.boxes.size(); ++i) {
      if (R_.boxes[i].IsDegenerate()) continue;
      events_.push_back(Event{R_.boxes[i].lo.v[static_cast<usize>(axis)], static_cast<u32>(i), true});
    }
    for (usize i = 0; i < S_.boxes.size(); ++i) {
      if (S_.boxes[i].IsDegenerate()) continue;
      events_.push_back(Event{S_.boxes[i].lo.v[static_cast<usize>(axis)], static_cast<u32>(i), false});
    }

    std::stable_sort(events_.begin(), events_.end(), [&](const Event& a, const Event& b) {
      if (a.coord < b.coord) return true;
      if (b.coord < a.coord) return false;
      if (a.from_R != b.from_R) {
        if (opt_.side_order == SideTieBreak::RBeforeS) return a.from_R && !b.from_R;
        return !a.from_R && b.from_R;
      }
      return a.idx < b.idx;
    });
  }

  int NormalizeAxis(int axis) const noexcept {
    if (axis < 0) return 0;
    if (axis >= Dim) return Dim - 1;
    return axis;
  }

  void Prune(T coord) {
    const int axis = NormalizeAxis(opt_.axis);
    auto keep_active_R = [&](u32 ridx) {
      return R_.boxes[static_cast<usize>(ridx)].hi.v[static_cast<usize>(axis)] > coord;
    };
    auto keep_active_S = [&](u32 sidx) {
      return S_.boxes[static_cast<usize>(sidx)].hi.v[static_cast<usize>(axis)] > coord;
    };
    active_R_.erase(std::remove_if(active_R_.begin(), active_R_.end(),
                                   [&](u32 ridx) { return !keep_active_R(ridx); }),
                    active_R_.end());
    active_S_.erase(std::remove_if(active_S_.begin(), active_S_.end(),
                                   [&](u32 sidx) { return !keep_active_S(sidx); }),
                    active_S_.end());
  }

  const Relation<Dim, T>& R_;
  const Relation<Dim, T>& S_;
  PlaneScanOptions opt_{};
  std::vector<Event> events_{};
  usize cursor_ = 0;
  std::vector<u32> active_R_{};
  std::vector<u32> active_S_{};
  std::vector<PairId> pending_{};
  usize pending_pos_ = 0;
  JoinStats stats_{};
};

}  // namespace join

}  // namespace anchor
