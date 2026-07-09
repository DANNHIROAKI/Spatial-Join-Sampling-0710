#pragma once

#include "anchor/algorithm/anchor_api.h"
#include "anchor/join/event_scan_enumerator.h"
#include "anchor/sampling/exact_integer_alias.h"

#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace anchor {
namespace algorithm {

enum class AnchorFamily {
  Streaming = 0,
  Compiled = 1,
};

struct AnchorVariantSpec final {
  AnchorFamily family = AnchorFamily::Streaming;
  int dim = 2;
};

inline std::string AnchorFamilyName(AnchorFamily family) {
  switch (family) {
    case AnchorFamily::Streaming: return "streaming";
    case AnchorFamily::Compiled: return "compiled";
  }
  return "unknown";
}

namespace detail {

template <int Dim, class T>
class PlaneScanEnumerator final : public IJoinEnumerator {
 public:
  PlaneScanEnumerator(const Relation<Dim, T>* R, const Relation<Dim, T>* S, int axis = 0)
      : r_(R), s_(S) {
    join::PlaneScanOptions opt;
    opt.axis = axis;
    opt.side_order = join::SideTieBreak::RBeforeS;
    stream_ = std::make_unique<join::PlaneScanJoinStream<Dim, T>>(*r_, *s_, opt);
  }

  void Reset() override { stream_->Reset(); }
  bool Next(PairId* out) override { return stream_->Next(out); }
  const join::JoinStats& Stats() const noexcept override { return stream_->Stats(); }

 private:
  const Relation<Dim, T>* r_ = nullptr;
  const Relation<Dim, T>* s_ = nullptr;
  std::unique_ptr<join::PlaneScanJoinStream<Dim, T>> stream_;
};

template <int Dim>
struct AnchorBlockRefs final {
  std::vector<u32> r;
  std::vector<u32> s;
};

template <int Dim, class T>
inline bool RelationHasDegenerateBox(const Relation<Dim, T>& rel) {
  for (const auto& box : rel.boxes) {
    if (box.Degenerate()) return true;
  }
  return false;
}

template <int Dim, class T>
inline bool ValidateDatasetForU32RefsAndDetectDegenerate(const Dataset<Dim, T>& input,
                                                         bool* has_degenerate,
                                                         std::string* err,
                                                         const char* owner) {
  if (has_degenerate == nullptr) {
    if (err) *err = std::string(owner) + ": degenerate-output pointer is null";
    return false;
  }
  // This API intentionally accepts raw relations that may still contain empty
  // half-open boxes, because all algorithms are specified to discard such boxes
  // before preprocessing.  Validate only storage shape and finite endpoints
  // here; after filtering we call ValidateDatasetStorage, which enforces lo<hi.
  auto check_storage_and_finiteness = [&](const Relation<Dim, T>& rel, const char* name) -> bool {
    if (!rel.ids.empty() && rel.ids.size() != rel.boxes.size()) {
      if (err) *err = std::string(owner) + ": " + name + ": ids/boxes size mismatch";
      return false;
    }
    for (usize i = 0; i < rel.boxes.size(); ++i) {
      for (int k = 0; k < Dim; ++k) {
        const T lo = rel.boxes[i].lo.v[static_cast<usize>(k)];
        const T hi = rel.boxes[i].hi.v[static_cast<usize>(k)];
        if (!std::isfinite(static_cast<double>(lo)) || !std::isfinite(static_cast<double>(hi))) {
          if (err) *err = std::string(owner) + ": " + name + ": non-finite coordinate";
          return false;
        }
      }
    }
    return true;
  };
  if (!check_storage_and_finiteness(input.R, "R") || !check_storage_and_finiteness(input.S, "S")) return false;
  if (input.R.Size() > static_cast<usize>(std::numeric_limits<u32>::max()) ||
      input.S.Size() > static_cast<usize>(std::numeric_limits<u32>::max())) {
    if (err) *err = std::string(owner) + ": each relation must contain at most 2^32-1 boxes";
    return false;
  }
  *has_degenerate = RelationHasDegenerateBox(input.R) || RelationHasDegenerateBox(input.S);
  return true;
}

template <int Dim, class T>
class AnchorDatasetView final {
 public:
  using DatasetT = Dataset<Dim, T>;

  void Reset() {
    owned_ = DatasetT{};
    view_ = &owned_;
  }

  bool Build(const DatasetT& input, const char* owner, std::string* err) {
    Reset();
    bool has_degenerate = false;
    if (!ValidateDatasetForU32RefsAndDetectDegenerate(input, &has_degenerate, err, owner)) return false;

    owned_ = input;
    if (has_degenerate) {
      owned_.R.FilterDegenerate();
      owned_.S.FilterDegenerate();
    }
    if (!ValidateDatasetStorage(owned_, err)) return false;
    if (owned_.R.Size() > static_cast<usize>(std::numeric_limits<u32>::max()) ||
        owned_.S.Size() > static_cast<usize>(std::numeric_limits<u32>::max())) {
      if (err) *err = std::string(owner) + ": filtered relation is too large for u32 references";
      return false;
    }
    view_ = &owned_;
    return true;
  }

  const DatasetT& dataset() const noexcept { return *view_; }

 private:
  DatasetT owned_{};
  const DatasetT* view_ = &owned_;
};

template <int Dim, class T>
struct AnchorKeyCache final {
  std::array<std::vector<T>, Dim> r_lo;
  std::array<std::vector<T>, Dim> r_hi;
  std::array<std::vector<T>, Dim> s_lo;
  std::array<std::vector<T>, Dim> s_hi;

  void Clear() {
    for (int axis = 0; axis < Dim; ++axis) {
      r_lo[static_cast<usize>(axis)].clear();
      r_hi[static_cast<usize>(axis)].clear();
      s_lo[static_cast<usize>(axis)].clear();
      s_hi[static_cast<usize>(axis)].clear();
    }
  }

  bool Build(const Dataset<Dim, T>& ds, std::string* err = nullptr) {
    Clear();
    if (ds.R.Size() > static_cast<usize>(std::numeric_limits<u32>::max()) ||
        ds.S.Size() > static_cast<usize>(std::numeric_limits<u32>::max())) {
      if (err) *err = "AnchorKeyCache::Build: relation too large for u32 references";
      return false;
    }
    for (int axis = 0; axis < Dim; ++axis) {
      auto a = static_cast<usize>(axis);
      r_lo[a].resize(ds.R.Size());
      r_hi[a].resize(ds.R.Size());
      s_lo[a].resize(ds.S.Size());
      s_hi[a].resize(ds.S.Size());
      for (usize i = 0; i < ds.R.Size(); ++i) {
        r_lo[a][i] = ds.R.boxes[i].lo.v[a];
        r_hi[a][i] = ds.R.boxes[i].hi.v[a];
      }
      for (usize i = 0; i < ds.S.Size(); ++i) {
        s_lo[a][i] = ds.S.boxes[i].lo.v[a];
        s_hi[a][i] = ds.S.boxes[i].hi.v[a];
      }
    }
    return true;
  }

  T LoR(u32 ref, int axis) const noexcept { return r_lo[static_cast<usize>(axis)][static_cast<usize>(ref)]; }
  T HiR(u32 ref, int axis) const noexcept { return r_hi[static_cast<usize>(axis)][static_cast<usize>(ref)]; }
  T LoS(u32 ref, int axis) const noexcept { return s_lo[static_cast<usize>(axis)][static_cast<usize>(ref)]; }
  T HiS(u32 ref, int axis) const noexcept { return s_hi[static_cast<usize>(axis)][static_cast<usize>(ref)]; }

  T Lo(bool is_r, u32 ref, int axis) const noexcept { return is_r ? LoR(ref, axis) : LoS(ref, axis); }
  T Hi(bool is_r, u32 ref, int axis) const noexcept { return is_r ? HiR(ref, axis) : HiS(ref, axis); }
};

template <int Dim, class T>
struct SortedRefs final {
  std::vector<u32> refs;
  std::vector<T> lower;
};

template <int Dim, class T>
bool BuildSortedRefsByLower(const AnchorKeyCache<Dim, T>& keys,
                            const std::vector<u32>& input,
                            bool is_r,
                            int axis,
                            SortedRefs<Dim, T>* out,
                            const char* owner,
                            std::string* err) {
  if (out == nullptr) {
    if (err) *err = std::string(owner) + ": sorted-ref output is null";
    return false;
  }
  out->refs = input;
  std::sort(out->refs.begin(), out->refs.end(), [&](u32 a, u32 b) {
    const T la = keys.Lo(is_r, a, axis);
    const T lb = keys.Lo(is_r, b, axis);
    if (la < lb) return true;
    if (lb < la) return false;
    return a < b;
  });
  out->lower.resize(out->refs.size());
  for (usize i = 0; i < out->refs.size(); ++i) {
    out->lower[i] = keys.Lo(is_r, out->refs[i], axis);
  }
  return true;
}

template <class T>
u32 LowerBoundLower(const std::vector<T>& lower, T value) {
  return static_cast<u32>(std::lower_bound(lower.begin(), lower.end(), value) - lower.begin());
}

template <class T>
u32 UpperBoundLower(const std::vector<T>& lower, T value) {
  return static_cast<u32>(std::upper_bound(lower.begin(), lower.end(), value) - lower.begin());
}

struct CanonicalRecord final {
  u32 lo = 0;
  u32 hi = 0;
  u32 anchor = 0;
};

inline void EmitCanonicalSegmentsImpl(u32 qlo,
                                      u32 qhi,
                                      u32 node_lo,
                                      u32 node_hi,
                                      u32 anchor,
                                      std::vector<CanonicalRecord>* records) {
  if (qlo >= node_hi || qhi <= node_lo) return;
  if (qlo <= node_lo && node_hi <= qhi) {
    records->push_back(CanonicalRecord{node_lo, node_hi, anchor});
    return;
  }
  const u32 mid = node_lo + (node_hi - node_lo) / 2U;
  if (mid == node_lo || mid == node_hi) {
    records->push_back(CanonicalRecord{node_lo, node_hi, anchor});
    return;
  }
  EmitCanonicalSegmentsImpl(qlo, qhi, node_lo, mid, anchor, records);
  EmitCanonicalSegmentsImpl(qlo, qhi, mid, node_hi, anchor, records);
}

inline void EmitCanonicalSegments(u32 qlo,
                                  u32 qhi,
                                  u32 n,
                                  u32 anchor,
                                  std::vector<CanonicalRecord>* records) {
  if (qlo >= qhi || n == 0U) return;
  ANCHOR_DASSERT(qhi <= n);
  EmitCanonicalSegmentsImpl(qlo, qhi, 0U, n, anchor, records);
}

inline usize ReserveForCanonicalRecords(usize anchors, usize opposite) {
  usize depth = 1;
  usize n = opposite;
  while (n > 1U) {
    ++depth;
    n = (n + 1U) / 2U;
  }
  const usize per_anchor = 2U * depth + 1U;
  if (anchors > std::numeric_limits<usize>::max() / per_anchor) {
    return 16U * 1024U * 1024U;
  }
  const usize requested = anchors * per_anchor;
  // This is only a reserve hint.  Cap it so adversarial or very large inputs do
  // not allocate huge memory before actual canonical records are emitted.
  const usize soft_cap = 16U * 1024U * 1024U;
  return std::min(requested, soft_cap);
}

enum class AnchorDirection {
  AToB = 0,
  BToA = 1,
};

template <AnchorDirection Direction, int Dim, class T, class Visitor>
bool ForEachAnchoredChild(const AnchorKeyCache<Dim, T>& keys,
                          const AnchorBlockRefs<Dim>& block,
                          int axis,
                          Visitor&& visit,
                          const char* owner,
                          std::string* err) {
  const bool anchor_is_r = Direction == AnchorDirection::AToB;
  const bool opposite_is_r = !anchor_is_r;
  const std::vector<u32>& anchors = anchor_is_r ? block.r : block.s;
  const std::vector<u32>& opposite = opposite_is_r ? block.r : block.s;
  if (anchors.empty() || opposite.empty()) return true;

  SortedRefs<Dim, T> sorted_opposite;
  if (!BuildSortedRefsByLower(keys, opposite, opposite_is_r, axis, &sorted_opposite, owner, err)) return false;
  if (sorted_opposite.refs.size() > static_cast<usize>(std::numeric_limits<u32>::max())) {
    if (err) *err = std::string(owner) + ": canonical side too large for u32 offsets";
    return false;
  }
  const u32 n_opp = static_cast<u32>(sorted_opposite.refs.size());

  std::vector<CanonicalRecord> records;
  records.reserve(ReserveForCanonicalRecords(anchors.size(), sorted_opposite.refs.size()));
  for (u32 anchor_ref : anchors) {
    const T lo_key = keys.Lo(anchor_is_r, anchor_ref, axis);
    const T hi_key = keys.Hi(anchor_is_r, anchor_ref, axis);
    const u32 lo = anchor_is_r ? LowerBoundLower(sorted_opposite.lower, lo_key)
                               : UpperBoundLower(sorted_opposite.lower, lo_key);
    const u32 hi = LowerBoundLower(sorted_opposite.lower, hi_key);
    if (lo >= hi) continue;
    EmitCanonicalSegments(lo, hi, n_opp, anchor_ref, &records);
  }
  if (records.empty()) return true;

  std::sort(records.begin(), records.end(), [](const CanonicalRecord& a, const CanonicalRecord& b) {
    if (a.lo != b.lo) return a.lo < b.lo;
    if (a.hi != b.hi) return a.hi < b.hi;
    return a.anchor < b.anchor;
  });

  usize group_begin = 0U;
  while (group_begin < records.size()) {
    const u32 seg_lo = records[group_begin].lo;
    const u32 seg_hi = records[group_begin].hi;
    usize group_end = group_begin + 1U;
    while (group_end < records.size() &&
           records[group_end].lo == seg_lo &&
           records[group_end].hi == seg_hi) {
      ++group_end;
    }

    AnchorBlockRefs<Dim> child;
    const auto opp_begin = sorted_opposite.refs.begin() + static_cast<std::ptrdiff_t>(seg_lo);
    const auto opp_end = sorted_opposite.refs.begin() + static_cast<std::ptrdiff_t>(seg_hi);
    if (anchor_is_r) {
      child.r.reserve(group_end - group_begin);
      for (usize i = group_begin; i < group_end; ++i) child.r.push_back(records[i].anchor);
      child.s.assign(opp_begin, opp_end);
    } else {
      child.r.assign(opp_begin, opp_end);
      child.s.reserve(group_end - group_begin);
      for (usize i = group_begin; i < group_end; ++i) child.s.push_back(records[i].anchor);
    }

    if (!visit(child)) return false;
    group_begin = group_end;
  }
  return true;
}

template <int Dim, class T, class Visitor>
bool ForEachChild(const AnchorKeyCache<Dim, T>& keys,
                  const AnchorBlockRefs<Dim>& block,
                  int axis,
                  Visitor&& visit,
                  const char* owner,
                  std::string* err) {
  if (!ForEachAnchoredChild<AnchorDirection::AToB>(keys, block, axis, visit, owner, err)) return false;
  if (!ForEachAnchoredChild<AnchorDirection::BToA>(keys, block, axis, visit, owner, err)) return false;
  return true;
}

inline bool TryUsizeToU32(usize value, u32* out) noexcept {
  if (value > static_cast<usize>(std::numeric_limits<u32>::max())) return false;
  if (out != nullptr) *out = static_cast<u32>(value);
  return true;
}

struct TerminalAtom final {
  u32 anchor = 0;
  u32 opposite_begin = 0;
  u32 weight = 0;
  bool anchor_is_r = true;
};

template <int Dim, class T>
struct TerminalAtomCache final {
  std::vector<u32> r_pool;
  std::vector<u32> s_pool;
  std::vector<TerminalAtom> atoms;
  std::vector<u64> weights;
  sampling::ExactIntegerAlias index;
  u64 total = 0U;
  bool index_valid = false;

  void Clear() {
    r_pool.clear();
    s_pool.clear();
    atoms.clear();
    weights.clear();
    index.Clear();
    total = 0U;
    index_valid = false;
  }

  usize AtomCount() const noexcept { return atoms.size(); }

  bool AddAtom(u32 anchor,
               u32 opposite_begin,
               u32 weight,
               bool anchor_is_r,
               const char* owner,
               std::string* err) {
    if (weight == 0U) return true;
    u64 next_total = 0U;
    if (!CheckedAddU64(total, static_cast<u64>(weight), &next_total)) {
      if (err) *err = std::string(owner) + ": terminal-atom total overflow";
      return false;
    }
    atoms.push_back(TerminalAtom{anchor, opposite_begin, weight, anchor_is_r});
    weights.push_back(static_cast<u64>(weight));
    total = next_total;
    index_valid = false;
    return true;
  }

  bool BuildIndex(const char* owner, std::string* err) {
    index.Clear();
    index_valid = false;
    if (total == 0U) return true;
    if (weights.empty()) {
      if (err) *err = std::string(owner) + ": positive terminal total with no atoms";
      return false;
    }
    if (!index.BuildFromU64KnownTotal(Span<const u64>(weights.data(), weights.size()), total, err)) return false;
    index_valid = true;
    return true;
  }

  bool Draw(const Dataset<Dim, T>& ds, Rng* rng, PairId* out, const char* owner, std::string* err) const {
    if (rng == nullptr || out == nullptr) {
      if (err) *err = std::string(owner) + ": null rng/output in terminal draw";
      return false;
    }
    if (total == 0U || atoms.empty() || !index_valid) {
      if (err) *err = std::string(owner) + ": terminal draw requested from an empty or unindexed cache";
      return false;
    }
    const usize atom_idx = index.Sample(rng);
    const TerminalAtom& atom = atoms[atom_idx];
    const u32 offset = static_cast<u32>(rng->UniformU64(static_cast<u64>(atom.weight)));

    u32 r_ref = 0U;
    u32 s_ref = 0U;
    if (atom.anchor_is_r) {
      r_ref = atom.anchor;
      const usize pos = static_cast<usize>(atom.opposite_begin) + static_cast<usize>(offset);
      ANCHOR_DASSERT(pos < s_pool.size());
      s_ref = s_pool[pos];
    } else {
      const usize pos = static_cast<usize>(atom.opposite_begin) + static_cast<usize>(offset);
      ANCHOR_DASSERT(pos < r_pool.size());
      r_ref = r_pool[pos];
      s_ref = atom.anchor;
    }

    out->left = ds.R.GetId(static_cast<usize>(r_ref));
    out->right = ds.S.GetId(static_cast<usize>(s_ref));
    return true;
  }
};

template <int Dim, class T>
bool AppendTerminalAtoms(const Dataset<Dim, T>& ds,
                         const AnchorKeyCache<Dim, T>& keys,
                         const AnchorBlockRefs<Dim>& block,
                         TerminalAtomCache<Dim, T>* cache,
                         const char* owner,
                         std::string* err) {
  if (cache == nullptr) {
    if (err) *err = std::string(owner) + ": terminal cache is null";
    return false;
  }
  if (block.r.empty() || block.s.empty()) return true;

  constexpr int axis = Dim - 1;
  SortedRefs<Dim, T> r_sorted;
  SortedRefs<Dim, T> s_sorted;
  if (!BuildSortedRefsByLower(keys, block.r, true, axis, &r_sorted, owner, err)) return false;
  if (!BuildSortedRefsByLower(keys, block.s, false, axis, &s_sorted, owner, err)) return false;

  const usize r_base_usize = cache->r_pool.size();
  const usize s_base_usize = cache->s_pool.size();
  const usize atom_base = cache->atoms.size();
  const u64 total_base = cache->total;
  u32 r_base = 0U;
  u32 s_base = 0U;
  if (!TryUsizeToU32(r_base_usize, &r_base) || !TryUsizeToU32(s_base_usize, &s_base)) {
    if (err) *err = std::string(owner) + ": terminal pool exceeds u32 address space";
    return false;
  }

  cache->r_pool.insert(cache->r_pool.end(), r_sorted.refs.begin(), r_sorted.refs.end());
  cache->s_pool.insert(cache->s_pool.end(), s_sorted.refs.begin(), s_sorted.refs.end());

  auto rollback = [&]() {
    cache->r_pool.resize(r_base_usize);
    cache->s_pool.resize(s_base_usize);
    cache->atoms.resize(atom_base);
    cache->weights.resize(atom_base);
    cache->total = total_base;
    cache->index_valid = false;
  };

  for (u32 r_ref : r_sorted.refs) {
    const T lo = keys.LoR(r_ref, axis);
    const T hi = keys.HiR(r_ref, axis);
    const u32 begin = LowerBoundLower(s_sorted.lower, lo);
    const u32 end = LowerBoundLower(s_sorted.lower, hi);
    if (begin >= end) continue;
    const usize opp_begin_usize = static_cast<usize>(s_base) + static_cast<usize>(begin);
    u32 opp_begin = 0U;
    if (!TryUsizeToU32(opp_begin_usize, &opp_begin)) {
      rollback();
      if (err) *err = std::string(owner) + ": terminal S-pool offset exceeds u32 address space";
      return false;
    }
    const u32 weight = end - begin;
    if (!cache->AddAtom(r_ref, opp_begin, weight, true, owner, err)) {
      rollback();
      return false;
    }
  }

  for (u32 s_ref : s_sorted.refs) {
    const T lo = keys.LoS(s_ref, axis);
    const T hi = keys.HiS(s_ref, axis);
    const u32 begin = UpperBoundLower(r_sorted.lower, lo);
    const u32 end = LowerBoundLower(r_sorted.lower, hi);
    if (begin >= end) continue;
    const usize opp_begin_usize = static_cast<usize>(r_base) + static_cast<usize>(begin);
    u32 opp_begin = 0U;
    if (!TryUsizeToU32(opp_begin_usize, &opp_begin)) {
      rollback();
      if (err) *err = std::string(owner) + ": terminal R-pool offset exceeds u32 address space";
      return false;
    }
    const u32 weight = end - begin;
    if (!cache->AddAtom(s_ref, opp_begin, weight, false, owner, err)) {
      rollback();
      return false;
    }
  }

  if (cache->atoms.size() == atom_base) {
    rollback();
  }
  (void)ds;
  return true;
}

template <int Dim, class T>
bool CountTerminalAtoms(const AnchorKeyCache<Dim, T>& keys,
                        const AnchorBlockRefs<Dim>& block,
                        u64* out,
                        const char* owner,
                        std::string* err) {
  if (out == nullptr) {
    if (err) *err = std::string(owner) + ": terminal count output is null";
    return false;
  }
  *out = 0U;
  if (block.r.empty() || block.s.empty()) return true;

  constexpr int axis = Dim - 1;
  SortedRefs<Dim, T> r_sorted;
  SortedRefs<Dim, T> s_sorted;
  if (!BuildSortedRefsByLower(keys, block.r, true, axis, &r_sorted, owner, err)) return false;
  if (!BuildSortedRefsByLower(keys, block.s, false, axis, &s_sorted, owner, err)) return false;

  u64 total = 0U;
  for (u32 r_ref : r_sorted.refs) {
    const T lo = keys.LoR(r_ref, axis);
    const T hi = keys.HiR(r_ref, axis);
    const u32 begin = LowerBoundLower(s_sorted.lower, lo);
    const u32 end = LowerBoundLower(s_sorted.lower, hi);
    if (begin < end) {
      if (!CheckedAddU64(total, static_cast<u64>(end - begin), &total)) {
        if (err) *err = std::string(owner) + ": terminal count overflow";
        return false;
      }
    }
  }
  for (u32 s_ref : s_sorted.refs) {
    const T lo = keys.LoS(s_ref, axis);
    const T hi = keys.HiS(s_ref, axis);
    const u32 begin = UpperBoundLower(r_sorted.lower, lo);
    const u32 end = LowerBoundLower(r_sorted.lower, hi);
    if (begin < end) {
      if (!CheckedAddU64(total, static_cast<u64>(end - begin), &total)) {
        if (err) *err = std::string(owner) + ": terminal count overflow";
        return false;
      }
    }
  }
  *out = total;
  return true;
}

template <int Dim, class T>
bool CountSuffix(const AnchorKeyCache<Dim, T>& keys,
                 const AnchorBlockRefs<Dim>& block,
                 int axis,
                 u64* out,
                 const char* owner,
                 std::string* err) {
  if (out == nullptr) {
    if (err) *err = std::string(owner) + ": suffix count output is null";
    return false;
  }
  *out = 0U;
  if (block.r.empty() || block.s.empty()) return true;
  if (axis >= Dim - 1) return CountTerminalAtoms(keys, block, out, owner, err);

  u64 total = 0U;
  bool ok = ForEachChild<Dim, T>(keys, block, axis, [&](const AnchorBlockRefs<Dim>& child) {
    u64 child_weight = 0U;
    if (!CountSuffix(keys, child, axis + 1, &child_weight, owner, err)) return false;
    if (!CheckedAddU64(total, child_weight, &total)) {
      if (err) *err = std::string(owner) + ": suffix count overflow";
      return false;
    }
    return true;
  }, owner, err);
  if (!ok) return false;
  *out = total;
  return true;
}

template <int Dim, class T>
bool CompileSuffix(const Dataset<Dim, T>& ds,
                   const AnchorKeyCache<Dim, T>& keys,
                   const AnchorBlockRefs<Dim>& block,
                   int axis,
                   TerminalAtomCache<Dim, T>* cache,
                   const char* owner,
                   std::string* err) {
  if (cache == nullptr) {
    if (err) *err = std::string(owner) + ": compiled cache is null";
    return false;
  }
  if (block.r.empty() || block.s.empty()) return true;
  if (axis >= Dim - 1) return AppendTerminalAtoms(ds, keys, block, cache, owner, err);

  return ForEachChild<Dim, T>(keys, block, axis, [&](const AnchorBlockRefs<Dim>& child) {
    return CompileSuffix(ds, keys, child, axis + 1, cache, owner, err);
  }, owner, err);
}

inline bool DrawQuotasFromWeights(Span<const u64> weights,
                                  u64 draws,
                                  Rng* rng,
                                  std::vector<u64>* quotas,
                                  const char* owner,
                                  std::string* err) {
  if (quotas == nullptr || rng == nullptr) {
    if (err) *err = std::string(owner) + ": null rng/quotas in quota draw";
    return false;
  }
  quotas->assign(weights.size(), 0U);
  if (draws == 0U) return true;
  sampling::ExactIntegerAlias index;
  if (!index.BuildFromU64(weights, err)) return false;
  for (u64 i = 0; i < draws; ++i) {
    const usize chosen = index.Sample(rng);
    ++(*quotas)[chosen];
  }
  return true;
}

template <class PairVector>
void ShuffleLocalSamples(PairVector* out, usize begin, Rng* rng) {
  ANCHOR_DASSERT(out != nullptr);
  ANCHOR_DASSERT(rng != nullptr);
  if (out->size() <= begin + 1U) return;
  for (usize i = out->size() - 1U; i > begin; --i) {
    const usize j = begin + static_cast<usize>(rng->UniformU64(static_cast<u64>(i - begin + 1U)));
    std::swap((*out)[i], (*out)[j]);
  }
}

template <int Dim, class T>
bool AppendStreamingSamples(const Dataset<Dim, T>& ds,
                            const AnchorKeyCache<Dim, T>& keys,
                            const AnchorBlockRefs<Dim>& block,
                            int axis,
                            u64 h,
                            Rng* rng,
                            std::vector<PairId>* out,
                            const char* owner,
                            std::string* err) {
  if (h == 0U) return true;
  if (rng == nullptr || out == nullptr) {
    if (err) *err = std::string(owner) + ": null rng/output in streaming sample";
    return false;
  }
  if (h > static_cast<u64>(std::numeric_limits<usize>::max())) {
    if (err) *err = std::string(owner) + ": local sample quota exceeds addressable output size";
    return false;
  }
  if (block.r.empty() || block.s.empty()) {
    if (err) *err = std::string(owner) + ": positive quota assigned to an empty suffix instance";
    return false;
  }

  const usize start = out->size();
  if (axis >= Dim - 1) {
    TerminalAtomCache<Dim, T> terminal_cache;
    if (!AppendTerminalAtoms(ds, keys, block, &terminal_cache, owner, err)) return false;
    if (terminal_cache.total == 0U) {
      if (err) *err = std::string(owner) + ": positive quota assigned to a zero terminal suffix";
      return false;
    }
    if (!terminal_cache.BuildIndex(owner, err)) return false;
    out->reserve(out->size() + static_cast<usize>(h));
    for (u64 i = 0; i < h; ++i) {
      PairId pair;
      if (!terminal_cache.Draw(ds, rng, &pair, owner, err)) return false;
      out->push_back(pair);
    }
    return true;
  }

  std::vector<AnchorBlockRefs<Dim>> positive_children;
  std::vector<u64> weights;
  u64 total = 0U;
  bool ok = ForEachChild<Dim, T>(keys, block, axis, [&](const AnchorBlockRefs<Dim>& child) {
    u64 child_weight = 0U;
    if (!CountSuffix(keys, child, axis + 1, &child_weight, owner, err)) return false;
    if (child_weight == 0U) return true;
    u64 next_total = 0U;
    if (!CheckedAddU64(total, child_weight, &next_total)) {
      if (err) *err = std::string(owner) + ": streaming node-weight overflow";
      return false;
    }
    total = next_total;
    positive_children.push_back(child);
    weights.push_back(child_weight);
    return true;
  }, owner, err);
  if (!ok) return false;
  if (total == 0U || positive_children.empty()) {
    if (err) *err = std::string(owner) + ": positive quota assigned to a zero suffix instance";
    return false;
  }

  std::vector<u64> quotas;
  if (!DrawQuotasFromWeights(Span<const u64>(weights.data(), weights.size()), h, rng, &quotas, owner, err)) return false;
  for (usize idx = 0; idx < positive_children.size(); ++idx) {
    const u64 q = quotas[idx];
    if (q == 0U) continue;
    if (!AppendStreamingSamples(ds, keys, positive_children[idx], axis + 1, q, rng, out, owner, err)) return false;
  }
  if (out->size() - start != static_cast<usize>(h)) {
    if (err) *err = std::string(owner) + ": streaming quota/sample size mismatch";
    return false;
  }
  ShuffleLocalSamples(out, start, rng);
  return true;
}

template <int Dim, class T>
AnchorBlockRefs<Dim> MakeRootBlock(const Dataset<Dim, T>& ds) {
  AnchorBlockRefs<Dim> root;
  root.r.resize(ds.R.Size());
  root.s.resize(ds.S.Size());
  std::iota(root.r.begin(), root.r.end(), 0U);
  std::iota(root.s.begin(), root.s.end(), 0U);
  return root;
}

template <int Dim>
inline std::string StreamingVariantName() {
  (void)Dim;
  return "ANCHOR-Streaming";
}

template <int Dim>
inline std::string CompiledVariantName() {
  (void)Dim;
  return "ANCHOR-Compiled";
}

}  // namespace detail

template <int Dim, class T = Scalar>
class AnchorStreamingSampler final : public IAnchorSampler<Dim, T> {
 public:
  static_assert(Dim >= 1 && Dim <= 5, "AnchorStreamingSampler supports Dim in {1,2,3,4,5}");
  using DatasetT = Dataset<Dim, T>;

  AnchorStreamingSampler() : name_(detail::StreamingVariantName<Dim>()) {}

  Method method() const noexcept override { return Method::ANCHOR; }
  Variant variant() const noexcept override { return Variant::Sampling; }
  std::string_view Name() const noexcept override { return name_; }

  void Reset() override {
    dataset_.Reset();
    keys_.Clear();
    built_ = false;
    count_valid_ = false;
    W_ = 0U;
  }

  bool Build(const DatasetT& ds, const Config& cfg, PhaseRecorder* phases, std::string* err) override {
    (void)cfg;
    if (err) err->clear();
    Reset();
    {
      auto scoped = phases ? phases->Scoped("build_sanitize_input") : PhaseRecorder::ScopedPhase(nullptr, "");
      if (!dataset_.Build(ds, name_.c_str(), err)) return false;
    }
    {
      auto scoped = phases ? phases->Scoped("build_key_cache") : PhaseRecorder::ScopedPhase(nullptr, "");
      if (!keys_.Build(dataset_.dataset(), err)) return false;
    }
    built_ = true;
    return true;
  }

  bool Count(const Config& cfg,
             Rng* rng,
             CountResult* out,
             PhaseRecorder* phases,
             std::string* err) override {
    (void)cfg;
    (void)rng;
    auto scoped = phases ? phases->Scoped("phase1_count") : PhaseRecorder::ScopedPhase(nullptr, "");
    if (err) err->clear();
    if (!built_) {
      if (err) *err = name_ + "::Count: call Build() first";
      return false;
    }
    if (out == nullptr) {
      if (err) *err = name_ + "::Count: out is null";
      return false;
    }
    const DatasetT& ds = dataset_.dataset();
    auto root = detail::MakeRootBlock(ds);
    if (!detail::CountSuffix(keys_, root, 0, &W_, name_.c_str(), err)) return false;
    count_valid_ = true;
    *out = MakeExactCount(W_);
    return true;
  }

  bool Sample(const Config& cfg,
              Rng* rng,
              SampleResult* out,
              PhaseRecorder* phases,
              std::string* err) override {
    auto scoped = phases ? phases->Scoped("phase2_sample") : PhaseRecorder::ScopedPhase(nullptr, "");
    if (err) err->clear();
    if (!built_) {
      if (err) *err = name_ + "::Sample: call Build() first";
      return false;
    }
    if (rng == nullptr || out == nullptr) {
      if (err) *err = name_ + "::Sample: null rng/out";
      return false;
    }
    out->Clear();
    out->samples.with_replacement = true;
    out->samples.weighted = false;
    const u64 h = cfg.run.t;
    if (h == 0U) return true;
    if (h > static_cast<u64>(std::numeric_limits<usize>::max())) {
      if (err) *err = name_ + "::Sample: requested sample count exceeds addressable output size";
      return false;
    }
    if (!count_valid_) {
      CountResult cr;
      if (!Count(cfg, nullptr, &cr, phases, err)) return false;
    }
    if (W_ == 0U) {
      out->status = SampleStatus::EmptyInstance;
      return true;
    }
    out->status = SampleStatus::Ok;
    const DatasetT& ds = dataset_.dataset();
    auto root = detail::MakeRootBlock(ds);
    out->samples.pairs.reserve(static_cast<usize>(h));
    if (!detail::AppendStreamingSamples(ds, keys_, root, 0, h, rng, &out->samples.pairs, name_.c_str(), err)) return false;
    if (out->samples.pairs.size() != static_cast<usize>(h)) {
      if (err) *err = name_ + "::Sample: output size mismatch";
      return false;
    }
    return true;
  }

  std::unique_ptr<IJoinEnumerator> Enumerate(const Config& cfg,
                                             PhaseRecorder* phases,
                                             std::string* err) override {
    (void)cfg;
    (void)phases;
    if (!built_) {
      if (err) *err = name_ + "::Enumerate: call Build() first";
      return nullptr;
    }
    const DatasetT& ds = dataset_.dataset();
    return std::make_unique<detail::PlaneScanEnumerator<Dim, T>>(&ds.R, &ds.S, 0);
  }

  std::string DebugImplementation() const { return "ANCHOR-Streaming"; }

 private:
  detail::AnchorDatasetView<Dim, T> dataset_{};
  detail::AnchorKeyCache<Dim, T> keys_{};
  bool built_ = false;
  bool count_valid_ = false;
  u64 W_ = 0U;
  std::string name_;
};

template <int Dim, class T = Scalar>
class AnchorCompiledSampler final : public IAnchorSampler<Dim, T> {
 public:
  static_assert(Dim >= 1 && Dim <= 5, "AnchorCompiledSampler supports Dim in {1,2,3,4,5}");
  using DatasetT = Dataset<Dim, T>;

  AnchorCompiledSampler() : name_(detail::CompiledVariantName<Dim>()) {}

  Method method() const noexcept override { return Method::ANCHOR; }
  Variant variant() const noexcept override { return Variant::Sampling; }
  std::string_view Name() const noexcept override { return name_; }

  void Reset() override {
    dataset_.Reset();
    keys_.Clear();
    compiled_.Clear();
    built_ = false;
    count_valid_ = false;
    W_ = 0U;
  }

  bool Build(const DatasetT& ds, const Config& cfg, PhaseRecorder* phases, std::string* err) override {
    (void)cfg;
    if (err) err->clear();
    Reset();
    {
      auto scoped = phases ? phases->Scoped("build_sanitize_input") : PhaseRecorder::ScopedPhase(nullptr, "");
      if (!dataset_.Build(ds, name_.c_str(), err)) return false;
    }
    {
      auto scoped = phases ? phases->Scoped("build_key_cache") : PhaseRecorder::ScopedPhase(nullptr, "");
      if (!keys_.Build(dataset_.dataset(), err)) return false;
    }
    built_ = true;
    return true;
  }

  bool Count(const Config& cfg,
             Rng* rng,
             CountResult* out,
             PhaseRecorder* phases,
             std::string* err) override {
    (void)cfg;
    (void)rng;
    auto scoped = phases ? phases->Scoped("phase1_count") : PhaseRecorder::ScopedPhase(nullptr, "");
    if (err) err->clear();
    if (!built_) {
      if (err) *err = name_ + "::Count: call Build() first";
      return false;
    }
    if (out == nullptr) {
      if (err) *err = name_ + "::Count: out is null";
      return false;
    }
    compiled_.Clear();
    const DatasetT& ds = dataset_.dataset();
    auto root = detail::MakeRootBlock(ds);
    if (!detail::CompileSuffix(ds, keys_, root, 0, &compiled_, name_.c_str(), err)) return false;
    if (!compiled_.BuildIndex(name_.c_str(), err)) return false;
    W_ = compiled_.total;
    count_valid_ = true;
    *out = MakeExactCount(W_);
    return true;
  }

  bool Sample(const Config& cfg,
              Rng* rng,
              SampleResult* out,
              PhaseRecorder* phases,
              std::string* err) override {
    auto scoped = phases ? phases->Scoped("phase2_sample") : PhaseRecorder::ScopedPhase(nullptr, "");
    if (err) err->clear();
    if (!built_) {
      if (err) *err = name_ + "::Sample: call Build() first";
      return false;
    }
    if (rng == nullptr || out == nullptr) {
      if (err) *err = name_ + "::Sample: null rng/out";
      return false;
    }
    out->Clear();
    out->samples.with_replacement = true;
    out->samples.weighted = false;
    const u64 h = cfg.run.t;
    if (h == 0U) return true;
    if (h > static_cast<u64>(std::numeric_limits<usize>::max())) {
      if (err) *err = name_ + "::Sample: requested sample count exceeds addressable output size";
      return false;
    }
    if (!count_valid_) {
      CountResult cr;
      if (!Count(cfg, nullptr, &cr, phases, err)) return false;
    }
    if (W_ == 0U) {
      out->status = SampleStatus::EmptyInstance;
      return true;
    }
    out->status = SampleStatus::Ok;
    const DatasetT& ds = dataset_.dataset();
    out->samples.pairs.resize(static_cast<usize>(h));
    for (u64 i = 0; i < h; ++i) {
      if (!compiled_.Draw(ds, rng, &out->samples.pairs[static_cast<usize>(i)], name_.c_str(), err)) return false;
    }
    return true;
  }

  std::unique_ptr<IJoinEnumerator> Enumerate(const Config& cfg,
                                             PhaseRecorder* phases,
                                             std::string* err) override {
    (void)cfg;
    (void)phases;
    if (!built_) {
      if (err) *err = name_ + "::Enumerate: call Build() first";
      return nullptr;
    }
    const DatasetT& ds = dataset_.dataset();
    return std::make_unique<detail::PlaneScanEnumerator<Dim, T>>(&ds.R, &ds.S, 0);
  }

  std::string DebugImplementation() const { return "ANCHOR-Compiled"; }
  u64 TerminalAtomCount() const noexcept { return static_cast<u64>(compiled_.AtomCount()); }

 private:
  detail::AnchorDatasetView<Dim, T> dataset_{};
  detail::AnchorKeyCache<Dim, T> keys_{};
  detail::TerminalAtomCache<Dim, T> compiled_{};
  bool built_ = false;
  bool count_valid_ = false;
  u64 W_ = 0U;
  std::string name_;
};

template <int Dim, class T = Scalar>
std::unique_ptr<IAnchorSampler<Dim, T>> MakeAnchorSamplerForVariant(const AnchorVariantSpec& spec,
                                                                    std::string* err = nullptr) {
  if (spec.dim != Dim) {
    if (err) *err = "variant dimension does not match factory template dimension";
    return nullptr;
  }
  switch (spec.family) {
    case AnchorFamily::Streaming:
      return std::make_unique<AnchorStreamingSampler<Dim, T>>();
    case AnchorFamily::Compiled:
      return std::make_unique<AnchorCompiledSampler<Dim, T>>();
  }
  if (err) *err = "unsupported ANCHOR family";
  return nullptr;
}

}  // namespace algorithm
}  // namespace anchor
