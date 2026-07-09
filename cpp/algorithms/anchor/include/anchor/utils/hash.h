#pragma once

#include "anchor/core/types.h"
#include <bit>

namespace anchor {
namespace util {

inline u64 SplitMix64(u64 x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31U);
}

inline u64 HashPair(PairId p) noexcept {
  const u64 a = SplitMix64(static_cast<u64>(p.left) ^ 0x243f6a8885a308d3ULL);
  const u64 b = SplitMix64(static_cast<u64>(p.right) ^ 0x13198a2e03707344ULL);
  return SplitMix64(a ^ std::rotl(b, 17));
}

inline u64 UpdateChecksum(u64 checksum, PairId p) noexcept {
  return SplitMix64(checksum ^ HashPair(p));
}

}  // namespace util
}  // namespace anchor
