#pragma once

#include <bit>
#include <cstdint>
#include <string>
#include <sstream>
#include <iomanip>

namespace sjsx {

inline std::uint64_t SplitMix64(std::uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31U);
}

inline std::uint64_t HashPair64(std::uint64_t left, std::uint64_t right) noexcept {
  const std::uint64_t a = SplitMix64(left ^ 0x243f6a8885a308d3ULL);
  const std::uint64_t b = SplitMix64(right ^ 0x13198a2e03707344ULL);
  return SplitMix64(a ^ std::rotl(b, 17));
}

inline std::uint64_t UpdateChecksum(std::uint64_t checksum, std::uint64_t left, std::uint64_t right) noexcept {
  return SplitMix64(checksum ^ HashPair64(left, right));
}

inline std::string Hex64(std::uint64_t x) {
  std::ostringstream oss;
  oss << "0x" << std::hex << std::setfill('0') << std::setw(16) << x;
  return oss.str();
}

}  // namespace sjsx
