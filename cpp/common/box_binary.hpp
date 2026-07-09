#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <fstream>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace sjsx {

static_assert(std::endian::native == std::endian::little,
              ".anchorbox C++ readers currently support little-endian hosts only");

inline constexpr std::array<char, 8> kDatasetMagic = {'A','N','C','H','O','R','1',0};

struct DatasetHeader {
  std::array<char, 8> magic{};
  std::uint32_t dim = 0;
  std::uint64_t nR = 0;
  std::uint64_t nS = 0;
};

inline std::uint64_t ExpectedDatasetFileSizeBytes(std::uint32_t dim, std::uint64_t nR, std::uint64_t nS) {
  constexpr std::uint64_t kHeaderBytes = 28ULL;
  if (dim == 0U) throw std::runtime_error("dataset dimension must be positive");
  if (std::numeric_limits<std::uint64_t>::max() - nR < nS) {
    throw std::runtime_error("dataset box-count overflow");
  }
  const std::uint64_t total_boxes = nR + nS;
  const std::uint64_t scalars_per_box = 2ULL * static_cast<std::uint64_t>(dim);
  if (total_boxes > std::numeric_limits<std::uint64_t>::max() / scalars_per_box) {
    throw std::runtime_error("dataset scalar-count overflow");
  }
  const std::uint64_t total_scalars = total_boxes * scalars_per_box;
  if (total_scalars > (std::numeric_limits<std::uint64_t>::max() - kHeaderBytes) / sizeof(float)) {
    throw std::runtime_error("dataset byte-count overflow");
  }
  return kHeaderBytes + total_scalars * static_cast<std::uint64_t>(sizeof(float));
}

inline void ValidateDatasetFileSizeExact(const std::string& path, std::uint32_t dim, std::uint64_t nR, std::uint64_t nS) {
  const std::uint64_t expected = ExpectedDatasetFileSizeBytes(dim, nR, nS);
  const std::uint64_t actual = static_cast<std::uint64_t>(std::filesystem::file_size(path));
  if (actual != expected) {
    throw std::runtime_error("dataset file size mismatch for " + path + ": expected " + std::to_string(expected) +
                             " bytes, got " + std::to_string(actual) +
                             (actual < expected ? " (truncated payload)" : " (trailing bytes)"));
  }
}

inline DatasetHeader ReadHeader(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("failed to open dataset: " + path);
  DatasetHeader hdr;
  in.read(reinterpret_cast<char*>(hdr.magic.data()), static_cast<std::streamsize>(hdr.magic.size()));
  in.read(reinterpret_cast<char*>(&hdr.dim), sizeof(hdr.dim));
  in.read(reinterpret_cast<char*>(&hdr.nR), sizeof(hdr.nR));
  in.read(reinterpret_cast<char*>(&hdr.nS), sizeof(hdr.nS));
  if (!in) throw std::runtime_error("failed to read dataset header: " + path);
  if (hdr.magic != kDatasetMagic) throw std::runtime_error("invalid dataset magic/version: " + path);
  return hdr;
}

template <int Dim, class T=float>
struct RawBox {
  std::array<T, Dim> lo{};
  std::array<T, Dim> hi{};
  std::uint64_t input_id = 0;
  bool Intersects(const RawBox& other) const noexcept {
    for (int a = 0; a < Dim; ++a) {
      if (!(lo[static_cast<std::size_t>(a)] < other.hi[static_cast<std::size_t>(a)] &&
            other.lo[static_cast<std::size_t>(a)] < hi[static_cast<std::size_t>(a)])) return false;
    }
    return true;
  }
};

template <int Dim, class T=float>
struct RawDataset {
  std::vector<RawBox<Dim,T>> R;
  std::vector<RawBox<Dim,T>> S;
  std::uint64_t original_nR = 0;
  std::uint64_t original_nS = 0;
  std::uint64_t filtered_degenerate_R = 0;
  std::uint64_t filtered_degenerate_S = 0;
};

template <int Dim, class T=float>
inline bool IsDegenerate(const RawBox<Dim,T>& b) noexcept {
  for (int a = 0; a < Dim; ++a) {
    if (!(b.lo[static_cast<std::size_t>(a)] < b.hi[static_cast<std::size_t>(a)])) return true;
  }
  return false;
}

template <int Dim, class T=float>
RawDataset<Dim,T> ReadRawDataset(const std::string& path) {
  static_assert(std::is_floating_point_v<T>);
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("failed to open dataset: " + path);
  DatasetHeader hdr;
  in.read(reinterpret_cast<char*>(hdr.magic.data()), static_cast<std::streamsize>(hdr.magic.size()));
  in.read(reinterpret_cast<char*>(&hdr.dim), sizeof(hdr.dim));
  in.read(reinterpret_cast<char*>(&hdr.nR), sizeof(hdr.nR));
  in.read(reinterpret_cast<char*>(&hdr.nS), sizeof(hdr.nS));
  if (!in) throw std::runtime_error("failed to read dataset header: " + path);
  if (hdr.magic != kDatasetMagic) throw std::runtime_error("invalid dataset magic/version: " + path);
  if (hdr.dim != static_cast<std::uint32_t>(Dim)) throw std::runtime_error("dataset dimension mismatch");
  ValidateDatasetFileSizeExact(path, hdr.dim, hdr.nR, hdr.nS);
  if (hdr.nR > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()) ||
      hdr.nS > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error("dataset too large for this platform");
  }
  if (std::numeric_limits<std::uint64_t>::max() - hdr.nR < hdr.nS) {
    throw std::runtime_error("dataset box-count overflow");
  }
  const std::uint64_t total_boxes = hdr.nR + hdr.nS;
  if (total_boxes > std::numeric_limits<std::uint64_t>::max() / static_cast<std::uint64_t>(2 * Dim)) {
    throw std::runtime_error("dataset scalar-count overflow");
  }
  RawDataset<Dim,T> ds;
  ds.original_nR = hdr.nR;
  ds.original_nS = hdr.nS;
  ds.R.reserve(static_cast<std::size_t>(hdr.nR));
  ds.S.reserve(static_cast<std::size_t>(hdr.nS));
  auto read_rel = [&](std::vector<RawBox<Dim,T>>& rel, std::uint64_t count, std::uint64_t* filtered) {
    for (std::uint64_t i = 0; i < count; ++i) {
      RawBox<Dim,T> b;
      b.input_id = i;
      for (int a = 0; a < Dim; ++a) {
        float x;
        in.read(reinterpret_cast<char*>(&x), sizeof(x));
        if (!std::isfinite(x)) throw std::runtime_error("dataset contains non-finite lower coordinate: " + path);
        b.lo[static_cast<std::size_t>(a)] = static_cast<T>(x);
      }
      for (int a = 0; a < Dim; ++a) {
        float x;
        in.read(reinterpret_cast<char*>(&x), sizeof(x));
        if (!std::isfinite(x)) throw std::runtime_error("dataset contains non-finite upper coordinate: " + path);
        b.hi[static_cast<std::size_t>(a)] = static_cast<T>(x);
      }
      if (IsDegenerate(b)) {
        if (filtered) ++(*filtered);
        continue;
      }
      rel.push_back(b);
    }
  };
  read_rel(ds.R, hdr.nR, &ds.filtered_degenerate_R);
  read_rel(ds.S, hdr.nS, &ds.filtered_degenerate_S);
  if (!in) throw std::runtime_error("failed to read dataset payload: " + path);
  auto validate = [&](const auto& rel, const char* name) {
    for (std::size_t i = 0; i < rel.size(); ++i) {
      for (int a = 0; a < Dim; ++a) {
        const double lo = static_cast<double>(rel[i].lo[static_cast<std::size_t>(a)]);
        const double hi = static_cast<double>(rel[i].hi[static_cast<std::size_t>(a)]);
        if (!std::isfinite(lo) || !std::isfinite(hi)) {
          throw std::runtime_error(std::string(name) + ": non-finite coordinate in dataset " + path);
        }
        if (!(lo < hi)) {
          throw std::runtime_error(std::string(name) + ": degenerate coordinate interval in dataset " + path);
        }
      }
    }
  };
  validate(ds.R, "R");
  validate(ds.S, "S");
  return ds;
}

}  // namespace sjsx
