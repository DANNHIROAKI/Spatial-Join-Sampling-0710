#pragma once

#include "anchor/core/types.h"

#include <array>
#include <bit>
#include <cstdint>
#include <fstream>
#include <filesystem>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace anchor {
namespace io {

static_assert(std::endian::native == std::endian::little,
              ".anchorbox C++ readers currently support little-endian hosts only");

inline constexpr std::array<char, 8> kDatasetMagic = {'A', 'N', 'C', 'H', 'O', 'R', '1', 0};

struct DatasetHeader final {
  std::array<char, 8> magic{};
  u32 dim = 0;
  u64 nR = 0;
  u64 nS = 0;
};

inline u64 ExpectedDatasetFileSizeBytes(u32 dim, u64 nR, u64 nS) {
  constexpr u64 kHeaderBytes = 28ULL;
  if (dim == 0U) throw std::runtime_error("dataset dimension must be positive");
  if (std::numeric_limits<u64>::max() - nR < nS) {
    throw std::runtime_error("dataset box-count overflow");
  }
  const u64 total_boxes = nR + nS;
  const u64 scalars_per_box = 2ULL * static_cast<u64>(dim);
  if (total_boxes > std::numeric_limits<u64>::max() / scalars_per_box) {
    throw std::runtime_error("dataset scalar-count overflow");
  }
  const u64 total_scalars = total_boxes * scalars_per_box;
  if (total_scalars > (std::numeric_limits<u64>::max() - kHeaderBytes) / sizeof(float)) {
    throw std::runtime_error("dataset byte-count overflow");
  }
  return kHeaderBytes + total_scalars * static_cast<u64>(sizeof(float));
}

inline void ValidateDatasetFileSizeExact(const std::string& path, u32 dim, u64 nR, u64 nS) {
  const u64 expected = ExpectedDatasetFileSizeBytes(dim, nR, nS);
  const u64 actual = static_cast<u64>(std::filesystem::file_size(path));
  if (actual != expected) {
    throw std::runtime_error("dataset file size mismatch for " + path + ": expected " + std::to_string(expected) +
                             " bytes, got " + std::to_string(actual) +
                             (actual < expected ? " (truncated payload)" : " (trailing bytes)"));
  }
}

inline DatasetHeader ReadHeader(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("failed to open dataset file: " + path);
  }
  DatasetHeader hdr;
  in.read(reinterpret_cast<char*>(&hdr.magic[0]), static_cast<std::streamsize>(hdr.magic.size()));
  in.read(reinterpret_cast<char*>(&hdr.dim), sizeof(hdr.dim));
  in.read(reinterpret_cast<char*>(&hdr.nR), sizeof(hdr.nR));
  in.read(reinterpret_cast<char*>(&hdr.nS), sizeof(hdr.nS));
  if (!in) {
    throw std::runtime_error("failed to read dataset header: " + path);
  }
  if (hdr.magic != kDatasetMagic) {
    throw std::runtime_error("invalid dataset magic/version: " + path);
  }
  return hdr;
}

template <int Dim, class T>
Dataset<Dim, T> ReadDataset(const std::string& path) {
  static_assert(std::is_floating_point_v<T>, "ReadDataset expects a floating-point scalar type");

  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("failed to open dataset file: " + path);
  }

  DatasetHeader hdr;
  in.read(reinterpret_cast<char*>(&hdr.magic[0]), static_cast<std::streamsize>(hdr.magic.size()));
  in.read(reinterpret_cast<char*>(&hdr.dim), sizeof(hdr.dim));
  in.read(reinterpret_cast<char*>(&hdr.nR), sizeof(hdr.nR));
  in.read(reinterpret_cast<char*>(&hdr.nS), sizeof(hdr.nS));
  if (!in) {
    throw std::runtime_error("failed to read dataset header: " + path);
  }
  if (hdr.magic != kDatasetMagic) {
    throw std::runtime_error("invalid dataset magic/version: " + path);
  }
  if (hdr.dim != static_cast<u32>(Dim)) {
    throw std::runtime_error("dataset dimension mismatch: expected " + std::to_string(Dim) +
                             ", got " + std::to_string(hdr.dim));
  }
  ValidateDatasetFileSizeExact(path, hdr.dim, hdr.nR, hdr.nS);
  if (hdr.nR > static_cast<u64>(std::numeric_limits<usize>::max()) ||
      hdr.nS > static_cast<u64>(std::numeric_limits<usize>::max())) {
    throw std::runtime_error("dataset too large for this platform: " + path);
  }

  Dataset<Dim, T> ds;
  ds.R.boxes.resize(static_cast<usize>(hdr.nR));
  ds.S.boxes.resize(static_cast<usize>(hdr.nS));
  ds.R.ids.resize(static_cast<usize>(hdr.nR));
  ds.S.ids.resize(static_cast<usize>(hdr.nS));
  for (usize i = 0; i < ds.R.ids.size(); ++i) ds.R.ids[i] = static_cast<Id>(i);
  for (usize i = 0; i < ds.S.ids.size(); ++i) ds.S.ids[i] = static_cast<Id>(i);

  if (std::numeric_limits<u64>::max() - hdr.nR < hdr.nS) {
    throw std::runtime_error("dataset box-count overflow: " + path);
  }
  const u64 total_boxes = hdr.nR + hdr.nS;
  if (total_boxes > std::numeric_limits<u64>::max() / static_cast<u64>(2 * Dim)) {
    throw std::runtime_error("dataset scalar-count overflow: " + path);
  }
  const u64 total_scalars = total_boxes * static_cast<u64>(2 * Dim);
  if (total_scalars > static_cast<u64>(std::numeric_limits<usize>::max())) {
    throw std::runtime_error("dataset payload too large for this platform: " + path);
  }

  std::vector<float> raw(static_cast<usize>(total_scalars));
  if (!raw.empty()) {
    in.read(reinterpret_cast<char*>(raw.data()),
            static_cast<std::streamsize>(raw.size() * sizeof(float)));
    if (!in) {
      throw std::runtime_error("failed to read dataset payload: " + path);
    }
  }

  const float* cursor = raw.data();
  auto decode_relation = [&](std::vector<Box<Dim, T>>& boxes) {
    for (auto& box : boxes) {
      for (int axis = 0; axis < Dim; ++axis) {
        const float x = *cursor++;
        if (!std::isfinite(x)) throw std::runtime_error("dataset contains NaN/Inf coordinate: " + path);
        box.lo.v[static_cast<usize>(axis)] = static_cast<T>(x);
      }
      for (int axis = 0; axis < Dim; ++axis) {
        const float x = *cursor++;
        if (!std::isfinite(x)) throw std::runtime_error("dataset contains NaN/Inf coordinate: " + path);
        box.hi.v[static_cast<usize>(axis)] = static_cast<T>(x);
      }
    }
  };

  decode_relation(ds.R.boxes);
  decode_relation(ds.S.boxes);

  ds.R.FilterDegenerate();
  ds.S.FilterDegenerate();
  std::string err;
  if (!ValidateDatasetStorage(ds, &err)) {
    throw std::runtime_error("invalid in-memory dataset after load: " + err);
  }
  return ds;
}

}  // namespace io
}  // namespace anchor
