#include "anchor/algorithm/anchor_variants.h"

#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef ANCHOR_SMOKE_MAX_DIM
#define ANCHOR_SMOKE_MAX_DIM 3
#endif

static_assert(ANCHOR_SMOKE_MAX_DIM >= 1 && ANCHOR_SMOKE_MAX_DIM <= 5,
              "ANCHOR_SMOKE_MAX_DIM must be in [1,5]");

namespace {

template <int Dim>
anchor::Box<Dim, float> MakeBox(std::initializer_list<float> lo,
                                std::initializer_list<float> hi) {
  anchor::Box<Dim, float> b;
  int i = 0;
  for (float x : lo) b.lo.v[static_cast<std::size_t>(i++)] = x;
  i = 0;
  for (float x : hi) b.hi.v[static_cast<std::size_t>(i++)] = x;
  return b;
}

template <int Dim>
anchor::Box<Dim, float> MakeGridBox(std::mt19937_64& gen) {
  std::uniform_int_distribution<int> lo_dist(0, 9);
  std::uniform_int_distribution<int> len_dist(1, 4);
  anchor::Box<Dim, float> b;
  for (int a = 0; a < Dim; ++a) {
    const int lo = lo_dist(gen);
    const int len = len_dist(gen);
    b.lo.v[static_cast<std::size_t>(a)] = static_cast<float>(lo);
    b.hi.v[static_cast<std::size_t>(a)] = static_cast<float>(lo + len);
  }
  return b;
}

template <int Dim>
std::uint64_t BruteCount(const anchor::Dataset<Dim, float>& ds) {
  std::uint64_t w = 0;
  for (const auto& r : ds.R.boxes) {
    for (const auto& s : ds.S.boxes) {
      if (r.Intersects(s)) ++w;
    }
  }
  return w;
}

template <int Dim>
void CheckFamily(anchor::algorithm::AnchorFamily family,
                 const anchor::Dataset<Dim, float>& ds,
                 std::uint64_t t = 64,
                 std::uint64_t seed = 12345) {
  anchor::algorithm::AnchorVariantSpec spec;
  spec.family = family;
  spec.dim = Dim;

  std::string err;
  auto sampler = anchor::algorithm::MakeAnchorSamplerForVariant<Dim, float>(spec, &err);
  if (!sampler) throw std::runtime_error("sampler factory failed: " + err);

  anchor::Config cfg;
  cfg.run.t = t;
  anchor::PhaseRecorder phases;
  if (!sampler->Build(ds, cfg, &phases, &err)) throw std::runtime_error("Build failed: " + err);

  anchor::CountResult cr;
  if (!sampler->Count(cfg, nullptr, &cr, &phases, &err)) throw std::runtime_error("Count failed: " + err);
  const std::uint64_t expected = BruteCount(ds);
  if (cr.value != expected) {
    throw std::runtime_error("W mismatch: expected " + std::to_string(expected) +
                             ", got " + std::to_string(cr.value));
  }

  anchor::Rng rng(seed);
  anchor::SampleResult sr;
  if (!sampler->Sample(cfg, &rng, &sr, &phases, &err)) throw std::runtime_error("Sample failed: " + err);
  if (expected == 0 && t > 0) {
    if (sr.status != anchor::SampleStatus::EmptyInstance) {
      throw std::runtime_error("empty instance did not return EmptyInstance");
    }
    return;
  }
  if (sr.status != anchor::SampleStatus::Ok) throw std::runtime_error("non-empty sample did not return Ok");
  if (sr.samples.pairs.size() != static_cast<std::size_t>(t)) throw std::runtime_error("sample size mismatch");
  for (const auto& p : sr.samples.pairs) {
    if (p.left >= ds.R.boxes.size() || p.right >= ds.S.boxes.size()) {
      throw std::runtime_error("sample id out of range");
    }
    if (!ds.R.boxes[static_cast<std::size_t>(p.left)].Intersects(ds.S.boxes[static_cast<std::size_t>(p.right)])) {
      throw std::runtime_error("sampled pair is not an intersection");
    }
  }
}

template <int Dim>
void CheckBothFamilies(const anchor::Dataset<Dim, float>& ds, std::uint64_t t = 64, std::uint64_t seed = 12345) {
  CheckFamily(anchor::algorithm::AnchorFamily::Streaming, ds, t, seed);
  CheckFamily(anchor::algorithm::AnchorFamily::Compiled, ds, t, seed + 1);
}

void HandWritten1D() {
  anchor::Dataset<1, float> ds;
  ds.R.boxes.push_back(MakeBox<1>({0.0f}, {2.0f}));
  ds.R.boxes.push_back(MakeBox<1>({2.0f}, {3.0f}));
  ds.S.boxes.push_back(MakeBox<1>({1.0f}, {2.5f}));
  ds.S.boxes.push_back(MakeBox<1>({3.0f}, {4.0f}));
  CheckBothFamilies(ds);
}

void HandWritten2D() {
  anchor::Dataset<2, float> ds;
  ds.R.boxes.push_back(MakeBox<2>({0.0f, 0.0f}, {2.0f, 2.0f}));
  ds.R.boxes.push_back(MakeBox<2>({1.0f, 1.0f}, {3.0f, 3.0f}));
  ds.R.boxes.push_back(MakeBox<2>({3.0f, 0.0f}, {4.0f, 1.0f}));
  ds.S.boxes.push_back(MakeBox<2>({0.5f, 0.5f}, {1.5f, 1.5f}));
  ds.S.boxes.push_back(MakeBox<2>({2.0f, 2.0f}, {4.0f, 4.0f}));
  ds.S.boxes.push_back(MakeBox<2>({4.0f, 4.0f}, {5.0f, 5.0f}));
  CheckBothFamilies(ds);
}


void DegenerateBoxesAreFilteredBeforeAnchorBuild() {
  anchor::Dataset<2, float> ds;
  ds.R.boxes.push_back(MakeBox<2>({0.0f, 0.0f}, {0.0f, 1.0f}));  // empty; must be discarded
  ds.R.boxes.push_back(MakeBox<2>({0.0f, 0.0f}, {2.0f, 2.0f}));
  ds.S.boxes.push_back(MakeBox<2>({1.0f, 1.0f}, {3.0f, 3.0f}));
  CheckBothFamilies(ds, 16, 4242);
}

void BoundaryAndDuplicate2D() {
  anchor::Dataset<2, float> ds;
  // duplicate geometry remains duplicate identity; boundary touch is not overlap.
  ds.R.boxes.push_back(MakeBox<2>({0.0f, 0.0f}, {1.0f, 1.0f}));
  ds.R.boxes.push_back(MakeBox<2>({0.0f, 0.0f}, {1.0f, 1.0f}));
  ds.R.boxes.push_back(MakeBox<2>({1.0f, 0.0f}, {2.0f, 1.0f}));
  ds.S.boxes.push_back(MakeBox<2>({1.0f, 0.0f}, {2.0f, 1.0f}));  // touches first two at x=1 only
  ds.S.boxes.push_back(MakeBox<2>({0.5f, 0.5f}, {1.5f, 1.5f}));
  ds.S.boxes.push_back(MakeBox<2>({3.0f, 3.0f}, {4.0f, 4.0f}));
  CheckBothFamilies(ds);
}

template <int Dim>
void EmptyJoinCase() {
  anchor::Dataset<Dim, float> ds;
  anchor::Box<Dim, float> r;
  anchor::Box<Dim, float> s;
  for (int a = 0; a < Dim; ++a) {
    r.lo.v[static_cast<std::size_t>(a)] = 0.0f;
    r.hi.v[static_cast<std::size_t>(a)] = 1.0f;
    s.lo.v[static_cast<std::size_t>(a)] = 2.0f;
    s.hi.v[static_cast<std::size_t>(a)] = 3.0f;
  }
  ds.R.boxes.push_back(r);
  ds.S.boxes.push_back(s);
  CheckBothFamilies(ds, 16, 99);
}

template <int Dim>
void RandomBruteForceTrials(std::uint64_t base_seed) {
  std::mt19937_64 gen(base_seed + Dim * 1000);
  std::uniform_int_distribution<int> n_dist(1, 12);
  std::bernoulli_distribution clone_dist(0.18);
  for (int trial = 0; trial < 80; ++trial) {
    anchor::Dataset<Dim, float> ds;
    const int nR = n_dist(gen);
    const int nS = n_dist(gen);
    for (int i = 0; i < nR; ++i) {
      if (!ds.R.boxes.empty() && clone_dist(gen)) ds.R.boxes.push_back(ds.R.boxes.back());
      else ds.R.boxes.push_back(MakeGridBox<Dim>(gen));
    }
    for (int i = 0; i < nS; ++i) {
      if (!ds.S.boxes.empty() && clone_dist(gen)) ds.S.boxes.push_back(ds.S.boxes.back());
      else ds.S.boxes.push_back(MakeGridBox<Dim>(gen));
    }
    CheckBothFamilies(ds, 32, base_seed + static_cast<std::uint64_t>(trial));
  }
}

}  // namespace

int main() {
  HandWritten1D();
  HandWritten2D();
  BoundaryAndDuplicate2D();
  DegenerateBoxesAreFilteredBeforeAnchorBuild();
  EmptyJoinCase<1>();
#if ANCHOR_SMOKE_MAX_DIM >= 2
  EmptyJoinCase<2>();
#endif
#if ANCHOR_SMOKE_MAX_DIM >= 3
  EmptyJoinCase<3>();
#endif
#if ANCHOR_SMOKE_MAX_DIM >= 4
  EmptyJoinCase<4>();
#endif
#if ANCHOR_SMOKE_MAX_DIM >= 5
  EmptyJoinCase<5>();
#endif

  RandomBruteForceTrials<1>(777);
#if ANCHOR_SMOKE_MAX_DIM >= 2
  RandomBruteForceTrials<2>(777);
#endif
#if ANCHOR_SMOKE_MAX_DIM >= 3
  RandomBruteForceTrials<3>(777);
#endif
#if ANCHOR_SMOKE_MAX_DIM >= 4
  RandomBruteForceTrials<4>(777);
#endif
#if ANCHOR_SMOKE_MAX_DIM >= 5
  RandomBruteForceTrials<5>(777);
#endif

  std::cout << "ANCHOR AC/AS randomized smoke test passed through d="
            << ANCHOR_SMOKE_MAX_DIM << "\n";
  return 0;
}
