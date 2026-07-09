#include "anchor/algorithm/anchor_variants.h"
#include "anchor/utils/dataset_io.h"

#include "common/build_info.hpp"
#include "common/checksum.hpp"
#include "common/cli.hpp"
#include "common/json_writer.hpp"
#include "common/phase_file.hpp"
#include "common/timing.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace {

struct Options {
  std::string dataset;
  std::string family = "streaming";
  std::uint64_t samples = 0;
  std::uint64_t sample_seed = 0;
  std::uint64_t chunk_size = 2'000'000ULL;
  bool validate_samples = false;
  bool validate_count_checksum = false;
  std::string algorithm_label;
  std::string phase_file;
  std::string sample_output;
};

Options ParseOptions(int argc, char** argv) {
  auto args = sjsx::ParseCli(argc, argv);
  Options opt;
  opt.dataset = args.Get("dataset");
  opt.family = args.Get("family", "streaming");
  opt.samples = args.GetU64("samples", 0);
  opt.sample_seed = args.GetU64("sample-seed", 0);
  sjsx::RequireOnlyKnownOptions(args, {
      "dataset", "family", "samples", "sample-seed", "chunk-size",
      "validate-samples", "validate-count-checksum", "algorithm-label", "phase-file", "sample-output"});
  opt.chunk_size = args.GetU64("chunk-size", 2'000'000ULL);
  opt.validate_samples = args.GetBool("validate-samples", false);
  opt.validate_count_checksum = args.GetBool("validate-count-checksum", false);
  opt.algorithm_label = args.Get("algorithm-label", "");
  opt.phase_file = args.Get("phase-file", "");
  opt.sample_output = args.Get("sample-output", "");
  if (opt.dataset.empty()) throw std::runtime_error("--dataset is required");
  if (opt.chunk_size == 0) throw std::runtime_error("--chunk-size must be > 0");
  if (opt.family != "streaming" && opt.family != "compiled") {
    throw std::runtime_error("--family must be streaming|compiled");
  }
  return opt;
}

anchor::algorithm::AnchorVariantSpec MakeSpec(const Options& opt, int dim) {
  anchor::algorithm::AnchorVariantSpec spec;
  spec.dim = dim;
  if (opt.family == "streaming") {
    spec.family = anchor::algorithm::AnchorFamily::Streaming;
  } else if (opt.family == "compiled") {
    spec.family = anchor::algorithm::AnchorFamily::Compiled;
  }
  return spec;
}

std::string FixedAlgorithmName(const std::string& family, int dim) {
  (void)dim;
  if (family == "streaming") return "AS";
  if (family == "compiled") return "AC";
  throw std::runtime_error("ANCHOR runner supports d=1,2,3,4,5 with streaming/compiled family");
}

std::string AlgorithmName(const Options& opt, int dim) {
  if (!opt.algorithm_label.empty()) return opt.algorithm_label;
  return FixedAlgorithmName(opt.family, dim);
}

template <int Dim>
std::uint64_t ExactJoinChecksum(const anchor::Dataset<Dim,float>& ds) {
  std::uint64_t checksum = 0;
  for (std::size_t i = 0; i < ds.R.Size(); ++i) {
    for (std::size_t j = 0; j < ds.S.Size(); ++j) {
      if (ds.R.boxes[i].Intersects(ds.S.boxes[j])) {
        checksum = sjsx::UpdateChecksum(checksum, ds.R.GetId(i), ds.S.GetId(j));
      }
    }
  }
  return checksum;
}

template <int Dim>
bool ValidatePair(const anchor::Dataset<Dim,float>& ds,
                  const std::unordered_map<anchor::Id, std::size_t>& r_map,
                  const std::unordered_map<anchor::Id, std::size_t>& s_map,
                  const anchor::PairId& p) {
  auto ri = r_map.find(p.left);
  auto si = s_map.find(p.right);
  if (ri == r_map.end() || si == s_map.end()) return false;
  return ds.R.boxes[ri->second].Intersects(ds.S.boxes[si->second]);
}

template <int Dim>
std::string RunOne(const Options& opt, const anchor::io::DatasetHeader& hdr) {
  using DatasetT = anchor::Dataset<Dim,float>;
  sjsx::WritePhaseFile(opt.phase_file, "load");
  DatasetT ds = anchor::io::ReadDataset<Dim,float>(opt.dataset);
  const std::uint64_t nR = static_cast<std::uint64_t>(ds.R.Size());
  const std::uint64_t nS = static_cast<std::uint64_t>(ds.S.Size());

  std::unordered_map<anchor::Id, std::size_t> r_map, s_map;
  if (opt.validate_samples) {
    r_map.reserve(ds.R.Size() * 2 + 1);
    s_map.reserve(ds.S.Size() * 2 + 1);
    for (std::size_t i = 0; i < ds.R.Size(); ++i) r_map.emplace(ds.R.GetId(i), i);
    for (std::size_t i = 0; i < ds.S.Size(); ++i) s_map.emplace(ds.S.GetId(i), i);
  }

  const auto spec = MakeSpec(opt, Dim);
  std::string err;
  auto sampler = anchor::algorithm::MakeAnchorSamplerForVariant<Dim,float>(spec, &err);
  if (!sampler) throw std::runtime_error("sampler construction failed: " + err);

  anchor::Config cfg;
  cfg.run.t = opt.samples;
  anchor::PhaseRecorder phases;

  sjsx::WritePhaseFile(opt.phase_file, "count");
  sjsx::Timer count_timer;
  if (!sampler->Build(ds, cfg, &phases, &err)) throw std::runtime_error("Build failed: " + err);
  if (!opt.validate_samples && !opt.validate_count_checksum) {
    // AnchorDatasetView owns its filtered copy after Build.  Release the input
    // reader copy so memory-mode runs measure the sampler state instead of two
    // redundant copies of the dataset.  Validation keeps ds for membership checks.
    ds = DatasetT{};
  }
  anchor::CountResult count;
  if (!sampler->Count(cfg, nullptr, &count, &phases, &err)) throw std::runtime_error("Count failed: " + err);
  const double count_sec = count_timer.Seconds();

  std::uint64_t join_checksum = 0;
  if (opt.validate_count_checksum) join_checksum = ExactJoinChecksum(ds);

  std::uint64_t checksum = 0;
  std::uint64_t emitted = 0;
  std::uint64_t sample_chunks = 0;
  std::uint64_t membership_failures = 0;
  double sample_sec = 0.0;
  std::string status = "OK";
  std::ofstream sample_out;
  if (!opt.sample_output.empty()) {
    sample_out.open(opt.sample_output, std::ios::out | std::ios::trunc);
    if (!sample_out) throw std::runtime_error("failed to open --sample-output: " + opt.sample_output);
  }

  sjsx::WritePhaseFile(opt.phase_file, "after_count");

  if (count.value == 0 && opt.samples > 0) {
    status = "EMPTY-JOIN";
  } else {
    sjsx::WritePhaseFile(opt.phase_file, "sample");
    sjsx::Timer sample_timer;
    anchor::Rng rng(opt.sample_seed);
    std::uint64_t remaining = opt.samples;
    while (remaining > 0) {
      cfg.run.t = std::min<std::uint64_t>(remaining, opt.chunk_size);
      anchor::SampleResult sr;
      if (!sampler->Sample(cfg, &rng, &sr, &phases, &err)) throw std::runtime_error("Sample failed: " + err);
      if (sr.status != anchor::SampleStatus::Ok) throw std::runtime_error("Sample returned EmptyInstance for non-empty count");
      if (sr.samples.pairs.size() != static_cast<std::size_t>(cfg.run.t)) {
        throw std::runtime_error("sample count mismatch");
      }
      for (const auto& p : sr.samples.pairs) {
        checksum = sjsx::UpdateChecksum(checksum, p.left, p.right);
        if (sample_out) sample_out << p.left << '\t' << p.right << '\n';
        if (opt.validate_samples && !ValidatePair(ds, r_map, s_map, p)) ++membership_failures;
      }
      emitted += static_cast<std::uint64_t>(sr.samples.pairs.size());
      remaining -= cfg.run.t;
      ++sample_chunks;
    }
    sample_sec = sample_timer.Seconds();
    if (membership_failures > 0) status = "MEMBERSHIP-MISMATCH";
  }
  sjsx::WritePhaseFile(opt.phase_file, "done");

  std::uint64_t terminal_atom_count = 0;
  if (auto* compiled = dynamic_cast<anchor::algorithm::AnchorCompiledSampler<Dim,float>*>(sampler.get())) {
    terminal_atom_count = compiled->TerminalAtomCount();
  }

  sjsx::JsonObject json;
  json.Field("status", status);
  json.Field("method", "ANCHOR");
  json.Field("algorithm", AlgorithmName(opt, Dim));
  json.Field("algorithm_family", AlgorithmName(opt, Dim));
  json.Field("anchor_variant", opt.family);
  json.Field("anchor_implementation", std::string(sampler->Name()));
  json.Field("anchor_impl_profile", "unified-simple-correctness-first");
  json.Field("complexity_claim_profile", "correct_iid_uniform_not_routetree_optimized");
  json.Field("anchor_terminal_atoms", terminal_atom_count);
  json.Field("dataset", opt.dataset);
  json.Field("d", static_cast<std::uint64_t>(hdr.dim));
  json.Field("n_R", nR);
  json.Field("n_S", nS);
  json.Field("n_R_original", hdr.nR);
  json.Field("n_S_original", hdr.nS);
  json.Field("filtered_degenerate_R", hdr.nR - nR);
  json.Field("filtered_degenerate_S", hdr.nS - nS);
  json.Field("t", opt.samples);
  json.Field("W", count.value);
  json.Field("reports_exact_W", true);
  json.Field("count_checksum_checked", opt.validate_count_checksum);
  json.Field("join_checksum", opt.validate_count_checksum ? sjsx::Hex64(join_checksum) : "");
  const double denom = static_cast<double>(nR + nS);
  json.Field("alpha_realized", denom > 0.0 ? static_cast<double>(count.value) / denom : 0.0);
  json.Field("CountTime", count_sec);
  json.Field("SampleTime", sample_sec);
  json.Field("E2ETime", count_sec + sample_sec);
  json.Field("samples_emitted", emitted);
  json.Field("sample_chunk_size", opt.chunk_size);
  json.Field("sample_chunks", sample_chunks);
  json.Field("sample_materialization_policy", "chunked_streaming_output_all_algorithms");
  json.Field("sample_seed", opt.sample_seed);
  json.Field("sample_chunk_seed_policy", "single_continuous_anchor_rng_stream_across_chunks; chunk_size only affects buffering and sample-output flushing");
  json.Field("checksum", sjsx::Hex64(checksum));
  json.Field("membership_checked", opt.validate_samples);
  json.Field("membership_failures", membership_failures);
  json.Field("sample_output", opt.sample_output);
  json.Field("error", "");
  sjsx::AddBuildInfo(json);
  return json.Str();
}

std::string Dispatch(const Options& opt) {
  const auto hdr = anchor::io::ReadHeader(opt.dataset);
#ifdef ANCHOR_SINGLE_DIM
  if (hdr.dim != static_cast<std::uint32_t>(ANCHOR_SINGLE_DIM)) {
    throw std::runtime_error("binary compiled for dim " + std::to_string(ANCHOR_SINGLE_DIM) +
                             ", dataset has dim " + std::to_string(hdr.dim));
  }
  if constexpr (ANCHOR_SINGLE_DIM == 1) return RunOne<1>(opt, hdr);
  if constexpr (ANCHOR_SINGLE_DIM == 2) return RunOne<2>(opt, hdr);
  if constexpr (ANCHOR_SINGLE_DIM == 3) return RunOne<3>(opt, hdr);
  if constexpr (ANCHOR_SINGLE_DIM == 4) return RunOne<4>(opt, hdr);
  if constexpr (ANCHOR_SINGLE_DIM == 5) return RunOne<5>(opt, hdr);
  throw std::runtime_error("unsupported ANCHOR_SINGLE_DIM");
#else
  switch (hdr.dim) {
    case 1: return RunOne<1>(opt, hdr);
    case 2: return RunOne<2>(opt, hdr);
    case 3: return RunOne<3>(opt, hdr);
    case 4: return RunOne<4>(opt, hdr);
    case 5: return RunOne<5>(opt, hdr);
    default: throw std::runtime_error("unsupported dimension: " + std::to_string(hdr.dim));
  }
#endif
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const auto opt = ParseOptions(argc, argv);
    std::cout << Dispatch(opt) << std::endl;
    return 0;
  } catch (const std::exception& ex) {
    sjsx::JsonObject json;
    json.Field("status", "ERROR");
    json.Field("method", "ANCHOR");
    json.Field("error", ex.what());
    sjsx::AddBuildInfo(json);
    std::cout << json.Str() << std::endl;
    return 1;
  }
}
