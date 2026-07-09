#include "common/box_binary.hpp"
#include "common/build_info.hpp"
#include "common/checksum.hpp"
#include "common/cli.hpp"
#include "common/json_writer.hpp"
#include "common/phase_file.hpp"
#include "common/timing.hpp"

#include "sweeprt.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
  std::string dataset;
  std::uint64_t samples = 0;
  std::uint64_t sample_seed = 0;
  std::uint64_t chunk_size = 2'000'000ULL;
  bool validate_samples = false;
  bool validate_count_checksum = false;
  std::string phase_file;
  std::string sample_output;
};

Options ParseOptions(int argc, char** argv) {
  auto args = sjsx::ParseCli(argc, argv);
  sjsx::RequireOnlyKnownOptions(args, {"dataset", "samples", "sample-seed", "chunk-size", "validate-samples", "validate-count-checksum", "phase-file", "sample-output"});
  Options opt;
  opt.dataset = args.Get("dataset");
  opt.samples = args.GetU64("samples", 0);
  opt.sample_seed = args.GetU64("sample-seed", 0);
  opt.chunk_size = args.GetU64("chunk-size", 2'000'000ULL);
  opt.validate_samples = args.GetBool("validate-samples", false);
  opt.validate_count_checksum = args.GetBool("validate-count-checksum", false);
  opt.phase_file = args.Get("phase-file", "");
  opt.sample_output = args.Get("sample-output", "");
  if (opt.dataset.empty()) throw std::runtime_error("--dataset is required");
  if (opt.chunk_size == 0) throw std::runtime_error("--chunk-size must be > 0");
  return opt;
}

std::uint64_t SplitMix64(std::uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

std::uint64_t DeriveChunkSeed(std::uint64_t master, std::uint64_t chunk_index) {
  return chunk_index == 0 ? master : SplitMix64(master ^ (chunk_index * 0xd6e8feb86659fd93ULL));
}

template <int Dim>
std::vector<sweeprt::Box> MakeBoxesR(const sjsx::RawDataset<Dim,float>& raw) {
  std::vector<sweeprt::Box> out;
  out.reserve(raw.R.size());
  for (std::size_t i = 0; i < raw.R.size(); ++i) {
    sweeprt::Box b;
    b.id = static_cast<sweeprt::BoxId>(raw.R[i].input_id);
    b.low.resize(Dim);
    b.high.resize(Dim);
    for (int a = 0; a < Dim; ++a) {
      b.low[static_cast<std::size_t>(a)] = raw.R[i].lo[static_cast<std::size_t>(a)];
      b.high[static_cast<std::size_t>(a)] = raw.R[i].hi[static_cast<std::size_t>(a)];
    }
    out.push_back(std::move(b));
  }
  return out;
}

template <int Dim>
std::vector<sweeprt::Box> MakeBoxesS(const sjsx::RawDataset<Dim,float>& raw) {
  std::vector<sweeprt::Box> out;
  out.reserve(raw.S.size());
  for (std::size_t i = 0; i < raw.S.size(); ++i) {
    sweeprt::Box b;
    b.id = static_cast<sweeprt::BoxId>(raw.S[i].input_id);
    b.low.resize(Dim);
    b.high.resize(Dim);
    for (int a = 0; a < Dim; ++a) {
      b.low[static_cast<std::size_t>(a)] = raw.S[i].lo[static_cast<std::size_t>(a)];
      b.high[static_cast<std::size_t>(a)] = raw.S[i].hi[static_cast<std::size_t>(a)];
    }
    out.push_back(std::move(b));
  }
  return out;
}

template <int Dim>
const sjsx::RawBox<Dim,float>* FindByInputId(const std::vector<sjsx::RawBox<Dim,float>>& boxes, std::uint64_t id) {
  if (id < boxes.size() && boxes[static_cast<std::size_t>(id)].input_id == id) {
    return &boxes[static_cast<std::size_t>(id)];
  }
  auto it = std::lower_bound(boxes.begin(), boxes.end(), id, [](const auto& b, std::uint64_t value) {
    return b.input_id < value;
  });
  if (it == boxes.end() || it->input_id != id) return nullptr;
  return &(*it);
}

template <int Dim>
std::uint64_t ExactJoinChecksum(const sjsx::RawDataset<Dim,float>& ds) {
  std::uint64_t checksum = 0;
  for (std::size_t i = 0; i < ds.R.size(); ++i) {
    for (std::size_t j = 0; j < ds.S.size(); ++j) {
      if (ds.R[i].Intersects(ds.S[j])) {
        checksum = sjsx::UpdateChecksum(checksum, ds.R[i].input_id, ds.S[j].input_id);
      }
    }
  }
  return checksum;
}

template <int Dim>
bool Intersects(const sjsx::RawDataset<Dim,float>& raw, std::uint64_t ri, std::uint64_t si) {
  const auto* r = FindByInputId(raw.R, ri);
  const auto* s = FindByInputId(raw.S, si);
  if (r == nullptr || s == nullptr) return false;
  return r->Intersects(*s);
}

std::uint64_t SumWeights(const std::vector<std::uint64_t>& weights) {
  std::uint64_t total = 0;
  for (std::uint64_t w : weights) {
    if (std::numeric_limits<std::uint64_t>::max() - total < w) throw std::overflow_error("event weight sum overflow");
    total += w;
  }
  return total;
}

template <int Dim>
std::string RunOne(const Options& opt, const sjsx::DatasetHeader& hdr) {
  sjsx::WritePhaseFile(opt.phase_file, "load");
  auto raw = sjsx::ReadRawDataset<Dim,float>(opt.dataset);
  const std::uint64_t nR = static_cast<std::uint64_t>(raw.R.size());
  const std::uint64_t nS = static_cast<std::uint64_t>(raw.S.size());
  auto R = MakeBoxesR(raw);
  auto S = MakeBoxesS(raw);
  sweeprt::Options swopt;
  swopt.validate_input = true;
  sweeprt::SweepRT alg(std::move(R), std::move(S), swopt);

  std::uint64_t join_checksum = 0;
  if (opt.validate_count_checksum) join_checksum = ExactJoinChecksum(raw);

  // Release the raw input copy before profiled algorithm phases when sample
  // validation is disabled.  Validation deliberately retains it for membership
  // checks, but official memory runs should measure the algorithm state.
  if (!opt.validate_samples) {
    raw.R.clear(); raw.R.shrink_to_fit();
    raw.S.clear(); raw.S.shrink_to_fit();
  }

  sjsx::WritePhaseFile(opt.phase_file, "count");
  sjsx::Timer count_timer;
  std::vector<std::uint64_t> weights = alg.count_event_weights();
  const std::uint64_t W = SumWeights(weights);
  const double count_sec = count_timer.Seconds();

  sjsx::WritePhaseFile(opt.phase_file, "after_count");

  std::uint64_t checksum = 0;
  std::uint64_t membership_failures = 0;
  std::uint64_t emitted = 0;
  std::uint64_t sample_chunks = 0;
  double sample_sec = 0.0;
  std::string status = "OK";
  std::ofstream sample_out;
  if (!opt.sample_output.empty()) {
    sample_out.open(opt.sample_output, std::ios::out | std::ios::trunc);
    if (!sample_out) throw std::runtime_error("failed to open --sample-output: " + opt.sample_output);
  }

  if (W == 0 && opt.samples > 0) {
    status = "EMPTY-JOIN";
  } else {
    sjsx::WritePhaseFile(opt.phase_file, "sample");
    sjsx::Timer sample_timer;
    std::uint64_t remaining = opt.samples;
    while (remaining > 0) {
      const std::uint64_t take = std::min<std::uint64_t>(remaining, opt.chunk_size);
      auto result = alg.sample_with_event_weights(weights, static_cast<std::size_t>(take), DeriveChunkSeed(opt.sample_seed, sample_chunks));
      emitted += static_cast<std::uint64_t>(result.samples.size());
      if (result.samples.size() != static_cast<std::size_t>(take)) throw std::runtime_error("sample count mismatch");
      for (const auto& p : result.samples) {
        checksum = sjsx::UpdateChecksum(checksum, p.c_id, p.bar_id);
        if (sample_out) sample_out << p.c_id << '\t' << p.bar_id << '\n';
        if (opt.validate_samples && !Intersects(raw, p.c_id, p.bar_id)) ++membership_failures;
      }
      remaining -= take;
      ++sample_chunks;
    }
    sample_sec = sample_timer.Seconds();
    if (emitted != opt.samples) throw std::runtime_error("sample count mismatch");
    if (membership_failures > 0) status = "MEMBERSHIP-MISMATCH";
  }
  sjsx::WritePhaseFile(opt.phase_file, "done");

  sjsx::JsonObject json;
  json.Field("status", status);
  json.Field("method", "SweepRT");
  json.Field("algorithm", "SweepRT");
  json.Field("algorithm_family", "SweepRT");
  json.Field("anchor_variant", "");
  json.Field("dataset", opt.dataset);
  json.Field("d", static_cast<std::uint64_t>(hdr.dim));
  json.Field("n_R", nR);
  json.Field("n_S", nS);
  json.Field("n_R_original", raw.original_nR);
  json.Field("n_S_original", raw.original_nS);
  json.Field("filtered_degenerate_R", raw.filtered_degenerate_R);
  json.Field("filtered_degenerate_S", raw.filtered_degenerate_S);
  json.Field("t", opt.samples);
  json.Field("W", W);
  json.Field("reports_exact_W", true);
  json.Field("count_checksum_checked", opt.validate_count_checksum);
  json.Field("join_checksum", opt.validate_count_checksum ? sjsx::Hex64(join_checksum) : "");
  const double denom = static_cast<double>(nR + nS);
  json.Field("alpha_realized", denom > 0.0 ? static_cast<double>(W) / denom : 0.0);
  json.Field("CountTime", count_sec);
  json.Field("SampleTime", sample_sec);
  json.Field("E2ETime", count_sec + sample_sec);
  json.Field("samples_emitted", emitted);
  json.Field("sample_chunk_size", opt.chunk_size);
  json.Field("sample_chunks", sample_chunks);
  json.Field("sample_materialization_policy", "chunked_streaming_output_all_algorithms");
  json.Field("sample_seed", opt.sample_seed);
  json.Field("sample_chunk_seed_policy", "chunk0_master_seed_then_splitmix64_derived; chunk_size is part of exact reproducibility config");
  json.Field("checksum", sjsx::Hex64(checksum));
  json.Field("membership_checked", opt.validate_samples);
  json.Field("membership_failures", membership_failures);
  json.Field("sample_output", opt.sample_output);
  json.Field("error", "");
  sjsx::AddBuildInfo(json);
  return json.Str();
}

std::string Dispatch(const Options& opt) {
  const auto hdr = sjsx::ReadHeader(opt.dataset);
  switch (hdr.dim) {
    case 1: return RunOne<1>(opt, hdr);
    case 2: return RunOne<2>(opt, hdr);
    case 3: return RunOne<3>(opt, hdr);
    case 4: return RunOne<4>(opt, hdr);
    case 5: return RunOne<5>(opt, hdr);
    case 6: return RunOne<6>(opt, hdr);
    default: throw std::runtime_error("unsupported dimension: " + std::to_string(hdr.dim));
  }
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
    json.Field("method", "SweepRT");
    json.Field("error", ex.what());
    sjsx::AddBuildInfo(json);
    std::cout << json.Str() << std::endl;
    return 1;
  }
}
