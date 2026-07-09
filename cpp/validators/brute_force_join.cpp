#include "common/box_binary.hpp"
#include "common/checksum.hpp"
#include "common/cli.hpp"
#include "common/json_writer.hpp"
#include "common/timing.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

struct Options { std::string dataset; };

Options ParseOptions(int argc, char** argv) {
  auto args = sjsx::ParseCli(argc, argv);
  sjsx::RequireOnlyKnownOptions(args, {"dataset"});
  Options opt{args.Get("dataset")};
  if (opt.dataset.empty()) throw std::runtime_error("--dataset is required");
  return opt;
}

template <int Dim>
std::string RunOne(const Options& opt, const sjsx::DatasetHeader& hdr) {
  const auto ds = sjsx::ReadRawDataset<Dim,float>(opt.dataset);
  sjsx::Timer timer;
  std::uint64_t W = 0;
  std::uint64_t checksum = 0;
  for (std::size_t i = 0; i < ds.R.size(); ++i) {
    for (std::size_t j = 0; j < ds.S.size(); ++j) {
      if (ds.R[i].Intersects(ds.S[j])) {
        ++W;
        checksum = sjsx::UpdateChecksum(checksum, ds.R[i].input_id, ds.S[j].input_id);
      }
    }
  }
  const double sec = timer.Seconds();
  sjsx::JsonObject json;
  json.Field("status", "OK");
  json.Field("tool", "brute_force_join");
  json.Field("dataset", opt.dataset);
  json.Field("d", static_cast<std::uint64_t>(hdr.dim));
  json.Field("n_R", static_cast<std::uint64_t>(ds.R.size()));
  json.Field("n_S", static_cast<std::uint64_t>(ds.S.size()));
  json.Field("n_R_original", ds.original_nR);
  json.Field("n_S_original", ds.original_nS);
  json.Field("filtered_degenerate_R", ds.filtered_degenerate_R);
  json.Field("filtered_degenerate_S", ds.filtered_degenerate_S);
  json.Field("W", W);
  json.Field("join_checksum", sjsx::Hex64(checksum));
  json.Field("Time", sec);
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
    json.Field("tool", "brute_force_join");
    json.Field("error", ex.what());
    std::cout << json.Str() << std::endl;
    return 1;
  }
}
