#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace sjsx {

struct CliArgs {
  std::unordered_map<std::string, std::string> kv;
  std::vector<std::string> flags;

  bool Has(const std::string& key) const {
    return kv.find(key) != kv.end() || std::find(flags.begin(), flags.end(), key) != flags.end();
  }
  std::string Get(const std::string& key, const std::string& def = "") const {
    auto it = kv.find(key);
    return it == kv.end() ? def : it->second;
  }
  std::uint64_t GetU64(const std::string& key, std::uint64_t def = 0) const {
    auto it = kv.find(key);
    return it == kv.end() ? def : static_cast<std::uint64_t>(std::stoull(it->second));
  }
  int GetInt(const std::string& key, int def = 0) const {
    auto it = kv.find(key);
    return it == kv.end() ? def : std::stoi(it->second);
  }
  bool GetBool(const std::string& key, bool def = false) const {
    if (std::find(flags.begin(), flags.end(), key) != flags.end()) return true;
    auto it = kv.find(key);
    if (it == kv.end()) return def;
    const std::string& v = it->second;
    return v == "1" || v == "true" || v == "yes" || v == "on" || v == "True" || v == "TRUE" || v == "ON";
  }
};

inline CliArgs ParseCli(int argc, char** argv) {
  CliArgs out;
  for (int i = 1; i < argc; ++i) {
    std::string arg(argv[i]);
    if (arg == "--help") {
      out.flags.push_back("help");
      continue;
    }
    if (arg == "-h") {
      out.flags.push_back("h");
      continue;
    }
    if (arg.rfind("--", 0) != 0) throw std::runtime_error("unexpected positional argument: " + arg);
    const std::string key = arg.substr(2);
    if (i + 1 >= argc || std::string(argv[i + 1]).rfind("--", 0) == 0) {
      out.flags.push_back(key);
      continue;
    }
    out.kv[key] = argv[++i];
  }
  return out;
}

inline void RequireOnlyKnownOptions(const CliArgs& args, std::initializer_list<std::string_view> allowed) {
  for (const auto& kv : args.kv) {
    if (std::find(allowed.begin(), allowed.end(), std::string_view(kv.first)) == allowed.end()) {
      throw std::runtime_error("unknown option --" + kv.first);
    }
  }
  for (const auto& flag : args.flags) {
    if (flag == "help" || flag == "h") continue;
    if (std::find(allowed.begin(), allowed.end(), std::string_view(flag)) == allowed.end()) {
      throw std::runtime_error("unknown flag --" + flag);
    }
  }
}

inline void RequireOnly(const CliArgs& args, std::initializer_list<std::string_view> allowed) {
  RequireOnlyKnownOptions(args, allowed);
}

}  // namespace sjsx
