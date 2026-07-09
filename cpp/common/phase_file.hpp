#pragma once

#include <fstream>
#include <string>

namespace sjsx {

inline void WritePhaseFile(const std::string& path, const std::string& phase) {
  if (path.empty()) return;
  std::ofstream out(path, std::ios::trunc);
  if (out) out << phase << "\n";
}

class PhaseGuard {
 public:
  PhaseGuard(std::string path, std::string phase) : path_(std::move(path)) {
    WritePhaseFile(path_, phase);
  }
  ~PhaseGuard() = default;
 private:
  std::string path_;
};

}  // namespace sjsx
