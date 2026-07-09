#pragma once

#include "common/json_writer.hpp"

#include <cstdint>
#include <string>

#ifndef SJSX_BUILD_TYPE
#define SJSX_BUILD_TYPE "unknown"
#endif
#ifndef SJSX_GIT_COMMIT
#define SJSX_GIT_COMMIT "unknown"
#endif
#ifndef SJSX_BUILD_PROFILE
#define SJSX_BUILD_PROFILE "local"
#endif

namespace sjsx {

inline std::string CompilerName() {
#if defined(__clang__)
  return std::string("Clang ") + __clang_version__;
#elif defined(__GNUC__)
  return std::string("GCC ") + __VERSION__;
#elif defined(_MSC_VER)
  return std::string("MSVC ") + std::to_string(_MSC_VER);
#else
  return "unknown";
#endif
}

inline void AddBuildInfo(JsonObject& json) {
  json.Field("build_compiler", CompilerName());
  json.Field("build_cxx_standard", static_cast<std::uint64_t>(__cplusplus));
  json.Field("build_type", SJSX_BUILD_TYPE);
  json.Field("build_profile", SJSX_BUILD_PROFILE);
  json.Field("implementation_commit", SJSX_GIT_COMMIT);
#ifdef NDEBUG
  json.Field("build_ndebug", true);
#else
  json.Field("build_ndebug", false);
#endif
}

}  // namespace sjsx
