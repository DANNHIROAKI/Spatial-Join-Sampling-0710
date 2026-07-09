#pragma once

#include <cstdint>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace sjsx {

inline std::string EscapeJson(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    switch (c) {
      case '\\': out += "\\\\"; break;
      case '"': out += "\\\""; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          out += "\\u00";
          constexpr char hex[] = "0123456789abcdef";
          out.push_back(hex[(static_cast<unsigned char>(c) >> 4) & 0xF]);
          out.push_back(hex[static_cast<unsigned char>(c) & 0xF]);
        } else {
          out.push_back(c);
        }
        break;
    }
  }
  return out;
}

class JsonObject {
 public:
  JsonObject() { oss_ << std::fixed << std::setprecision(9) << "{"; }

  template <class T>
  void Field(std::string_view key, T value) {
    Comma();
    oss_ << "\"" << EscapeJson(key) << "\":";
    WriteValue(value);
  }

  void Field(std::string_view key, const char* value) { Field(key, std::string_view(value ? value : "")); }

  void Field(std::string_view key, std::string_view value) {
    Comma();
    oss_ << "\"" << EscapeJson(key) << "\":\"" << EscapeJson(value) << "\"";
  }

  void Field(std::string_view key, const std::string& value) { Field(key, std::string_view(value)); }

  void Null(std::string_view key) {
    Comma();
    oss_ << "\"" << EscapeJson(key) << "\":null";
  }

  std::string Str() {
    oss_ << "}";
    return oss_.str();
  }

 private:
  void Comma() {
    if (!first_) oss_ << ",";
    first_ = false;
  }

  template <class T>
  void WriteValue(T value) {
    if constexpr (std::is_same_v<T, bool>) {
      oss_ << (value ? "true" : "false");
    } else if constexpr (std::is_floating_point_v<T>) {
      if (std::isfinite(static_cast<double>(value))) {
        oss_ << value;
      } else {
        oss_ << "null";
      }
    } else if constexpr (std::is_arithmetic_v<T>) {
      oss_ << value;
    } else {
      oss_ << "\"" << EscapeJson(std::string_view(value)) << "\"";
    }
  }

  std::ostringstream oss_;
  bool first_ = true;
};

}  // namespace sjsx
