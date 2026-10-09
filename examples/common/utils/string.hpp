#pragma once


#include <string>
#include <umsh/common.hpp>

inline std::string format_size(size_t size) {
    if (size >= umsh::GB) return std::to_string(size / umsh::GB) + " GB";
    if (size >= umsh::MB) return std::to_string(size / umsh::MB) + " MB";
    if (size >= 1024) return std::to_string(size / 1024) + " KB";
    return std::to_string(size) + " B";
}