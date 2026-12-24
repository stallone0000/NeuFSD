#pragma once
#include <cstddef>
#include <cstdint>

// Four-byte sketch interfaces use a fingerprint of the entire flow key.
// Ground truth must always retain the original bytes.
inline std::uint32_t flow_fingerprint(const char *key, std::size_t len) {
    std::uint32_t h = 2166136261u;
    for (std::size_t i = 0; i < len; ++i)
        h = (h ^ static_cast<unsigned char>(key[i])) * 16777619u;
    return h ? h : 1u;
}
