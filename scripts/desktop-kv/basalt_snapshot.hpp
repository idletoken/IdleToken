// Host destinations for Basalt's integrated CUDA path. Use the same
// capability check for both segment planning and the corresponding save.
#pragma once
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/device_copy.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace idletoken {
inline bool prepare_host_pages() {
#if defined(__linux__)
    return basalt::core::any_integrated_device();
#else
    return false;
#endif
}

// A parked owner may retain a page-locked checkpoint. When its successor
// cannot use the bounce buffer, CUDA writes directly into the new allocation.
// Call this only on a fresh destination, before copying the state header.
inline void prepare_checkpoint(std::uint8_t* dst, std::size_t bytes, std::size_t header) {
    if (bytes > header && bytes - header > basalt::core::CheckpointDeferral::kBounceBytes &&
        prepare_host_pages() && !basalt::core::host_range_pinned(dst))
        std::memset(dst, 0, bytes);
}
} // namespace idletoken
