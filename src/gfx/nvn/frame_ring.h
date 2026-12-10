#pragma once
// Pure C++ state tracking helpers for the NVN multi-frame submit/UBO ring.
// Kept free of Vulkan headers so unit tests can verify UBO slice allocation, ring wraparound,
// and NVNsync serial resolution directly.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace armsvr::nvn {

struct UboSliceAllocator {
    std::uint64_t base = 0;
    std::uint64_t capacity = 0;
    std::uint64_t offset = 0;

    std::uint64_t alloc(std::uint64_t bytes, std::uint64_t align) {
        const std::uint64_t step = align > 0 ? align : 1;
        const std::uint64_t aligned = (offset + step - 1) & ~(step - 1);
        if (bytes > capacity || aligned > capacity - bytes) return UINT64_MAX;
        offset = aligned + bytes;
        return base + aligned;
    }

    void reset() { offset = 0; }
};

template <std::size_t N>
struct FrameRingState {
    struct SlotMeta {
        std::uint64_t submit_serial = 0;
        bool in_flight = false;
    };

    std::array<SlotMeta, N> slots{};
    std::size_t cursor = 0;
    std::uint64_t completed_serial = 0;

    std::size_t next_slot() {
        const std::size_t idx = cursor;
        cursor = (cursor + 1) % N;
        return idx;
    }

    void mark_submitted(std::size_t idx, std::uint64_t serial) {
        slots[idx].submit_serial = serial;
        slots[idx].in_flight = true;
    }

    void mark_completed(std::size_t idx) {
        if (!slots[idx].in_flight) return;
        completed_serial = std::max(completed_serial, slots[idx].submit_serial);
        slots[idx].in_flight = false;
    }

    int find_slot_for_serial(std::uint64_t target_serial) const {
        if (target_serial == 0 || target_serial <= completed_serial) return -1;
        for (std::size_t i = 0; i < N; ++i)
            if (slots[i].in_flight && slots[i].submit_serial == target_serial) return static_cast<int>(i);
        int best_ge = -1;
        std::uint64_t best_ge_serial = UINT64_MAX;
        int best_max = -1;
        std::uint64_t best_max_serial = 0;
        for (std::size_t i = 0; i < N; ++i) {
            if (!slots[i].in_flight) continue;
            if (slots[i].submit_serial >= target_serial && slots[i].submit_serial < best_ge_serial) {
                best_ge = static_cast<int>(i);
                best_ge_serial = slots[i].submit_serial;
            }
            if (slots[i].submit_serial >= best_max_serial) {
                best_max = static_cast<int>(i);
                best_max_serial = slots[i].submit_serial;
            }
        }
        return best_ge >= 0 ? best_ge : best_max;
    }

    void reset() {
        slots = {};
        cursor = 0;
        completed_serial = 0;
    }
};

}  // namespace armsvr::nvn
