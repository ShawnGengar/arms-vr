#pragma once
// Atlas-safe Nintendo BFFNT CMAP icon remapper.
// Only updates validated 16-bit glyph indices inside CMAP blocks (never modifies TGLP texture atlases).
#include <cstddef>
#include <cstdint>

#include "runtime/host_settings.h"

namespace armsvr {

struct IconRemapResult {
    bool matched_bffnt = false;
    std::uint32_t pairs_swapped = 0;
};

// Swaps PUA button glyph mappings A<->B (U+E0A0<->U+E0A1, U+E0E0<->U+E0E1) and
// X<->Y (U+E0A2<->U+E0A3, U+E0E2<->U+E0E3) inside an in-memory BFFNT binary.
IconRemapResult remap_bffnt_button_icons(std::uint8_t* data, std::size_t size, bool swap_ab_xy);

// Returns true when an optional CMAP A<->B / X<->Y icon swap is explicitly requested (ARMSVR_ICON_SWAP=1).
// Note: XboxQuest3 / PlayStation letter-matched modes already map A->A and B->B, so default is false.
bool should_swap_in_game_face_icons(ControllerStyle pref, bool vr_active, bool xinput_connected);

}  // namespace armsvr
