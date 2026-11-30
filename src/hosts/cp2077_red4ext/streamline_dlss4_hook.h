// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// RealDrone-FPV (libfpv-hetero) — Cyberpunk 2077 Streamline DLSS 4 MFG Hook (Deferred Stage 4)
//
// Audited against third_party/Streamline/include/ (v2.14.16, docs/ABI_AUDIT_LOG.md §2):
//   - Uses exact sl::kBufferTypeReactiveMaskHint (= 36), NEVER nonexistent kBufferTypeScalingReactiveMask
//   - Uses exact sl::kBufferTypeHUDLessColor (= 2) and sl::kBufferTypeUIColorAndAlpha (= 23)
//   - Detours BOTH slSetTagForFrame AND deprecated slSetTag in sl.interposer.dll
//   - Supports DLSSGOptions::enableUserInterfaceRecomposition for clean OSD vs post-MFG Present
//     bypass when 5.8 GHz Analog sync-tear / HDZero 36-slice corruption is active

#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <vector>

#if defined(REALDRONE_WITH_STREAMLINE) || __has_include(<sl_core_types.h>)
    #define REALDRONE_HAS_STREAMLINE_HEADERS 1
    #include <sl_core_types.h>
    #include <sl_core_api.h>
    #include <sl_dlss_g.h>
#else
    #define REALDRONE_HAS_STREAMLINE_HEADERS 0
#endif

namespace fpv::cp2077 {

// Exact ABI constants verified against third_party/Streamline/include/sl_core_types.h
namespace sl_abi {
    inline constexpr uint32_t kBufferTypeDepth                              = 0u;
    inline constexpr uint32_t kBufferTypeMotionVectors                      = 1u;
    inline constexpr uint32_t kBufferTypeHUDLessColor                       = 2u;
    inline constexpr uint32_t kBufferTypeUIColorAndAlpha                    = 23u;
    inline constexpr uint32_t kBufferTypeReactiveMaskHint                   = 36u;
    inline constexpr uint32_t kBufferTypeTransparencyAndCompositionMaskHint = 37u;
    inline constexpr uint32_t kBufferTypeBidirectionalDistortionField       = 50u;

    inline constexpr uint32_t kFeatureDLSS    = 0u;
    inline constexpr uint32_t kFeatureDLSS_G  = 1000u;
    inline constexpr uint32_t kFeatureDLSS_RR = 1001u;

    inline constexpr uint32_t kLifecycleOnlyValidNow       = 0u;
    inline constexpr uint32_t kLifecycleValidUntilPresent  = 1u;
    inline constexpr uint32_t kLifecycleValidUntilEvaluate = 2u;
} // namespace sl_abi

#if REALDRONE_HAS_STREAMLINE_HEADERS
static_assert(sl::kBufferTypeDepth == sl_abi::kBufferTypeDepth);
static_assert(sl::kBufferTypeMotionVectors == sl_abi::kBufferTypeMotionVectors);
static_assert(sl::kBufferTypeHUDLessColor == sl_abi::kBufferTypeHUDLessColor);
static_assert(sl::kBufferTypeUIColorAndAlpha == sl_abi::kBufferTypeUIColorAndAlpha);
static_assert(sl::kBufferTypeReactiveMaskHint == sl_abi::kBufferTypeReactiveMaskHint);
static_assert(sl::kFeatureDLSS == sl_abi::kFeatureDLSS);
static_assert(sl::kFeatureDLSS_G == sl_abi::kFeatureDLSS_G);
static_assert(sl::kFeatureDLSS_RR == sl_abi::kFeatureDLSS_RR);
#endif

enum class OsdCompositeRoute : uint8_t {
    StreamlineUiRecomposition = 0, // Clean HD OSD via kBufferTypeUIColorAndAlpha (= 23) + enableUserInterfaceRecomposition
    PostMfgHardwarePresent    = 1  // Downstream IDXGISwapChain::Present when 5.8 GHz sync-tear/slice noise is active
};

// Portable representation of a Streamline resource tag for cross-platform planning & unit testing
struct TagDescriptor {
    void*    resource  = nullptr;
    uint32_t type      = 0u;
    uint32_t lifecycle = sl_abi::kLifecycleValidUntilPresent;
};

struct StreamlineHookConfig {
    bool  rotor_pass_enabled        = true;
    bool  rf_link_corruption_active = false; // If true, routes RF+OSD to post-MFG hardware Present
    void* reactive_mask_resource    = nullptr; // Owned R8_UNORM 1.0f mask target for rotor cone pixels
    void* ui_overlay_resource       = nullptr; // Owned R8G8B8A8_UNORM clean UI target (never R10G10B10A2!)
};

struct TagAugmentPlan {
    bool                       saw_hudless_color     = false;
    bool                       saw_existing_reactive = false;
    bool                       saw_ui_color_alpha    = false;
    bool                       trigger_rotor_pass    = false;
    bool                       enable_ui_recomp      = false;
    OsdCompositeRoute          osd_route             = OsdCompositeRoute::StreamlineUiRecomposition;
    void*                      hudless_resource      = nullptr;
    std::vector<TagDescriptor> augmented_tags;
};

struct DlssgRuntimeState {
    bool     dlssg_active               = false;
    bool     dynamic_mfg_supported      = false;
    uint32_t num_frames_to_generate_max = 0u; // Up to 3 for 4x MFG on Blackwell RTX 5070
    void*    inputs_completion_fence    = nullptr;
    uint64_t last_inputs_fence_value    = 0u;
    uint64_t set_tag_for_frame_calls    = 0u;
    uint64_t set_tag_legacy_calls       = 0u;
};

// Pure portable routing decision: clean OSD uses Streamline UI recomposition; Analog/HDZero uses post-MFG Present.
OsdCompositeRoute SelectOsdCompositeRoute(bool rf_link_corruption_active) noexcept;

// Portable Streamline tag augmentation planner:
//   - Detects kBufferTypeHUDLessColor (= 2) and schedules the z_near = 0.005 m rotor pass
//   - Ensures kBufferTypeReactiveMaskHint (= 36) is tagged with eValidUntilPresent
//   - Ensures OSD is NEVER written into HUDLess; routes UI via kBufferTypeUIColorAndAlpha (= 23)
//     when clean, or defers to post-MFG Present when RF sync-tear/slices are active.
TagAugmentPlan BuildAugmentedTagPlan(
    const TagDescriptor* incoming_tags,
    uint32_t num_tags,
    const StreamlineHookConfig& cfg);

#if REALDRONE_HAS_STREAMLINE_HEADERS
// Applies UI recomposition flag to sl::DLSSGOptions (kStructVersion5 / kStructVersion4 member).
inline void ConfigureDlssgUiRecomposition(sl::DLSSGOptions& opts, bool rf_link_corruption_active) noexcept {
    const OsdCompositeRoute route = SelectOsdCompositeRoute(rf_link_corruption_active);
    opts.enableUserInterfaceRecomposition =
        (route == OsdCompositeRoute::StreamlineUiRecomposition) ? sl::Boolean::eTrue : sl::Boolean::eFalse;
}
#endif

// Win64 sl.interposer.dll MinHook detour manager (detours BOTH slSetTagForFrame and slSetTag).
class StreamlineDlss4Hook {
public:
    using RotorPassCallback = std::function<void(void* hudless_resource, void* reactive_mask_resource, void* cmd_buffer)>;

    bool Install(const StreamlineHookConfig& cfg, RotorPassCallback on_rotor_pass);
    void Uninstall();

    void UpdateConfig(const StreamlineHookConfig& cfg) noexcept;
    bool IsInstalled() const noexcept { return installed_.load(std::memory_order_acquire); }
    DlssgRuntimeState QueryRuntimeState() const noexcept;

private:
    std::atomic<bool> installed_{false};
    StreamlineHookConfig cfg_{};
    RotorPassCallback on_rotor_pass_{};
};

} // namespace fpv::cp2077
