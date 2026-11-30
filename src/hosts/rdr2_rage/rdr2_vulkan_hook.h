// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// RealDrone-FPV (libfpv-hetero) — RDR2 Vulkan Post-TAA / Post-DLSS Overlay Hook (Stage 2)
//
// Targets RDR2.exe 1.0.1491.50 kSettingAPI_Vulkan (2560x1440 @ 144 Hz, TAA High, direct
// nvngx_dlss.dll, NO sl.interposer.dll dependency!).
// Detours vulkan-1.dll vkQueuePresentKHR + vkCreateSwapchainKHR via MinHook (with DXGI
// IDXGISwapChain::Present fallback for DX12) to composite:
//   Pass 1: z_near = 0.005 m two-stage CMOS rolling-shutter rotor cone (post-TAA, zero ghosting)
//   Pass 2: 5.8 GHz Analog NTSC / HDZero 36-slice RF link shader + MAX7456/HD OSD

#pragma once

#include "libfpv_hetero/shm_protocol.h"
#include "rdr2_world_streamer.h"
#include "wine_shm_client.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#if defined(REALDRONE_WITH_VULKAN) || __has_include(<vulkan/vulkan.h>)
    #define REALDRONE_HAS_VULKAN_HEADERS 1
    #include <vulkan/vulkan.h>
#else
    #define REALDRONE_HAS_VULKAN_HEADERS 0
#endif

namespace fpv::rdr2 {

inline constexpr float kRotorNearClipMeters = 0.005f; // z_near = 5 mm close-up prop clearance

enum class Rdr2GraphicsApi : uint8_t {
    Unknown = 0,
    Vulkan  = 1, // kSettingAPI_Vulkan (primary verified RDR2 target)
    Dx12    = 2  // kSettingAPI_DX12 (DXGI fallback)
};

enum class OverlayMode : uint8_t {
    AnalogNtsc    = 0, // 5.8 GHz Analog NTSC/PAL sync-tear, ghost, FM sparkle, chroma loss + MAX7456 OSD
    HdZero36Slice = 1, // 5.8 GHz HDZero 36 progressive scanline slices + HD OSD
    CleanOsd      = 2, // Zero RF corruption + clean HD OSD + rolling-shutter rotors
    Disabled      = 3  // Overlay bypassed
};

// Swapchain transfer-function encoding used to prevent double-gamma / washed-out blacks / HDR clipping.
enum class SwapchainColorEncoding : uint32_t {
    UnormSrgbEncoded = 0u, // UNORM SDR buffer storing sRGB-encoded pixels (e.g. B8G8R8A8_UNORM)
    HardwareSrgb     = 1u, // Hardware _SRGB buffer (e.g. B8G8R8A8_SRGB, auto EOTF/OETF)
    Hdr10Pq          = 2u, // HDR10 ST.2084 PQ (A2B10G10R10_UNORM + VK_COLOR_SPACE_HDR10_ST2084_EXT)
    HdrScRgbLinear   = 3u  // HDR scRGB linear FP16 (R16G16B16A16_SFLOAT, 1.0 = 80 nits)
};

// Exact std140 mirror of RotorDiskGpu in shaders/rdr2_rotor_cone.frag
struct alignas(16) RotorDiskGpuUbo {
    float world_to_rotor_local[16]; // Column-major 4x4 matrix (camera/body space -> rotor hub space)
    float geom_params[4];           // [R, r_hub, e_beta, tan(beta_0)]
    float spin_params[4];           // [omega_rad_s, psi0_rad, num_blades, mean_chord_proj]
    float blade_max_radius[4];      // Surviving radius r_max[0..3] from uint16_t intact_mask[m][b]
    float blade_color_tint[4];      // Linear polycarbonate albedo (rgb) + base opacity (a)
};
static_assert(sizeof(RotorDiskGpuUbo) == 128, "RotorDiskGpuUbo must match std140 128-byte layout");

// Exact std140 mirror of Rdr2RotorOverlayUBO in shaders/rdr2_rotor_cone.frag
struct alignas(16) Rdr2RotorOverlayUbo {
    float           cam_pos_world[4];   // xyz = camera pos in body frame, w = nearClipMeters (>= 0.005)
    float           cam_right[4];       // xyz = camera right in body frame, w = tanHalfFovX
    float           cam_up[4];          // xyz = camera up in body frame, w = tanHalfFovY
    float           cam_forward[4];     // xyz = camera forward in body frame, w = readoutTimeSec
    float           timing_viewport[4]; // xy = invViewportSize, z = exposureTimeSec, w = activeRotorCount
    float           color_params[4];    // x = SwapchainColorEncoding, y = hdrPaperWhiteNits, zw = reserved
    RotorDiskGpuUbo rotors[4];
};
static_assert(sizeof(Rdr2RotorOverlayUbo) == 96 + 4 * 128,
              "Rdr2RotorOverlayUbo must match std140 layout of rdr2_rotor_cone.frag");

// Exact push-constant mirror of RfLinkPushConstants in shaders/rdr2_rf_postprocess.frag
struct RfLinkPushConstantsGpu {
    float    sinr_db         = 25.0f;
    float    delay_spread_ns = 0.0f;
    float    ghost_delay_us  = 0.0f;
    float    ghost_gain      = 0.0f;
    uint32_t link_mode       = 0u; // 0 = Analog NTSC, 1 = HDZero 36-slice, 2 = Clean pass-through
    uint32_t frame_seed      = 0u;
    uint32_t osd_flags       = 1u; // bit 0: OSD enable, bit 1: OSD pre-RF, bits 2..3: SwapchainColorEncoding
    float    osd_opacity     = 1.0f;
};
static_assert(sizeof(RfLinkPushConstantsGpu) == 32,
              "RfLinkPushConstantsGpu must be exact 32-byte push constant block");

struct CpuRotorConeSample {
    bool  hit           = false;
    float t_hit_m       = -1.0f;
    float radius_m      = 0.0f;
    float coverage      = 0.0f;
    float alpha         = 0.0f;
    float reactive_mask = 0.0f; // 1.0f on visible rotor pixels (matches SV_Target1)
    float premul_rgb[3]{};
};

struct OsdCellGrid {
    uint8_t cols = 30u;
    uint8_t rows = 16u;
    std::array<uint16_t, fpv::shm::kOsdMaxCells> chars{};
};

struct VulkanHookStats {
    Rdr2GraphicsApi active_api       = Rdr2GraphicsApi::Unknown;
    uint32_t        swapchain_width  = 0u;
    uint32_t        swapchain_height = 0u;
    uint32_t        swapchain_images = 0u;
    uint64_t        present_frames   = 0ULL;
    uint64_t        overlay_draws    = 0ULL;
    bool            vulkan_hooked    = false;
    bool            pipeline_ready   = false;
    bool            dxgi_fallback    = false;
};

// Parses RDR2's Documents/.../Settings/system.xml to detect kSettingAPI_Vulkan vs kSettingAPI_DX12.
Rdr2GraphicsApi DetectRdr2GraphicsApiFromXml(const std::string& system_xml_contents) noexcept;

#if REALDRONE_HAS_VULKAN_HEADERS
// Classifies a Vulkan swapchain (VkFormat, VkColorSpaceKHR) so shaders composite without double-gamma or HDR clipping.
SwapchainColorEncoding ClassifySwapchainColorEncoding(
    VkFormat format,
    VkColorSpaceKHR color_space = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) noexcept;
#endif

// Estimates LiPo/LiHV series cell count (1S..12S) from pack OCV/sag voltage for Betaflight per-cell OSD & LOW BATT.
uint32_t EstimateLipoCellCount(float vbat_ocv_v, float vbat_sag_v) noexcept;

// Computes surviving outer blade radius [m] from 16-station __mmask16 damage bitmask.
float ComputeSurvivingRadiusFromMask(
    uint16_t intact_mask,
    float hub_radius_m,
    float rotor_radius_m) noexcept;

// Builds the std140 Vulkan rotor overlay UBO from a lock-free ShmHostRenderSnapshot.
Rdr2RotorOverlayUbo BuildRotorOverlayUbo(
    const fpv::shm::ShmHostRenderSnapshot& snap,
    uint32_t viewport_width,
    uint32_t viewport_height,
    float readout_time_sec = 0.0083f,
    float exposure_time_sec = 0.0010f,
    SwapchainColorEncoding color_encoding = SwapchainColorEncoding::UnormSrgbEncoded,
    float hdr_paper_white_nits = 203.0f) noexcept;

// Builds push constants for shaders/rdr2_rf_postprocess.frag from RF channel telemetry & overlay mode.
RfLinkPushConstantsGpu BuildRfLinkPushConstants(
    const fpv::shm::ShmHostRenderSnapshot& snap,
    OverlayMode mode,
    uint32_t frame_seed,
    SwapchainColorEncoding color_encoding = SwapchainColorEncoding::UnormSrgbEncoded) noexcept;

// Exact C++20 analytical mirror of IntegrateWrappedBladeSweep in HLSL & GLSL shaders.
float IntegrateWrappedBladeSweepCpu(float phi0, float d_phi, float blade_arc_w) noexcept;

// Exact C++20 reference evaluator of Stage-1 ray-cone + Stage-2 CMOS rolling-shutter sweep.
CpuRotorConeSample EvaluateRotorConeCpuReference(
    const RotorDiskGpuUbo& disk,
    const fpv::Vec3f& cam_origin,
    const fpv::Vec3f& ray_dir_unit,
    float near_min_m,
    float v_scanline_0_1,
    float readout_time_sec,
    float exposure_time_sec) noexcept;

// Populates MAX7456 / HD OSD character buffer from snapshot (honors daemon osd_chars or formats HUD).
OsdCellGrid FormatTelemetryOsdGrid(
    const fpv::shm::ShmHostRenderSnapshot& snap,
    OverlayMode mode) noexcept;

// Rasterizes an OsdCellGrid into a crisp outlined RGBA8 bitmap (width = cols*8, height = rows*12).
void RasterizeOsdGridToRgba(
    const OsdCellGrid& grid,
    std::vector<uint8_t>& out_rgba,
    uint32_t& out_width,
    uint32_t& out_height);

// Cycles F8 overlay modes: AnalogNtsc -> HdZero36Slice -> CleanOsd -> Disabled -> AnalogNtsc.
OverlayMode CycleOverlayMode(OverlayMode current) noexcept;

// Vulkan vkQueuePresentKHR / vkCreateSwapchainKHR MinHook manager (with DXGI fallback).
class Rdr2VulkanHook {
public:
    Rdr2VulkanHook() = default;
    ~Rdr2VulkanHook();

    Rdr2VulkanHook(const Rdr2VulkanHook&) = delete;
    Rdr2VulkanHook& operator=(const Rdr2VulkanHook&) = delete;

    // Installs vulkan-1.dll hooks (primary) or DXGI Present fallback if preferred_api == Dx12.
    // Safe to call early from DllMain (with shm_client == nullptr) and bind SHM later via BindShmClient().
    bool Install(
        WineShmClient* shm_client,
        Rdr2GraphicsApi preferred_api = Rdr2GraphicsApi::Vulkan,
        const std::string& shader_dir = "realdrone_shaders");
    void BindShmClient(WineShmClient* shm_client) noexcept;
    void Uninstall();

    void        SetOverlayMode(OverlayMode mode) noexcept;
    OverlayMode GetOverlayMode() const noexcept;
    void        SetFlightActive(bool active) noexcept;
    bool        IsFlightActive() const noexcept;

    VulkanHookStats GetStats() const noexcept;

private:
    std::atomic<bool>     installed_{false};
    std::atomic<uint32_t> overlay_mode_{static_cast<uint32_t>(OverlayMode::AnalogNtsc)};
    std::atomic<bool>     flight_active_{false};
    Rdr2GraphicsApi       preferred_api_ = Rdr2GraphicsApi::Vulkan;
    std::string           shader_dir_;
};

// =============================================================================
// Hotkey & ASI Host Controller (Implemented in asi_main.cpp; testable on Linux)
// =============================================================================
namespace vkeys {
    inline constexpr uint32_t kF7 = 0x76u; // Launch / toggle FPV flight
    inline constexpr uint32_t kF8 = 0x77u; // Cycle RF / OSD overlay mode
    inline constexpr uint32_t kF9 = 0x78u; // Instant Rewind (press/hold + release)
    inline constexpr uint32_t kR  = 0x52u; // Respawn quad at launch anchor
    inline constexpr uint32_t kF  = 0x46u; // Pilot-return / recall (CLEAR_FOCUS)
} // namespace vkeys

struct HotkeyActionSummary {
    bool toggled_flight = false;
    bool cycled_overlay = false;
    bool rewind_started = false;
    bool rewind_ended   = false;
    bool respawned      = false;
    bool recalled_pilot = false;
};

// Portable keyboard dispatcher wired to Rdr2WorldStreamer + Rdr2VulkanHook + WineShmClient.
HotkeyActionSummary DispatchRdr2HotkeyEvent(
    uint32_t vk_code,
    bool is_key_up,
    bool was_down_before,
    Rdr2WorldStreamer& streamer,
    Rdr2VulkanHook& hook,
    WineShmClient* shm,
    float rewind_seconds = 5.0f);

} // namespace fpv::rdr2
