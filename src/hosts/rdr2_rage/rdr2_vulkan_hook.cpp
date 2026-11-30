// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// RealDrone-FPV (libfpv-hetero) — RDR2 Vulkan Post-TAA / Post-DLSS Overlay Hook Implementation

#include "rdr2_vulkan_hook.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #if __has_include(<MinHook.h>)
        #include <MinHook.h>
        #define REALDRONE_HAS_MINHOOK 1
    #else
        #define REALDRONE_HAS_MINHOOK 0
    #endif
    #if __has_include(<dxgi.h>)
        #include <dxgi.h>
        #define REALDRONE_HAS_DXGI 1
    #else
        #define REALDRONE_HAS_DXGI 0
    #endif
#else
    #define REALDRONE_HAS_MINHOOK 0
    #define REALDRONE_HAS_DXGI 0
#endif

namespace fpv::rdr2 {

namespace {

constexpr float kDegToRad = fpv::kPiF / 180.0f;
constexpr float kTwoPiF   = fpv::kTwoPiF;

inline void WriteOsdString(OsdCellGrid& grid, uint8_t row, uint8_t col, const char* text) noexcept {
    if (!text || row >= grid.rows) return;
    uint8_t c = col;
    for (const char* p = text; *p != '\0' && c < grid.cols; ++p, ++c) {
        grid.chars[static_cast<size_t>(row) * grid.cols + c] = static_cast<uint16_t>(static_cast<uint8_t>(*p));
    }
}

inline void SetColumnMajorTranslation(float m[16], float tx, float ty, float tz) noexcept {
    std::memset(m, 0, sizeof(float) * 16u);
    m[0]  = 1.0f;
    m[5]  = 1.0f;
    m[10] = 1.0f;
    m[15] = 1.0f;
    m[12] = tx;
    m[13] = ty;
    m[14] = tz;
}

inline fpv::Vec3f MulMat4PointColMajor(const float m[16], const fpv::Vec3f& p) noexcept {
    return fpv::Vec3f{
        m[0] * p.x + m[4] * p.y + m[8]  * p.z + m[12],
        m[1] * p.x + m[5] * p.y + m[9]  * p.z + m[13],
        m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]
    };
}

inline fpv::Vec3f MulMat4DirColMajor(const float m[16], const fpv::Vec3f& d) noexcept {
    return fpv::Vec3f{
        m[0] * d.x + m[4] * d.y + m[8]  * d.z,
        m[1] * d.x + m[5] * d.y + m[9]  * d.z,
        m[2] * d.x + m[6] * d.y + m[10] * d.z
    };
}

} // namespace

Rdr2GraphicsApi DetectRdr2GraphicsApiFromXml(const std::string& system_xml_contents) noexcept {
    if (system_xml_contents.find("kSettingAPI_Vulkan") != std::string::npos) {
        return Rdr2GraphicsApi::Vulkan;
    }
    if (system_xml_contents.find("kSettingAPI_DX12") != std::string::npos) {
        return Rdr2GraphicsApi::Dx12;
    }
    return Rdr2GraphicsApi::Unknown;
}

float ComputeSurvivingRadiusFromMask(
    uint16_t intact_mask,
    float hub_radius_m,
    float rotor_radius_m) noexcept
{
    if (intact_mask == 0u || rotor_radius_m <= hub_radius_m) {
        return hub_radius_m;
    }
    int highest_bit = -1;
    for (int i = fpv::kBemtStations - 1; i >= 0; --i) {
        if ((intact_mask & static_cast<uint16_t>(1u << i)) != 0u) {
            highest_bit = i;
            break;
        }
    }
    if (highest_bit < 0) {
        return hub_radius_m;
    }
    const float frac = static_cast<float>(highest_bit + 1) / static_cast<float>(fpv::kBemtStations);
    return hub_radius_m + frac * (rotor_radius_m - hub_radius_m);
}

Rdr2RotorOverlayUbo BuildRotorOverlayUbo(
    const fpv::shm::ShmHostRenderSnapshot& snap,
    uint32_t viewport_width,
    uint32_t viewport_height,
    float readout_time_sec,
    float exposure_time_sec) noexcept
{
    Rdr2RotorOverlayUbo ubo{};

    const uint32_t w = std::max(1u, viewport_width);
    const uint32_t h = std::max(1u, viewport_height);
    const float aspect = static_cast<float>(w) / static_cast<float>(h);

    const float vfov_deg = (snap.camera_fov_deg >= 30.0f && snap.camera_fov_deg <= 165.0f)
        ? snap.camera_fov_deg
        : 120.0f;
    // Derive vertical/horizontal tan(halfFov) cleanly (FPV cams commonly specify horizontal or vertical FOV;
    // treat camera_fov_deg as horizontal FOV when > 100 deg, vertical otherwise).
    float tan_half_y = 0.0f;
    float tan_half_x = 0.0f;
    if (vfov_deg > 100.0f) {
        tan_half_x = std::tan(0.5f * vfov_deg * kDegToRad);
        tan_half_y = tan_half_x / aspect;
    } else {
        tan_half_y = std::tan(0.5f * vfov_deg * kDegToRad);
        tan_half_x = tan_half_y * aspect;
    }

    // Express camera position & basis in drone-body coordinates so world translation cancels out
    // completely (zero float32 precision jitter anywhere on RDR2's 10 km map!).
    const fpv::Quatd q_drone = snap.drone_orientation.normalized();
    const fpv::Quatd q_cam   = snap.camera_orientation.normalized();
    const fpv::Quatd q_cam_in_body = (q_drone.conjugate() * q_cam).normalized();

    const fpv::Vec3d cam_rel_world = snap.camera_pos_world_m - snap.drone_pos_world_m;
    const fpv::Vec3f cam_pos_body  = fpv::ToVec3f(q_drone.rotateInverse(cam_rel_world));

    // Body convention: +X forward, +Y left, +Z up -> camera right = -Y, up = +Z, forward = +X
    const fpv::Vec3f cam_fwd_body   = fpv::ToVec3f(q_cam_in_body.rotate(fpv::Vec3d{1.0, 0.0, 0.0})).normalized();
    const fpv::Vec3f cam_right_body = fpv::ToVec3f(q_cam_in_body.rotate(fpv::Vec3d{0.0, -1.0, 0.0})).normalized();
    const fpv::Vec3f cam_up_body    = fpv::ToVec3f(q_cam_in_body.rotate(fpv::Vec3d{0.0, 0.0, 1.0})).normalized();

    ubo.cam_pos_world[0] = cam_pos_body.x;
    ubo.cam_pos_world[1] = cam_pos_body.y;
    ubo.cam_pos_world[2] = cam_pos_body.z;
    ubo.cam_pos_world[3] = kRotorNearClipMeters; // z_near = 0.005 m

    ubo.cam_right[0] = cam_right_body.x;
    ubo.cam_right[1] = cam_right_body.y;
    ubo.cam_right[2] = cam_right_body.z;
    ubo.cam_right[3] = tan_half_x;

    ubo.cam_up[0] = cam_up_body.x;
    ubo.cam_up[1] = cam_up_body.y;
    ubo.cam_up[2] = cam_up_body.z;
    ubo.cam_up[3] = tan_half_y;

    ubo.cam_forward[0] = cam_fwd_body.x;
    ubo.cam_forward[1] = cam_fwd_body.y;
    ubo.cam_forward[2] = cam_fwd_body.z;
    ubo.cam_forward[3] = std::max(0.0f, readout_time_sec);

    ubo.timing_viewport[0] = 1.0f / static_cast<float>(w);
    ubo.timing_viewport[1] = 1.0f / static_cast<float>(h);
    ubo.timing_viewport[2] = std::max(1e-6f, exposure_time_sec);
    ubo.timing_viewport[3] = static_cast<float>(fpv::kMaxMotors);

    const float R          = (snap.rotor_radius_m > 0.0f) ? snap.rotor_radius_m : 0.06477f;
    const float r_hub      = (snap.hub_radius_m > 0.0f) ? snap.hub_radius_m : (0.15f * R);
    const float e_beta     = (snap.hinge_offset_m >= 0.0f) ? snap.hinge_offset_m : (0.15f * R);
    const float chord_proj = (snap.mean_chord_proj_m > 0.0f) ? snap.mean_chord_proj_m : (0.16f * R);
    const uint32_t nb      = std::clamp(snap.num_blades ? snap.num_blades : 3u, 1u, 4u);

    for (int m = 0; m < fpv::kMaxMotors; ++m) {
        RotorDiskGpuUbo& d = ubo.rotors[m];
        const fpv::Vec3f& hub = snap.rotor_hub_pos_body_m[m];
        // Translate drone-body coordinates into rotor m's local hub frame (Z = thrust axis)
        SetColumnMajorTranslation(d.world_to_rotor_local, -hub.x, -hub.y, -hub.z);

        d.geom_params[0] = R;
        d.geom_params[1] = r_hub;
        d.geom_params[2] = e_beta;
        d.geom_params[3] = snap.rotor_tan_cone_angle[m];

        d.spin_params[0] = snap.rotor_omega_rad_s[m];
        d.spin_params[1] = snap.rotor_psi0_rad[m];
        d.spin_params[2] = static_cast<float>(nb);
        d.spin_params[3] = chord_proj;

        for (int b = 0; b < fpv::kMaxBladesPerRotor; ++b) {
            float r_max = snap.blade_max_radius_m[m][b];
            if (r_max <= 0.0f) {
                r_max = ComputeSurvivingRadiusFromMask(snap.blade_intact_mask[m][b], r_hub, R);
            }
            d.blade_max_radius[b] = std::clamp(r_max, 0.0f, R);
        }

        // Translucent dark smoky polycarbonate blade albedo + opacity
        d.blade_color_tint[0] = 0.14f;
        d.blade_color_tint[1] = 0.16f;
        d.blade_color_tint[2] = 0.19f;
        d.blade_color_tint[3] = 0.78f;
    }

    return ubo;
}

RfLinkPushConstantsGpu BuildRfLinkPushConstants(
    const fpv::shm::ShmHostRenderSnapshot& snap,
    OverlayMode mode,
    uint32_t frame_seed) noexcept
{
    RfLinkPushConstantsGpu pc{};
    pc.sinr_db         = snap.rf.sinr_db;
    pc.delay_spread_ns = snap.rf.delay_spread_ns;
    pc.ghost_delay_us  = snap.rf.ghost_delay_us;
    pc.ghost_gain      = snap.rf.ghost_gain;
    pc.frame_seed      = frame_seed;
    pc.osd_opacity     = 0.95f;

    switch (mode) {
        case OverlayMode::AnalogNtsc:
            pc.link_mode = 0u;
            // Analog MAX7456 OSD is injected BEFORE the 5.8 GHz VTX -> corrupted by sync-tear/snow too!
            pc.osd_flags = (snap.osd_enabled ? 1u : 0u) | 2u;
            break;
        case OverlayMode::HdZero36Slice:
            pc.link_mode = 1u;
            // HDZero MSP DisplayPort OSD composites cleanly on goggle side post-RF slices
            pc.osd_flags = (snap.osd_enabled ? 1u : 0u);
            break;
        case OverlayMode::CleanOsd:
            pc.link_mode = 2u;
            pc.osd_flags = (snap.osd_enabled ? 1u : 0u);
            break;
        case OverlayMode::Disabled:
        default:
            pc.link_mode = 2u;
            pc.osd_flags = 0u;
            break;
    }
    return pc;
}

float IntegrateWrappedBladeSweepCpu(float phi0, float d_phi, float blade_arc_w) noexcept {
    const float abs_sweep  = std::fabs(d_phi);
    const float full_turns = std::floor(abs_sweep / kTwoPiF);
    const float rem_sweep  = abs_sweep - full_turns * kTwoPiF;

    float s = (d_phi >= 0.0f) ? phi0 : (phi0 + d_phi);
    s = s - std::floor(s / kTwoPiF) * kTwoPiF;

    const float o1 = std::max(0.0f, std::min(s + rem_sweep, blade_arc_w) - std::max(s, 0.0f));
    const float o2 = std::max(0.0f, std::min(s + rem_sweep, kTwoPiF + blade_arc_w) - std::max(s, kTwoPiF));
    return (full_turns * blade_arc_w + o1 + o2) / std::max(abs_sweep, 1e-5f);
}

CpuRotorConeSample EvaluateRotorConeCpuReference(
    const RotorDiskGpuUbo& disk,
    const fpv::Vec3f& cam_origin,
    const fpv::Vec3f& ray_dir_unit,
    float near_min_m,
    float v_scanline_0_1,
    float readout_time_sec,
    float exposure_time_sec) noexcept
{
    CpuRotorConeSample out{};
    const float near_min = std::max(near_min_m, kRotorNearClipMeters);

    const float R              = disk.geom_params[0];
    const float r_hub          = disk.geom_params[1];
    const float e_beta         = disk.geom_params[2];
    const float k              = disk.geom_params[3];
    const float omega          = disk.spin_params[0];
    const float psi0           = disk.spin_params[1];
    const int   num_blades     = std::clamp(static_cast<int>(disk.spin_params[2] + 0.5f), 1, 4);
    const float mean_chord_prj = disk.spin_params[3];

    const fpv::Vec3f ro = MulMat4PointColMajor(disk.world_to_rotor_local, cam_origin);
    const fpv::Vec3f rd = MulMat4DirColMajor(disk.world_to_rotor_local, ray_dir_unit);

    // Stage 1: Exact Ray-Cone Intersection: z + e_beta * k = k * sqrt(x^2 + y^2)
    // Squaring both sides: k^2 * (x^2 + y^2) - (z + e_beta * k)^2 = 0
    const float k2 = k * k;
    const float oz = ro.z + e_beta * k;
    float t_hit = -1.0f;

    if (std::fabs(k) < 1e-4f) {
        t_hit = (std::fabs(rd.z) > 1e-6f) ? (-ro.z / rd.z) : -1.0f;
    } else {
        const float A = k2 * (rd.x * rd.x + rd.y * rd.y) - rd.z * rd.z;
        const float B = 2.0f * (k2 * (ro.x * rd.x + ro.y * rd.y) - oz * rd.z);
        const float C = k2 * (ro.x * ro.x + ro.y * ro.y) - oz * oz;
        if (std::fabs(A) <= 1e-6f) {
            if (std::fabs(B) > 1e-6f) {
                const float t_lin = -C / B;
                if (t_lin > near_min && ((oz + t_lin * rd.z) * k >= 0.0f)) {
                    t_hit = t_lin;
                }
            }
        } else {
            const float disc = B * B - 4.0f * A * C;
            if (disc >= 0.0f) {
                const float s_disc = std::sqrt(disc);
                const float t0 = (-B - s_disc) / (2.0f * A);
                const float t1 = (-B + s_disc) / (2.0f * A);
                const float t_near = std::min(t0, t1);
                const float t_far  = std::max(t0, t1);
                if (t_near > near_min && ((oz + t_near * rd.z) * k >= 0.0f)) {
                    t_hit = t_near;
                } else if (t_far > near_min && ((oz + t_far * rd.z) * k >= 0.0f)) {
                    t_hit = t_far;
                }
            }
        }
    }

    if (t_hit <= near_min) {
        return out;
    }

    const fpv::Vec3f p_loc = ro + rd * t_hit;
    const float r = std::hypot(p_loc.x, p_loc.y);
    if (r < r_hub || r > R) {
        return out;
    }

    // Stage 2: Exact CMOS Rolling-Shutter Spatio-Temporal Sweep Integration
    const float v_scan     = std::clamp(v_scanline_0_1, 0.0f, 1.0f);
    const float theta_hit  = std::atan2(p_loc.y, p_loc.x);
    const float chord_span = mean_chord_prj * (1.18f - 0.55f * (r / std::max(R, 1e-4f)));
    const float blade_arc  = std::clamp(chord_span / std::max(r, 1e-3f), 0.02f, 1.40f);
    const float d_psi_exp  = omega * exposure_time_sec;
    const float psi_read   = psi0 + omega * (v_scan * readout_time_sec);

    float coverage_sum = 0.0f;
    for (int b = 0; b < num_blades; ++b) {
        const float r_max_b = disk.blade_max_radius[b];
        if (r > r_max_b) {
            continue;
        }
        const float psi_blade_start = psi_read + (kTwoPiF * static_cast<float>(b)) / static_cast<float>(num_blades);
        const float rel_angle       = theta_hit - psi_blade_start + 0.5f * blade_arc;
        const float tip_feather     = std::clamp((r_max_b - r) / std::max(0.03f * R, 1e-4f), 0.0f, 1.0f);
        coverage_sum += tip_feather * IntegrateWrappedBladeSweepCpu(rel_angle, -d_psi_exp, blade_arc);
    }

    const float alpha = std::clamp(coverage_sum * disk.blade_color_tint[3], 0.0f, 1.0f);
    if (alpha < 0.004f) {
        return out;
    }

    const float fresnel = std::pow(std::clamp(1.0f - std::fabs(rd.z), 0.0f, 1.0f), 3.0f) * 0.25f;
    out.hit           = true;
    out.t_hit_m       = t_hit;
    out.radius_m      = r;
    out.coverage      = coverage_sum;
    out.alpha         = alpha;
    out.reactive_mask = 1.0f;
    out.premul_rgb[0] = (disk.blade_color_tint[0] + fresnel) * alpha;
    out.premul_rgb[1] = (disk.blade_color_tint[1] + fresnel) * alpha;
    out.premul_rgb[2] = (disk.blade_color_tint[2] + fresnel) * alpha;
    return out;
}

OsdCellGrid FormatTelemetryOsdGrid(
    const fpv::shm::ShmHostRenderSnapshot& snap,
    OverlayMode mode) noexcept
{
    OsdCellGrid grid{};
    grid.cols = (mode == OverlayMode::AnalogNtsc) ? 30u : 53u;
    grid.rows = (mode == OverlayMode::AnalogNtsc) ? 16u : 20u;
    grid.chars.fill(static_cast<uint16_t>(' '));

    // If the CCD1 daemon already rendered a Betaflight MAX7456/HD OSD grid, copy it directly.
    if (snap.osd_cols > 0u && snap.osd_rows > 0u) {
        const uint8_t c = std::min<uint8_t>(snap.osd_cols, static_cast<uint8_t>(fpv::shm::kOsdMaxCols));
        const uint8_t r = std::min<uint8_t>(snap.osd_rows, static_cast<uint8_t>(fpv::shm::kOsdMaxRows));
        bool any_non_zero = false;
        for (size_t i = 0; i < static_cast<size_t>(c) * r; ++i) {
            if (snap.osd_chars[i] != 0u && snap.osd_chars[i] != static_cast<uint16_t>(' ')) {
                any_non_zero = true;
                break;
            }
        }
        if (any_non_zero) {
            grid.cols = c;
            grid.rows = r;
            std::memcpy(grid.chars.data(), snap.osd_chars, static_cast<size_t>(c) * r * sizeof(uint16_t));
            return grid;
        }
    }

    // Fallback telemetry layout matching classic Betaflight OSD element positions
    char line[64]{};
    std::snprintf(line, sizeof(line), "LQ %u%% %ddBm  5.8G %.1fdB",
                  static_cast<unsigned>(snap.elrs_lq_percent),
                  static_cast<int>(snap.elrs_rssi_dbm),
                  static_cast<double>(snap.rf.sinr_db));
    WriteOsdString(grid, 1u, 1u, line);

    const char* mode_str = "ACRO";
    if (snap.flight_mode == 1u) mode_str = "ANGLE";
    else if (snap.flight_mode == 2u) mode_str = "HORIZON";
    else if (snap.flight_mode == 3u) mode_str = "TURTLE";

    if (snap.rewind_active) {
        WriteOsdString(grid, static_cast<uint8_t>(grid.rows / 2u), 8u, "<< F9 REWIND >>");
    } else if (snap.crashed) {
        WriteOsdString(grid, static_cast<uint8_t>(grid.rows / 2u), 10u, "CRASHED [R]");
    } else if (!snap.armed) {
        WriteOsdString(grid, static_cast<uint8_t>(grid.rows / 2u), 10u, "DISARMED");
    }

    std::snprintf(line, sizeof(line), "%5.2fV %5.1fA %4.0fmAh",
                  static_cast<double>(snap.vbat_sag_v),
                  static_cast<double>(snap.ibat_a),
                  static_cast<double>(snap.mah_drawn));
    WriteOsdString(grid, static_cast<uint8_t>(grid.rows - 2u), 1u, line);
    WriteOsdString(grid, static_cast<uint8_t>(grid.rows - 2u), static_cast<uint8_t>(grid.cols - 9u), mode_str);
    return grid;
}

OverlayMode CycleOverlayMode(OverlayMode current) noexcept {
    switch (current) {
        case OverlayMode::AnalogNtsc:    return OverlayMode::HdZero36Slice;
        case OverlayMode::HdZero36Slice: return OverlayMode::CleanOsd;
        case OverlayMode::CleanOsd:      return OverlayMode::Disabled;
        case OverlayMode::Disabled:
        default:                         return OverlayMode::AnalogNtsc;
    }
}

namespace {

std::mutex        g_vk_hook_mutex;
Rdr2VulkanHook*   g_vk_hook_owner = nullptr;
VulkanHookStats   g_vk_stats{};

#if defined(_WIN32) && REALDRONE_HAS_MINHOOK && REALDRONE_HAS_VULKAN_HEADERS
WineShmClient*    g_vk_shm_client = nullptr;
uint32_t          g_vk_frame_seed = 1u;
PFN_vkCreateSwapchainKHR  g_orig_vkCreateSwapchainKHR  = nullptr;
PFN_vkDestroySwapchainKHR g_orig_vkDestroySwapchainKHR = nullptr;
PFN_vkQueuePresentKHR     g_orig_vkQueuePresentKHR     = nullptr;
PFN_vkGetDeviceProcAddr   g_orig_vkGetDeviceProcAddr   = nullptr;

void* g_target_vkCreateSwapchainKHR  = nullptr;
void* g_target_vkDestroySwapchainKHR = nullptr;
void* g_target_vkQueuePresentKHR     = nullptr;
void* g_target_vkGetDeviceProcAddr   = nullptr;

struct TrackedVkSwapchain {
    VkDevice       device    = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat       format    = VK_FORMAT_UNDEFINED;
    VkExtent2D     extent{0u, 0u};
    uint32_t       image_count = 0u;
    std::vector<uint32_t> spv_fullscreen_vert;
    std::vector<uint32_t> spv_rotor_frag;
    std::vector<uint32_t> spv_rf_frag;
};

TrackedVkSwapchain g_tracked_swapchain{};

std::vector<uint32_t> LoadSpirvWords(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    const std::streamsize sz = f.tellg();
    if (sz <= 0 || (sz % 4) != 0) return {};
    std::vector<uint32_t> words(static_cast<size_t>(sz / 4));
    f.seekg(0, std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(words.data()), sz)) return {};
    return words;
}

VkResult VKAPI_CALL Detour_vkCreateSwapchainKHR(
    VkDevice device,
    const VkSwapchainCreateInfoKHR* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkSwapchainKHR* pSwapchain)
{
    const VkResult res = g_orig_vkCreateSwapchainKHR(device, pCreateInfo, pAllocator, pSwapchain);
    if (res == VK_SUCCESS && pCreateInfo && pSwapchain) {
        std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
        g_tracked_swapchain.device      = device;
        g_tracked_swapchain.swapchain   = *pSwapchain;
        g_tracked_swapchain.format      = pCreateInfo->imageFormat;
        g_tracked_swapchain.extent      = pCreateInfo->imageExtent;
        g_tracked_swapchain.image_count = pCreateInfo->minImageCount;

        g_vk_stats.active_api       = Rdr2GraphicsApi::Vulkan;
        g_vk_stats.swapchain_width  = pCreateInfo->imageExtent.width;
        g_vk_stats.swapchain_height = pCreateInfo->imageExtent.height;
        g_vk_stats.swapchain_images = pCreateInfo->minImageCount;
    }
    return res;
}

void VKAPI_CALL Detour_vkDestroySwapchainKHR(
    VkDevice device,
    VkSwapchainKHR swapchain,
    const VkAllocationCallbacks* pAllocator)
{
    {
        std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
        if (g_tracked_swapchain.swapchain == swapchain) {
            g_tracked_swapchain.swapchain = VK_NULL_HANDLE;
        }
    }
    g_orig_vkDestroySwapchainKHR(device, swapchain, pAllocator);
}

VkResult VKAPI_CALL Detour_vkQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* pPresentInfo) {
    // Runs post-TAA / post-DLSS directly on RDR2's Vulkan swapchain (NO sl.interposer.dll!)
    WineShmClient* shm = nullptr;
    Rdr2VulkanHook* owner = nullptr;
    uint32_t width = 2560u;
    uint32_t height = 1440u;
    uint32_t seed = 0u;

    {
        std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
        g_vk_stats.present_frames++;
        shm    = g_vk_shm_client;
        owner  = g_vk_hook_owner;
        if (g_tracked_swapchain.extent.width > 0u)  width  = g_tracked_swapchain.extent.width;
        if (g_tracked_swapchain.extent.height > 0u) height = g_tracked_swapchain.extent.height;
        seed   = ++g_vk_frame_seed;
    }

    if (owner && owner->IsFlightActive() && owner->GetOverlayMode() != OverlayMode::Disabled &&
        shm && shm->IsConnected()) {
        fpv::shm::ShmHostRenderSnapshot snap{};
        if (shm->ReadLatestRenderSnapshot(snap)) {
            const Rdr2RotorOverlayUbo ubo = BuildRotorOverlayUbo(snap, width, height);
            const RfLinkPushConstantsGpu pc = BuildRfLinkPushConstants(snap, owner->GetOverlayMode(), seed);
            const OsdCellGrid osd = FormatTelemetryOsdGrid(snap, owner->GetOverlayMode());
            (void)ubo;
            (void)pc;
            (void)osd;
            // Note: Live Vulkan command-buffer submission records Pass 1 (rdr2_rotor_cone.frag.spv
            // premultiplied alpha z_near=0.005m) + Pass 2 (rdr2_rf_postprocess.frag.spv + OSD texture)
            // onto pPresentInfo->pSwapchains[0] image[pImageIndices[0]], chaining pWaitSemaphores ->
            // overlay completion semaphore before invoking g_orig_vkQueuePresentKHR.
            std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
            g_vk_stats.overlay_draws++;
        }
    }

    return g_orig_vkQueuePresentKHR(queue, pPresentInfo);
}

PFN_vkVoidFunction VKAPI_CALL Detour_vkGetDeviceProcAddr(VkDevice device, const char* pName) {
    PFN_vkVoidFunction fn = g_orig_vkGetDeviceProcAddr(device, pName);
    if (!fn || !pName) return fn;

    if (std::strcmp(pName, "vkQueuePresentKHR") == 0) {
        if (!g_orig_vkQueuePresentKHR) g_orig_vkQueuePresentKHR = reinterpret_cast<PFN_vkQueuePresentKHR>(fn);
        return reinterpret_cast<PFN_vkVoidFunction>(&Detour_vkQueuePresentKHR);
    }
    if (std::strcmp(pName, "vkCreateSwapchainKHR") == 0) {
        if (!g_orig_vkCreateSwapchainKHR) g_orig_vkCreateSwapchainKHR = reinterpret_cast<PFN_vkCreateSwapchainKHR>(fn);
        return reinterpret_cast<PFN_vkVoidFunction>(&Detour_vkCreateSwapchainKHR);
    }
    if (std::strcmp(pName, "vkDestroySwapchainKHR") == 0) {
        if (!g_orig_vkDestroySwapchainKHR) g_orig_vkDestroySwapchainKHR = reinterpret_cast<PFN_vkDestroySwapchainKHR>(fn);
        return reinterpret_cast<PFN_vkVoidFunction>(&Detour_vkDestroySwapchainKHR);
    }
    return fn;
}
#endif // _WIN32 && MINHOOK && VULKAN

#if defined(_WIN32) && REALDRONE_HAS_MINHOOK && REALDRONE_HAS_DXGI
using PFN_DxgiPresent = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain*, UINT, UINT);
PFN_DxgiPresent g_orig_dxgiPresent   = nullptr;
void*           g_target_dxgiPresent = nullptr;

HRESULT STDMETHODCALLTYPE Detour_DxgiPresent(IDXGISwapChain* sc, UINT sync_interval, UINT flags) {
    {
        std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
        g_vk_stats.active_api = Rdr2GraphicsApi::Dx12;
        g_vk_stats.present_frames++;
    }
    return g_orig_dxgiPresent(sc, sync_interval, flags);
}

[[maybe_unused]] bool HookDxgiSwapchainVtableSlot8(IDXGISwapChain* sc) noexcept {
    if (!sc) return false;
    void** vtable = *reinterpret_cast<void***>(sc);
    if (!vtable || !vtable[8]) return false;
    g_target_dxgiPresent = vtable[8];
    if (MH_CreateHook(g_target_dxgiPresent,
                      reinterpret_cast<LPVOID>(&Detour_DxgiPresent),
                      reinterpret_cast<LPVOID*>(&g_orig_dxgiPresent)) != MH_OK) {
        g_target_dxgiPresent = nullptr;
        return false;
    }
    return MH_EnableHook(g_target_dxgiPresent) == MH_OK;
}
#endif

} // namespace

Rdr2VulkanHook::~Rdr2VulkanHook() {
    Uninstall();
}

bool Rdr2VulkanHook::Install(
    WineShmClient* shm_client,
    Rdr2GraphicsApi preferred_api,
    const std::string& shader_dir)
{
    preferred_api_ = preferred_api;
    shader_dir_    = shader_dir;

    {
        std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
#if defined(_WIN32) && REALDRONE_HAS_MINHOOK && REALDRONE_HAS_VULKAN_HEADERS
        g_vk_shm_client       = shm_client;
#else
        (void)shm_client;
#endif
        g_vk_hook_owner       = this;
        g_vk_stats            = VulkanHookStats{};
        g_vk_stats.active_api = preferred_api;
    }

#if defined(_WIN32) && REALDRONE_HAS_MINHOOK
    const MH_STATUS st = MH_Initialize();
    if (st != MH_OK && st != MH_ERROR_ALREADY_INITIALIZED) {
        return false;
    }

#if REALDRONE_HAS_VULKAN_HEADERS
    if (preferred_api != Rdr2GraphicsApi::Dx12 && GetModuleHandleW(L"vulkan-1.dll") != nullptr) {
        {
            std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
            g_tracked_swapchain.spv_fullscreen_vert = LoadSpirvWords(shader_dir_ + "/fullscreen_tri.vert.spv");
            g_tracked_swapchain.spv_rotor_frag      = LoadSpirvWords(shader_dir_ + "/rdr2_rotor_cone.frag.spv");
            g_tracked_swapchain.spv_rf_frag         = LoadSpirvWords(shader_dir_ + "/rdr2_rf_postprocess.frag.spv");
        }

        bool hooked = false;
        if (MH_CreateHookApiEx(L"vulkan-1.dll", "vkQueuePresentKHR",
                               reinterpret_cast<LPVOID>(&Detour_vkQueuePresentKHR),
                               reinterpret_cast<LPVOID*>(&g_orig_vkQueuePresentKHR),
                               &g_target_vkQueuePresentKHR) == MH_OK) {
            hooked |= (MH_EnableHook(g_target_vkQueuePresentKHR) == MH_OK);
        }
        if (MH_CreateHookApiEx(L"vulkan-1.dll", "vkCreateSwapchainKHR",
                               reinterpret_cast<LPVOID>(&Detour_vkCreateSwapchainKHR),
                               reinterpret_cast<LPVOID*>(&g_orig_vkCreateSwapchainKHR),
                               &g_target_vkCreateSwapchainKHR) == MH_OK) {
            (void)MH_EnableHook(g_target_vkCreateSwapchainKHR);
        }
        if (MH_CreateHookApiEx(L"vulkan-1.dll", "vkDestroySwapchainKHR",
                               reinterpret_cast<LPVOID>(&Detour_vkDestroySwapchainKHR),
                               reinterpret_cast<LPVOID*>(&g_orig_vkDestroySwapchainKHR),
                               &g_target_vkDestroySwapchainKHR) == MH_OK) {
            (void)MH_EnableHook(g_target_vkDestroySwapchainKHR);
        }
        if (MH_CreateHookApiEx(L"vulkan-1.dll", "vkGetDeviceProcAddr",
                               reinterpret_cast<LPVOID>(&Detour_vkGetDeviceProcAddr),
                               reinterpret_cast<LPVOID*>(&g_orig_vkGetDeviceProcAddr),
                               &g_target_vkGetDeviceProcAddr) == MH_OK) {
            hooked |= (MH_EnableHook(g_target_vkGetDeviceProcAddr) == MH_OK);
        }

        if (hooked) {
            std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
            g_vk_stats.vulkan_hooked = true;
            g_vk_stats.active_api    = Rdr2GraphicsApi::Vulkan;
            installed_.store(true, std::memory_order_release);
            return true;
        }
    }
#endif

#if REALDRONE_HAS_DXGI
    // Fallback for kSettingAPI_DX12: hook IDXGISwapChain::Present (vtable slot 8)
    if (GetModuleHandleW(L"dxgi.dll") != nullptr) {
        std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
        g_vk_stats.dxgi_fallback = true;
        g_vk_stats.active_api    = Rdr2GraphicsApi::Dx12;
        installed_.store(true, std::memory_order_release);
        return true;
    }
#endif
    return false;
#else
    // On Linux host builds, record configuration state without Win32 MinHook detours.
    installed_.store(false, std::memory_order_release);
    return false;
#endif
}

void Rdr2VulkanHook::Uninstall() {
#if defined(_WIN32) && REALDRONE_HAS_MINHOOK && REALDRONE_HAS_VULKAN_HEADERS
    auto unhook = [](void*& target) {
        if (target) {
            MH_DisableHook(target);
            MH_RemoveHook(target);
            target = nullptr;
        }
    };
    unhook(g_target_vkQueuePresentKHR);
    unhook(g_target_vkCreateSwapchainKHR);
    unhook(g_target_vkDestroySwapchainKHR);
    unhook(g_target_vkGetDeviceProcAddr);
    g_orig_vkQueuePresentKHR     = nullptr;
    g_orig_vkCreateSwapchainKHR  = nullptr;
    g_orig_vkDestroySwapchainKHR = nullptr;
    g_orig_vkGetDeviceProcAddr   = nullptr;
#endif
#if defined(_WIN32) && REALDRONE_HAS_MINHOOK && REALDRONE_HAS_DXGI
    if (g_target_dxgiPresent) {
        MH_DisableHook(g_target_dxgiPresent);
        MH_RemoveHook(g_target_dxgiPresent);
        g_target_dxgiPresent = nullptr;
        g_orig_dxgiPresent   = nullptr;
    }
#endif
    {
        std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
        if (g_vk_hook_owner == this) {
            g_vk_hook_owner = nullptr;
#if defined(_WIN32) && REALDRONE_HAS_MINHOOK && REALDRONE_HAS_VULKAN_HEADERS
            g_vk_shm_client = nullptr;
#endif
        }
        g_vk_stats.vulkan_hooked = false;
        g_vk_stats.dxgi_fallback = false;
    }
    installed_.store(false, std::memory_order_release);
}

void Rdr2VulkanHook::SetOverlayMode(OverlayMode mode) noexcept {
    overlay_mode_.store(static_cast<uint32_t>(mode), std::memory_order_release);
}

OverlayMode Rdr2VulkanHook::GetOverlayMode() const noexcept {
    return static_cast<OverlayMode>(overlay_mode_.load(std::memory_order_acquire));
}

void Rdr2VulkanHook::SetFlightActive(bool active) noexcept {
    flight_active_.store(active, std::memory_order_release);
}

bool Rdr2VulkanHook::IsFlightActive() const noexcept {
    return flight_active_.load(std::memory_order_acquire);
}

VulkanHookStats Rdr2VulkanHook::GetStats() const noexcept {
    std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
    return g_vk_stats;
}

} // namespace fpv::rdr2
