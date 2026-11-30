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

inline void WriteOsdCentered(OsdCellGrid& grid, uint8_t row, const char* text) noexcept {
    if (!text || row >= grid.rows) return;
    const size_t len = std::strlen(text);
    const uint8_t col = (len < grid.cols) ? static_cast<uint8_t>((grid.cols - len) / 2u) : 0u;
    WriteOsdString(grid, row, col, text);
}

inline void WriteOsdRightAligned(OsdCellGrid& grid, uint8_t row, uint8_t right_margin, const char* text) noexcept {
    if (!text || row >= grid.rows) return;
    const size_t len = std::strlen(text);
    const size_t end = (grid.cols > right_margin) ? static_cast<size_t>(grid.cols - right_margin) : 0u;
    const uint8_t col = (len <= end) ? static_cast<uint8_t>(end - len) : 0u;
    WriteOsdString(grid, row, col, text);
}

inline float SmoothStepF(float edge0, float edge1, float x) noexcept {
    const float t = std::clamp((x - edge0) / std::max(edge1 - edge0, 1e-6f), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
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

#if REALDRONE_HAS_VULKAN_HEADERS
SwapchainColorEncoding ClassifySwapchainColorEncoding(
    VkFormat format,
    VkColorSpaceKHR color_space) noexcept
{
    switch (format) {
        case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_B8G8R8A8_SRGB:
        case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
            return SwapchainColorEncoding::HardwareSrgb;
        case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R32G32B32A32_SFLOAT:
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
            return SwapchainColorEncoding::HdrScRgbLinear;
        default:
            break;
    }
    if (color_space == VK_COLOR_SPACE_HDR10_ST2084_EXT) {
        return SwapchainColorEncoding::Hdr10Pq;
    }
    if (color_space == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT ||
        color_space == VK_COLOR_SPACE_BT709_LINEAR_EXT ||
        color_space == VK_COLOR_SPACE_BT2020_LINEAR_EXT) {
        return SwapchainColorEncoding::HdrScRgbLinear;
    }
    return SwapchainColorEncoding::UnormSrgbEncoded;
}
#endif

uint32_t EstimateLipoCellCount(float vbat_ocv_v, float vbat_sag_v) noexcept {
    const float v_ref = (vbat_ocv_v > 0.5f) ? vbat_ocv_v : vbat_sag_v;
    if (v_ref <= 0.5f) {
        return 0u;
    }
    if (v_ref <= 4.55f)  return 1u; // 1S LiPo / LiHV whoop (3.0..4.35V)
    if (v_ref <= 8.90f)  return 2u; // 2S
    if (v_ref <= 13.10f) return 3u; // 3S
    if (v_ref <= 17.60f) return 4u; // 4S (12.8..17.4V)
    if (v_ref <= 26.50f) return 6u; // 6S freestyle (18.0..26.1V — avoids sagged 6S misreading as 5S)
    return std::clamp(static_cast<uint32_t>(std::ceil(v_ref / 4.35f)), 1u, 12u);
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
    float exposure_time_sec,
    SwapchainColorEncoding color_encoding,
    float hdr_paper_white_nits) noexcept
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

    ubo.color_params[0] = static_cast<float>(static_cast<uint32_t>(color_encoding));
    ubo.color_params[1] = (hdr_paper_white_nits > 10.0f) ? hdr_paper_white_nits : 203.0f;
    ubo.color_params[2] = 0.0f;
    ubo.color_params[3] = 0.0f;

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

        // Translucent dark smoky polycarbonate blade albedo in LINEAR optical space + base opacity
        // (sRGB equivalent ~ (0.16, 0.17, 0.20) before Fresnel rim specular; prevents washout on _SRGB!)
        d.blade_color_tint[0] = 0.022f;
        d.blade_color_tint[1] = 0.026f;
        d.blade_color_tint[2] = 0.034f;
        d.blade_color_tint[3] = 0.78f;
    }

    return ubo;
}

RfLinkPushConstantsGpu BuildRfLinkPushConstants(
    const fpv::shm::ShmHostRenderSnapshot& snap,
    OverlayMode mode,
    uint32_t frame_seed,
    SwapchainColorEncoding color_encoding) noexcept
{
    RfLinkPushConstantsGpu pc{};
    pc.sinr_db         = snap.rf.sinr_db;
    pc.delay_spread_ns = snap.rf.delay_spread_ns;
    pc.ghost_delay_us  = snap.rf.ghost_delay_us;
    pc.ghost_gain      = snap.rf.ghost_gain;
    pc.frame_seed      = frame_seed;
    pc.osd_opacity     = 0.95f;

    const uint32_t color_bits = (static_cast<uint32_t>(color_encoding) & 3u) << 2u;

    switch (mode) {
        case OverlayMode::AnalogNtsc:
            pc.link_mode = 0u;
            // Analog MAX7456 OSD is injected BEFORE the 5.8 GHz VTX -> corrupted by sync-tear/snow too!
            pc.osd_flags = (snap.osd_enabled ? 1u : 0u) | 2u | color_bits;
            break;
        case OverlayMode::HdZero36Slice:
            pc.link_mode = 1u;
            // HDZero MSP DisplayPort OSD composites cleanly on goggle side post-RF slices
            pc.osd_flags = (snap.osd_enabled ? 1u : 0u) | color_bits;
            break;
        case OverlayMode::CleanOsd:
            pc.link_mode = 2u;
            pc.osd_flags = (snap.osd_enabled ? 1u : 0u) | color_bits;
            break;
        case OverlayMode::Disabled:
        default:
            pc.link_mode = 2u;
            pc.osd_flags = color_bits;
            break;
    }
    return pc;
}

float IntegrateWrappedBladeSweepCpu(float phi0, float d_phi, float blade_arc_w) noexcept {
    const float abs_sweep = std::fabs(d_phi);
    if (abs_sweep < 1e-5f) {
        const float s0 = phi0 - std::floor(phi0 / kTwoPiF) * kTwoPiF;
        return (s0 <= blade_arc_w) ? 1.0f : 0.0f;
    }
    const float full_turns = std::floor(abs_sweep / kTwoPiF);
    const float rem_sweep  = abs_sweep - full_turns * kTwoPiF;

    float s = (d_phi >= 0.0f) ? phi0 : (phi0 + d_phi);
    s = s - std::floor(s / kTwoPiF) * kTwoPiF;

    const float o1 = std::max(0.0f, std::min(s + rem_sweep, blade_arc_w) - std::max(s, 0.0f));
    const float o2 = std::max(0.0f, std::min(s + rem_sweep, kTwoPiF + blade_arc_w) - std::max(s, kTwoPiF));
    return (full_turns * blade_arc_w + o1 + o2) / abs_sweep;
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

    float coverage_sum    = 0.0f;
    float chip_stress_glw = 0.0f;
    for (int b = 0; b < num_blades; ++b) {
        const float r_max_b = disk.blade_max_radius[b];
        if (r > r_max_b) {
            continue;
        }
        const float psi_blade_start = psi_read + (kTwoPiF * static_cast<float>(b)) / static_cast<float>(num_blades);
        const float rel_angle       = theta_hit - psi_blade_start + 0.5f * blade_arc;
        const bool  is_chipped      = (r_max_b < 0.97f * R);
        const float feather_w       = std::max((is_chipped ? 0.015f : 0.03f) * R, 1e-4f);
        const float tip_feather     = std::clamp((r_max_b - r) / feather_w, 0.0f, 1.0f);
        const float blade_cov       = tip_feather * IntegrateWrappedBladeSweepCpu(rel_angle, -d_psi_exp, blade_arc);
        coverage_sum += blade_cov;
        if (is_chipped && blade_cov > 0.001f) {
            const float dist_to_chip = std::max(r_max_b - r, 0.0f);
            chip_stress_glw += blade_cov * (1.0f - SmoothStepF(0.0f, 0.06f * R, dist_to_chip)) * 0.08f;
        }
    }

    const float coverage       = std::clamp(coverage_sum, 0.0f, 1.0f);
    const float r_norm         = std::clamp((r - r_hub) / std::max(R - r_hub, 1e-4f), 0.0f, 1.0f);
    const float radial_density = 1.0f + (0.76f - 1.0f) * (r_norm * r_norm);
    const float alpha          = std::clamp(coverage * disk.blade_color_tint[3] * radial_density, 0.0f, 1.0f);
    if (alpha < 0.004f) {
        return out;
    }

    const float inv_r     = 1.0f / std::max(r, 1e-5f);
    const fpv::Vec3f cone_n = fpv::Vec3f{-k * p_loc.x * inv_r, -k * p_loc.y * inv_r, 1.0f}.normalized();
    const float cos_theta = std::fabs(rd.normalized().dot(cone_n));
    const float one_minus = std::clamp(1.0f - cos_theta, 0.0f, 1.0f);
    const float fresnel   = 0.05f + 0.95f * std::pow(one_minus, 5.0f);
    const float rim_spec  = std::pow(one_minus, 3.0f) * 0.22f;
    const float tip_gleam = SmoothStepF(0.84f, 0.98f, r_norm) * 0.08f * one_minus;
    const float spec_add  = fresnel * 0.16f + rim_spec + tip_gleam + std::min(chip_stress_glw, 0.12f);

    out.hit           = true;
    out.t_hit_m       = t_hit;
    out.radius_m      = r;
    out.coverage      = coverage;
    out.alpha         = alpha;
    out.reactive_mask = 1.0f;
    out.premul_rgb[0] = (disk.blade_color_tint[0] + spec_add) * alpha;
    out.premul_rgb[1] = (disk.blade_color_tint[1] + spec_add) * alpha;
    out.premul_rgb[2] = (disk.blade_color_tint[2] + spec_add) * alpha;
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

    // Authentic Betaflight OSD layout (adapts cleanly to 30x16 MAX7456 Analog and 53x20 MSP HD)
    const char* link_str = "ANALOG";
    if (mode == OverlayMode::HdZero36Slice) link_str = "HDZ";
    else if (mode == OverlayMode::CleanOsd) link_str = "HD";
    else if (mode == OverlayMode::Disabled) link_str = "OFF";

    const char* mode_str = "ACRO";
    if (snap.flight_mode == 1u)      mode_str = "LEVEL";
    else if (snap.flight_mode == 2u) mode_str = "3D";
    else if (snap.flight_mode == 3u) mode_str = "TURTLE";

    const uint32_t cells = EstimateLipoCellCount(snap.vbat_ocv_v, snap.vbat_sag_v);
    const float    v_cell = (cells > 0u) ? (snap.vbat_sag_v / static_cast<float>(cells)) : 0.0f;
    const bool     low_batt = (cells > 0u && snap.vbat_sag_v > 0.5f && v_cell < 3.50f);
    const double   gspd_kmh = std::hypot(snap.drone_vel_world_mps.x, snap.drone_vel_world_mps.y) * 3.6;

    char buf[64]{};

    // 1. Top row: LQ %, RSSI dBm, 5.8G SINR dB, active link mode (ANALOG / HDZ / HD)
    if (grid.cols >= 44u) {
        std::snprintf(buf, sizeof(buf), "LQ %3u%% %ddBm",
                      static_cast<unsigned>(snap.elrs_lq_percent),
                      static_cast<int>(snap.elrs_rssi_dbm));
        WriteOsdString(grid, 1u, 1u, buf);

        std::snprintf(buf, sizeof(buf), "5.8G %4.1fdB", static_cast<double>(snap.rf.sinr_db));
        WriteOsdCentered(grid, 1u, buf);

        WriteOsdRightAligned(grid, 1u, 1u, link_str);
    } else {
        // 30x16 MAX7456 Analog compact top-left/top-right cluster (zero truncation)
        std::snprintf(buf, sizeof(buf), "LQ %u%% %ddBm",
                      static_cast<unsigned>(snap.elrs_lq_percent),
                      static_cast<int>(snap.elrs_rssi_dbm));
        WriteOsdString(grid, 1u, 1u, buf);
        WriteOsdRightAligned(grid, 1u, 1u, link_str);

        std::snprintf(buf, sizeof(buf), "5.8G %.1fdB", static_cast<double>(snap.rf.sinr_db));
        WriteOsdString(grid, 2u, 1u, buf);
    }

    // 2. Center: subtle Betaflight crosshair reticle (- + -) + flight status & LOW BATT warnings
    const uint8_t mid_r = static_cast<uint8_t>(grid.rows / 2u);
    WriteOsdCentered(grid, mid_r, "- + -");

    const char* status_warn = nullptr;
    if (snap.rewind_active) {
        status_warn = "<< F9 REWIND >>";
    } else if (snap.crashed) {
        status_warn = "CRASHED [X/R]";
    } else if (!snap.armed) {
        status_warn = "DISARMED";
    }

    uint8_t next_warn_r = static_cast<uint8_t>(mid_r + 2u);
    if (status_warn) {
        WriteOsdCentered(grid, next_warn_r, status_warn);
        ++next_warn_r;
    }
    if (low_batt && next_warn_r < static_cast<uint8_t>(grid.rows - 3u)) {
        WriteOsdCentered(grid, next_warn_r, "LOW BATT");
    }

    // 3. Bottom row: pack V, avg per-cell V, filtered Amps, mAh, ground speed (km/h), flight mode
    if (grid.cols >= 44u) {
        const uint8_t bot_r = static_cast<uint8_t>(grid.rows - 2u);
        std::snprintf(buf, sizeof(buf), "%5.2fV %.2fV/C %5.1fA %4.0fmAh",
                      static_cast<double>(snap.vbat_sag_v),
                      static_cast<double>(v_cell),
                      static_cast<double>(snap.ibat_a),
                      static_cast<double>(snap.mah_drawn));
        WriteOsdString(grid, bot_r, 1u, buf);

        std::snprintf(buf, sizeof(buf), "%3.0fkm/h", gspd_kmh);
        WriteOsdString(grid, bot_r, static_cast<uint8_t>(grid.cols - 17u), buf);

        WriteOsdRightAligned(grid, bot_r, 1u, mode_str);
    } else {
        // 30x16 MAX7456 Analog compact two-line footer (zero overlap)
        const uint8_t row_hi = static_cast<uint8_t>(grid.rows - 3u);
        const uint8_t row_lo = static_cast<uint8_t>(grid.rows - 2u);

        std::snprintf(buf, sizeof(buf), "%.1fA %.0fmAh",
                      static_cast<double>(snap.ibat_a),
                      static_cast<double>(snap.mah_drawn));
        WriteOsdString(grid, row_hi, 1u, buf);

        std::snprintf(buf, sizeof(buf), "%.0fkm/h", gspd_kmh);
        WriteOsdRightAligned(grid, row_hi, 1u, buf);

        std::snprintf(buf, sizeof(buf), "%.2fV %.2fV/C",
                      static_cast<double>(snap.vbat_sag_v),
                      static_cast<double>(v_cell));
        WriteOsdString(grid, row_lo, 1u, buf);

        WriteOsdRightAligned(grid, row_lo, 1u, mode_str);
    }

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

// Compact 5x7 crisp bitmap font for ASCII 0x20..0x5F (classic MAX7456 / Betaflight OSD style).
// Each glyph has 7 rows; bit 4 is leftmost pixel, bit 0 is rightmost pixel.
struct Glyph5x7 {
    uint8_t rows[7];
};

constexpr Glyph5x7 GetGlyph5x7(char raw_c) noexcept {
    char c = raw_c;
    if (c >= 'a' && c <= 'z') {
        c = static_cast<char>(c - 'a' + 'A');
    }
    switch (c) {
        case '0': return {{0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E}};
        case '1': return {{0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E}};
        case '2': return {{0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F}};
        case '3': return {{0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E}};
        case '4': return {{0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02}};
        case '5': return {{0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E}};
        case '6': return {{0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E}};
        case '7': return {{0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08}};
        case '8': return {{0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E}};
        case '9': return {{0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C}};
        case 'A': return {{0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11}};
        case 'B': return {{0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E}};
        case 'C': return {{0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E}};
        case 'D': return {{0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C}};
        case 'E': return {{0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F}};
        case 'F': return {{0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10}};
        case 'G': return {{0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F}};
        case 'H': return {{0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11}};
        case 'I': return {{0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E}};
        case 'J': return {{0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C}};
        case 'K': return {{0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11}};
        case 'L': return {{0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F}};
        case 'M': return {{0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11}};
        case 'N': return {{0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11}};
        case 'O': return {{0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E}};
        case 'P': return {{0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10}};
        case 'Q': return {{0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D}};
        case 'R': return {{0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11}};
        case 'S': return {{0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E}};
        case 'T': return {{0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04}};
        case 'U': return {{0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E}};
        case 'V': return {{0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04}};
        case 'W': return {{0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11}};
        case 'X': return {{0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11}};
        case 'Y': return {{0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04}};
        case 'Z': return {{0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F}};
        case '.': return {{0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C}};
        case ':': return {{0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00}};
        case '-': return {{0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00}};
        case '+': return {{0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00}};
        case '%': return {{0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03}};
        case '/': return {{0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10}};
        case '<': return {{0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02}};
        case '>': return {{0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08}};
        case '[': return {{0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E}};
        case ']': return {{0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E}};
        case '(': return {{0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02}};
        case ')': return {{0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08}};
        case '!': return {{0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04}};
        case '?': return {{0x0E, 0x11, 0x02, 0x04, 0x04, 0x00, 0x04}};
        case '_': return {{0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F}};
        case ' ':
        default:  return {{0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}};
    }
}

constexpr uint32_t kOsdTexW = static_cast<uint32_t>(fpv::shm::kOsdMaxCols) * 8u;  // 432
constexpr uint32_t kOsdTexH = static_cast<uint32_t>(fpv::shm::kOsdMaxRows) * 12u; // 240

void RasterizeOsdGridIntoFixedTexture(const OsdCellGrid& grid, uint8_t* dst_rgba, uint32_t tex_w, uint32_t tex_h) noexcept {
    std::memset(dst_rgba, 0, static_cast<size_t>(tex_w) * tex_h * 4u);
    const uint32_t cols = std::clamp<uint32_t>(grid.cols, 1u, static_cast<uint32_t>(fpv::shm::kOsdMaxCols));
    const uint32_t rows = std::clamp<uint32_t>(grid.rows, 1u, static_cast<uint32_t>(fpv::shm::kOsdMaxRows));

    const uint32_t cell_w = tex_w / cols;
    const uint32_t cell_h = tex_h / rows;
    if (cell_w < 6u || cell_h < 8u) {
        return;
    }

    // Center the active grid inside tex_w x tex_h so the center crosshair aligns cleanly with UV (0.5, 0.5)
    const uint32_t pad_x = (tex_w - cols * cell_w) / 2u;
    const uint32_t pad_y = (tex_h - rows * cell_h) / 2u;

    auto set_px = [&](int x, int y, uint8_t r, uint8_t g, uint8_t b, uint8_t a) noexcept {
        if (x < 0 || y < 0 || x >= static_cast<int>(tex_w) || y >= static_cast<int>(tex_h)) return;
        uint8_t* p = dst_rgba + (static_cast<size_t>(y) * tex_w + static_cast<size_t>(x)) * 4u;
        // Preserve bright white glyph pixels over dark outline pixels
        if (p[3] == 255u && p[0] == 255u && a < 255u) return;
        p[0] = r; p[1] = g; p[2] = b; p[3] = a;
    };

    for (uint32_t row = 0; row < rows; ++row) {
        const size_t row_off = static_cast<size_t>(row) * grid.cols;
        const int base_y = static_cast<int>(pad_y + row * cell_h + (cell_h > 7u ? (cell_h - 7u) / 2u : 0u));
        for (uint32_t col = 0; col < cols; ++col) {
            const uint16_t ch = grid.chars[row_off + col];
            if (ch == 0u || ch == static_cast<uint16_t>(' ')) {
                continue;
            }
            const Glyph5x7 g = GetGlyph5x7(static_cast<char>(ch & 0x7Fu));
            const int x0 = static_cast<int>(pad_x + col * cell_w + (cell_w > 5u ? (cell_w - 5u) / 2u : 0u));
            const int y0 = base_y;

            // 1px dark outline pass for crisp contrast against bright sky / snow
            for (int gy = 0; gy < 7; ++gy) {
                const uint8_t bits = g.rows[gy];
                if (bits == 0u) continue;
                for (int gx = 0; gx < 5; ++gx) {
                    if ((bits & (1u << (4 - gx))) == 0u) continue;
                    for (int oy = -1; oy <= 1; ++oy) {
                        for (int ox = -1; ox <= 1; ++ox) {
                            if (ox == 0 && oy == 0) continue;
                            set_px(x0 + gx + ox, y0 + gy + oy, 8u, 8u, 8u, 224u);
                        }
                    }
                }
            }
            // Bright white glyph foreground pass
            for (int gy = 0; gy < 7; ++gy) {
                const uint8_t bits = g.rows[gy];
                if (bits == 0u) continue;
                for (int gx = 0; gx < 5; ++gx) {
                    if ((bits & (1u << (4 - gx))) == 0u) continue;
                    set_px(x0 + gx, y0 + gy, 255u, 255u, 255u, 255u);
                }
            }
        }
    }
}

} // namespace

void RasterizeOsdGridToRgba(
    const OsdCellGrid& grid,
    std::vector<uint8_t>& out_rgba,
    uint32_t& out_width,
    uint32_t& out_height)
{
    out_width  = kOsdTexW;
    out_height = kOsdTexH;
    out_rgba.resize(static_cast<size_t>(out_width) * out_height * 4u);
    RasterizeOsdGridIntoFixedTexture(grid, out_rgba.data(), out_width, out_height);
}

namespace {

std::mutex        g_vk_hook_mutex;
Rdr2VulkanHook*   g_vk_hook_owner = nullptr;
VulkanHookStats   g_vk_stats{};

#if defined(_WIN32) && REALDRONE_HAS_MINHOOK && REALDRONE_HAS_VULKAN_HEADERS
WineShmClient*    g_vk_shm_client = nullptr;
std::string       g_vk_shader_dir = "realdrone_shaders";
uint32_t          g_vk_frame_seed = 1u;

PFN_vkGetInstanceProcAddr g_orig_vkGetInstanceProcAddr = nullptr;
PFN_vkGetDeviceProcAddr   g_orig_vkGetDeviceProcAddr   = nullptr;
PFN_vkCreateInstance      g_orig_vkCreateInstance      = nullptr;
PFN_vkCreateDevice        g_orig_vkCreateDevice        = nullptr;
PFN_vkDestroyDevice       g_orig_vkDestroyDevice       = nullptr;
PFN_vkCreateSwapchainKHR  g_orig_vkCreateSwapchainKHR  = nullptr;
PFN_vkDestroySwapchainKHR g_orig_vkDestroySwapchainKHR = nullptr;
PFN_vkQueuePresentKHR     g_orig_vkQueuePresentKHR     = nullptr;

void* g_target_vkGetInstanceProcAddr = nullptr;
void* g_target_vkGetDeviceProcAddr   = nullptr;
void* g_target_vkCreateInstance      = nullptr;
void* g_target_vkCreateDevice        = nullptr;
void* g_target_vkDestroyDevice       = nullptr;
void* g_target_vkCreateSwapchainKHR  = nullptr;
void* g_target_vkDestroySwapchainKHR = nullptr;
void* g_target_vkQueuePresentKHR     = nullptr;

struct VkDeviceDispatch {
    PFN_vkDeviceWaitIdle               DeviceWaitIdle               = nullptr;
    PFN_vkGetSwapchainImagesKHR        GetSwapchainImagesKHR        = nullptr;
    PFN_vkCreateImage                  CreateImage                  = nullptr;
    PFN_vkDestroyImage                 DestroyImage                 = nullptr;
    PFN_vkGetImageMemoryRequirements   GetImageMemoryRequirements   = nullptr;
    PFN_vkAllocateMemory               AllocateMemory               = nullptr;
    PFN_vkFreeMemory                   FreeMemory                   = nullptr;
    PFN_vkBindImageMemory              BindImageMemory              = nullptr;
    PFN_vkCreateImageView              CreateImageView              = nullptr;
    PFN_vkDestroyImageView             DestroyImageView             = nullptr;
    PFN_vkCreateBuffer                 CreateBuffer                 = nullptr;
    PFN_vkDestroyBuffer                DestroyBuffer                = nullptr;
    PFN_vkGetBufferMemoryRequirements  GetBufferMemoryRequirements  = nullptr;
    PFN_vkBindBufferMemory             BindBufferMemory             = nullptr;
    PFN_vkMapMemory                    MapMemory                    = nullptr;
    PFN_vkUnmapMemory                  UnmapMemory                  = nullptr;
    PFN_vkCreateSampler                CreateSampler                = nullptr;
    PFN_vkDestroySampler               DestroySampler               = nullptr;
    PFN_vkCreateShaderModule           CreateShaderModule           = nullptr;
    PFN_vkDestroyShaderModule          DestroyShaderModule          = nullptr;
    PFN_vkCreateDescriptorSetLayout    CreateDescriptorSetLayout    = nullptr;
    PFN_vkDestroyDescriptorSetLayout   DestroyDescriptorSetLayout   = nullptr;
    PFN_vkCreatePipelineLayout         CreatePipelineLayout         = nullptr;
    PFN_vkDestroyPipelineLayout        DestroyPipelineLayout        = nullptr;
    PFN_vkCreateRenderPass             CreateRenderPass             = nullptr;
    PFN_vkDestroyRenderPass            DestroyRenderPass            = nullptr;
    PFN_vkCreateGraphicsPipelines      CreateGraphicsPipelines      = nullptr;
    PFN_vkDestroyPipeline              DestroyPipeline              = nullptr;
    PFN_vkCreateFramebuffer            CreateFramebuffer            = nullptr;
    PFN_vkDestroyFramebuffer           DestroyFramebuffer           = nullptr;
    PFN_vkCreateDescriptorPool         CreateDescriptorPool         = nullptr;
    PFN_vkDestroyDescriptorPool        DestroyDescriptorPool        = nullptr;
    PFN_vkAllocateDescriptorSets       AllocateDescriptorSets       = nullptr;
    PFN_vkUpdateDescriptorSets         UpdateDescriptorSets         = nullptr;
    PFN_vkCreateCommandPool            CreateCommandPool            = nullptr;
    PFN_vkDestroyCommandPool           DestroyCommandPool           = nullptr;
    PFN_vkAllocateCommandBuffers       AllocateCommandBuffers       = nullptr;
    PFN_vkResetCommandBuffer           ResetCommandBuffer           = nullptr;
    PFN_vkBeginCommandBuffer           BeginCommandBuffer           = nullptr;
    PFN_vkEndCommandBuffer             EndCommandBuffer             = nullptr;
    PFN_vkCmdPipelineBarrier           CmdPipelineBarrier           = nullptr;
    PFN_vkCmdCopyBufferToImage         CmdCopyBufferToImage         = nullptr;
    PFN_vkCmdCopyImage                 CmdCopyImage                 = nullptr;
    PFN_vkCmdBeginRenderPass           CmdBeginRenderPass           = nullptr;
    PFN_vkCmdEndRenderPass             CmdEndRenderPass             = nullptr;
    PFN_vkCmdBindPipeline              CmdBindPipeline              = nullptr;
    PFN_vkCmdBindDescriptorSets        CmdBindDescriptorSets        = nullptr;
    PFN_vkCmdPushConstants             CmdPushConstants             = nullptr;
    PFN_vkCmdSetViewport               CmdSetViewport               = nullptr;
    PFN_vkCmdSetScissor                CmdSetScissor                = nullptr;
    PFN_vkCmdDraw                      CmdDraw                      = nullptr;
    PFN_vkCreateSemaphore              CreateSemaphore              = nullptr;
    PFN_vkDestroySemaphore             DestroySemaphore             = nullptr;
    PFN_vkCreateFence                  CreateFence                  = nullptr;
    PFN_vkDestroyFence                 DestroyFence                 = nullptr;
    PFN_vkWaitForFences                WaitForFences                = nullptr;
    PFN_vkResetFences                  ResetFences                  = nullptr;
    PFN_vkQueueSubmit                  QueueSubmit                  = nullptr;

    bool complete() const noexcept {
        return DeviceWaitIdle && GetSwapchainImagesKHR && CreateImage && DestroyImage &&
               GetImageMemoryRequirements && AllocateMemory && FreeMemory && BindImageMemory &&
               CreateImageView && DestroyImageView && CreateBuffer && DestroyBuffer &&
               GetBufferMemoryRequirements && BindBufferMemory && MapMemory && UnmapMemory &&
               CreateSampler && DestroySampler && CreateShaderModule && DestroyShaderModule &&
               CreateDescriptorSetLayout && DestroyDescriptorSetLayout && CreatePipelineLayout &&
               DestroyPipelineLayout && CreateRenderPass && DestroyRenderPass &&
               CreateGraphicsPipelines && DestroyPipeline && CreateFramebuffer && DestroyFramebuffer &&
               CreateDescriptorPool && DestroyDescriptorPool && AllocateDescriptorSets &&
               UpdateDescriptorSets && CreateCommandPool && DestroyCommandPool &&
               AllocateCommandBuffers && ResetCommandBuffer && BeginCommandBuffer && EndCommandBuffer &&
               CmdPipelineBarrier && CmdCopyBufferToImage && CmdCopyImage && CmdBeginRenderPass &&
               CmdEndRenderPass && CmdBindPipeline && CmdBindDescriptorSets && CmdPushConstants &&
               CmdSetViewport && CmdSetScissor && CmdDraw && CreateSemaphore && DestroySemaphore &&
               CreateFence && DestroyFence && WaitForFences && ResetFences && QueueSubmit;
    }
};

struct OverlayFrameRes {
    VkImage         swap_image       = VK_NULL_HANDLE;
    VkImageView     swap_view        = VK_NULL_HANDLE;
    VkFramebuffer   fb_pass1         = VK_NULL_HANDLE;
    VkFramebuffer   fb_pass2         = VK_NULL_HANDLE;
    VkCommandBuffer cmd              = VK_NULL_HANDLE;
    VkFence         fence            = VK_NULL_HANDLE;
    bool            fence_submitted  = false;
    VkSemaphore     done_sem         = VK_NULL_HANDLE;
    VkBuffer        ubo_buf          = VK_NULL_HANDLE;
    VkDeviceMemory  ubo_mem          = VK_NULL_HANDLE;
    void*           ubo_mapped       = nullptr;
    VkBuffer        osd_stage_buf    = VK_NULL_HANDLE;
    VkDeviceMemory  osd_stage_mem    = VK_NULL_HANDLE;
    void*           osd_stage_mapped = nullptr;
    VkDescriptorSet desc_pass1       = VK_NULL_HANDLE;
};

struct VulkanOverlayState {
    VkInstance                           instance               = VK_NULL_HANDLE;
    VkPhysicalDevice                     physical_device        = VK_NULL_HANDLE;
    VkDevice                             device                 = VK_NULL_HANDLE;
    uint32_t                             gfx_queue_family       = 0u;
    VkPhysicalDeviceMemoryProperties     mem_props{};
    bool                                 has_mem_props          = false;

    PFN_vkGetPhysicalDeviceMemoryProperties         GetPhysMemProps   = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties    GetPhysQueueProps = nullptr;
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR   GetPhysSurfCaps   = nullptr;
    VkDeviceDispatch                                fn{};

    VkSwapchainKHR         swapchain              = VK_NULL_HANDLE;
    VkFormat               format                 = VK_FORMAT_UNDEFINED;
    VkColorSpaceKHR        color_space            = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    SwapchainColorEncoding color_encoding         = SwapchainColorEncoding::UnormSrgbEncoded;
    VkExtent2D             extent{0u, 0u};
    bool                   can_transfer_src       = false;
    bool                   resources_built        = false;
    bool                   init_failed            = false;
    bool                   osd_initialized        = false;
    bool                   scene_copy_initialized = false;

    std::vector<uint32_t> spv_fullscreen_vert;
    std::vector<uint32_t> spv_rotor_frag;
    std::vector<uint32_t> spv_rf_frag;
    std::vector<VkImage>  swap_images;

    VkCommandPool         cmd_pool          = VK_NULL_HANDLE;
    VkDescriptorPool      desc_pool         = VK_NULL_HANDLE;
    VkSampler             linear_sampler    = VK_NULL_HANDLE;
    VkSampler             nearest_sampler   = VK_NULL_HANDLE;

    VkDescriptorSetLayout dsl_pass1         = VK_NULL_HANDLE;
    VkPipelineLayout      pl_pass1          = VK_NULL_HANDLE;
    VkRenderPass          rp_pass1          = VK_NULL_HANDLE;
    VkPipeline            pipe_pass1        = VK_NULL_HANDLE;

    VkDescriptorSetLayout dsl_pass2         = VK_NULL_HANDLE;
    VkPipelineLayout      pl_pass2          = VK_NULL_HANDLE;
    VkRenderPass          rp_pass2          = VK_NULL_HANDLE;
    VkPipeline            pipe_pass2        = VK_NULL_HANDLE;
    VkDescriptorSet       desc_pass2        = VK_NULL_HANDLE;

    VkImage               scene_copy_img    = VK_NULL_HANDLE;
    VkDeviceMemory        scene_copy_mem    = VK_NULL_HANDLE;
    VkImageView           scene_copy_view   = VK_NULL_HANDLE;

    VkImage               osd_img           = VK_NULL_HANDLE;
    VkDeviceMemory        osd_mem           = VK_NULL_HANDLE;
    VkImageView           osd_view          = VK_NULL_HANDLE;

    std::vector<OverlayFrameRes> frames;
};

VulkanOverlayState g_ov{};

void LogVkOverlay(const char* msg) noexcept {
    FILE* f = std::fopen("realdrone_rdr2.log", "a");
    if (f) {
        std::fprintf(f, "[RealDrone-Vk] %s\n", msg);
        std::fclose(f);
    }
}

std::vector<uint32_t> LoadSpirvWords(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    const std::streamsize sz = f.tellg();
    if (sz < 20 || (sz % 4) != 0) return {};
    std::vector<uint32_t> words(static_cast<size_t>(sz / 4));
    f.seekg(0, std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(words.data()), sz)) return {};
    // Validate canonical SPIR-V magic word (0x07230203) so corrupt files never crash winevulkan.dll
    if (words[0] != 0x07230203u) return {};
    return words;
}

uint32_t FindMemoryType(uint32_t type_bits, VkMemoryPropertyFlags req_flags) noexcept {
    if (!g_ov.has_mem_props) return UINT32_MAX;
    for (uint32_t i = 0; i < g_ov.mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0u &&
            (g_ov.mem_props.memoryTypes[i].propertyFlags & req_flags) == req_flags) {
            return i;
        }
    }
    return UINT32_MAX;
}

void LoadDeviceDispatch(VkDevice dev) noexcept {
    if (!g_orig_vkGetDeviceProcAddr || !dev) return;
    auto load = [&](auto& dst, const char* name) {
        dst = reinterpret_cast<std::remove_reference_t<decltype(dst)>>(
            g_orig_vkGetDeviceProcAddr(dev, name));
    };
    load(g_ov.fn.DeviceWaitIdle,             "vkDeviceWaitIdle");
    load(g_ov.fn.GetSwapchainImagesKHR,      "vkGetSwapchainImagesKHR");
    load(g_ov.fn.CreateImage,                "vkCreateImage");
    load(g_ov.fn.DestroyImage,               "vkDestroyImage");
    load(g_ov.fn.GetImageMemoryRequirements, "vkGetImageMemoryRequirements");
    load(g_ov.fn.AllocateMemory,             "vkAllocateMemory");
    load(g_ov.fn.FreeMemory,                 "vkFreeMemory");
    load(g_ov.fn.BindImageMemory,            "vkBindImageMemory");
    load(g_ov.fn.CreateImageView,            "vkCreateImageView");
    load(g_ov.fn.DestroyImageView,           "vkDestroyImageView");
    load(g_ov.fn.CreateBuffer,               "vkCreateBuffer");
    load(g_ov.fn.DestroyBuffer,              "vkDestroyBuffer");
    load(g_ov.fn.GetBufferMemoryRequirements,"vkGetBufferMemoryRequirements");
    load(g_ov.fn.BindBufferMemory,           "vkBindBufferMemory");
    load(g_ov.fn.MapMemory,                  "vkMapMemory");
    load(g_ov.fn.UnmapMemory,                "vkUnmapMemory");
    load(g_ov.fn.CreateSampler,              "vkCreateSampler");
    load(g_ov.fn.DestroySampler,             "vkDestroySampler");
    load(g_ov.fn.CreateShaderModule,         "vkCreateShaderModule");
    load(g_ov.fn.DestroyShaderModule,        "vkDestroyShaderModule");
    load(g_ov.fn.CreateDescriptorSetLayout,  "vkCreateDescriptorSetLayout");
    load(g_ov.fn.DestroyDescriptorSetLayout, "vkDestroyDescriptorSetLayout");
    load(g_ov.fn.CreatePipelineLayout,       "vkCreatePipelineLayout");
    load(g_ov.fn.DestroyPipelineLayout,      "vkDestroyPipelineLayout");
    load(g_ov.fn.CreateRenderPass,           "vkCreateRenderPass");
    load(g_ov.fn.DestroyRenderPass,          "vkDestroyRenderPass");
    load(g_ov.fn.CreateGraphicsPipelines,    "vkCreateGraphicsPipelines");
    load(g_ov.fn.DestroyPipeline,            "vkDestroyPipeline");
    load(g_ov.fn.CreateFramebuffer,          "vkCreateFramebuffer");
    load(g_ov.fn.DestroyFramebuffer,         "vkDestroyFramebuffer");
    load(g_ov.fn.CreateDescriptorPool,       "vkCreateDescriptorPool");
    load(g_ov.fn.DestroyDescriptorPool,      "vkDestroyDescriptorPool");
    load(g_ov.fn.AllocateDescriptorSets,     "vkAllocateDescriptorSets");
    load(g_ov.fn.UpdateDescriptorSets,       "vkUpdateDescriptorSets");
    load(g_ov.fn.CreateCommandPool,          "vkCreateCommandPool");
    load(g_ov.fn.DestroyCommandPool,         "vkDestroyCommandPool");
    load(g_ov.fn.AllocateCommandBuffers,     "vkAllocateCommandBuffers");
    load(g_ov.fn.ResetCommandBuffer,         "vkResetCommandBuffer");
    load(g_ov.fn.BeginCommandBuffer,         "vkBeginCommandBuffer");
    load(g_ov.fn.EndCommandBuffer,           "vkEndCommandBuffer");
    load(g_ov.fn.CmdPipelineBarrier,         "vkCmdPipelineBarrier");
    load(g_ov.fn.CmdCopyBufferToImage,       "vkCmdCopyBufferToImage");
    load(g_ov.fn.CmdCopyImage,               "vkCmdCopyImage");
    load(g_ov.fn.CmdBeginRenderPass,         "vkCmdBeginRenderPass");
    load(g_ov.fn.CmdEndRenderPass,           "vkCmdEndRenderPass");
    load(g_ov.fn.CmdBindPipeline,            "vkCmdBindPipeline");
    load(g_ov.fn.CmdBindDescriptorSets,      "vkCmdBindDescriptorSets");
    load(g_ov.fn.CmdPushConstants,           "vkCmdPushConstants");
    load(g_ov.fn.CmdSetViewport,             "vkCmdSetViewport");
    load(g_ov.fn.CmdSetScissor,              "vkCmdSetScissor");
    load(g_ov.fn.CmdDraw,                    "vkCmdDraw");
    load(g_ov.fn.CreateSemaphore,            "vkCreateSemaphore");
    load(g_ov.fn.DestroySemaphore,           "vkDestroySemaphore");
    load(g_ov.fn.CreateFence,                "vkCreateFence");
    load(g_ov.fn.DestroyFence,               "vkDestroyFence");
    load(g_ov.fn.WaitForFences,              "vkWaitForFences");
    load(g_ov.fn.ResetFences,                "vkResetFences");
    load(g_ov.fn.QueueSubmit,                "vkQueueSubmit");
}

void DestroySwapchainOverlayResourcesLocked() noexcept {
    VkDevice dev = g_ov.device;
    if (dev && g_ov.fn.complete()) {
        if (g_ov.resources_built || !g_ov.frames.empty()) {
            (void)g_ov.fn.DeviceWaitIdle(dev);
        }
        for (OverlayFrameRes& fr : g_ov.frames) {
            if (fr.ubo_mapped && fr.ubo_mem) g_ov.fn.UnmapMemory(dev, fr.ubo_mem);
            if (fr.osd_stage_mapped && fr.osd_stage_mem) g_ov.fn.UnmapMemory(dev, fr.osd_stage_mem);
            if (fr.ubo_buf)       g_ov.fn.DestroyBuffer(dev, fr.ubo_buf, nullptr);
            if (fr.ubo_mem)       g_ov.fn.FreeMemory(dev, fr.ubo_mem, nullptr);
            if (fr.osd_stage_buf) g_ov.fn.DestroyBuffer(dev, fr.osd_stage_buf, nullptr);
            if (fr.osd_stage_mem) g_ov.fn.FreeMemory(dev, fr.osd_stage_mem, nullptr);
            if (fr.done_sem)      g_ov.fn.DestroySemaphore(dev, fr.done_sem, nullptr);
            if (fr.fence)         g_ov.fn.DestroyFence(dev, fr.fence, nullptr);
            if (fr.fb_pass1)      g_ov.fn.DestroyFramebuffer(dev, fr.fb_pass1, nullptr);
            if (fr.fb_pass2)      g_ov.fn.DestroyFramebuffer(dev, fr.fb_pass2, nullptr);
            if (fr.swap_view)     g_ov.fn.DestroyImageView(dev, fr.swap_view, nullptr);
        }
        if (g_ov.scene_copy_view) g_ov.fn.DestroyImageView(dev, g_ov.scene_copy_view, nullptr);
        if (g_ov.scene_copy_img)  g_ov.fn.DestroyImage(dev, g_ov.scene_copy_img, nullptr);
        if (g_ov.scene_copy_mem)  g_ov.fn.FreeMemory(dev, g_ov.scene_copy_mem, nullptr);
        if (g_ov.osd_view)        g_ov.fn.DestroyImageView(dev, g_ov.osd_view, nullptr);
        if (g_ov.osd_img)         g_ov.fn.DestroyImage(dev, g_ov.osd_img, nullptr);
        if (g_ov.osd_mem)         g_ov.fn.FreeMemory(dev, g_ov.osd_mem, nullptr);
        if (g_ov.pipe_pass1)      g_ov.fn.DestroyPipeline(dev, g_ov.pipe_pass1, nullptr);
        if (g_ov.rp_pass1)        g_ov.fn.DestroyRenderPass(dev, g_ov.rp_pass1, nullptr);
        if (g_ov.pl_pass1)        g_ov.fn.DestroyPipelineLayout(dev, g_ov.pl_pass1, nullptr);
        if (g_ov.dsl_pass1)       g_ov.fn.DestroyDescriptorSetLayout(dev, g_ov.dsl_pass1, nullptr);
        if (g_ov.pipe_pass2)      g_ov.fn.DestroyPipeline(dev, g_ov.pipe_pass2, nullptr);
        if (g_ov.rp_pass2)        g_ov.fn.DestroyRenderPass(dev, g_ov.rp_pass2, nullptr);
        if (g_ov.pl_pass2)        g_ov.fn.DestroyPipelineLayout(dev, g_ov.pl_pass2, nullptr);
        if (g_ov.dsl_pass2)       g_ov.fn.DestroyDescriptorSetLayout(dev, g_ov.dsl_pass2, nullptr);
        if (g_ov.linear_sampler)  g_ov.fn.DestroySampler(dev, g_ov.linear_sampler, nullptr);
        if (g_ov.nearest_sampler) g_ov.fn.DestroySampler(dev, g_ov.nearest_sampler, nullptr);
        if (g_ov.desc_pool)       g_ov.fn.DestroyDescriptorPool(dev, g_ov.desc_pool, nullptr);
        if (g_ov.cmd_pool)        g_ov.fn.DestroyCommandPool(dev, g_ov.cmd_pool, nullptr);
    }

    g_ov.frames.clear();
    g_ov.scene_copy_view        = VK_NULL_HANDLE;
    g_ov.scene_copy_img         = VK_NULL_HANDLE;
    g_ov.scene_copy_mem         = VK_NULL_HANDLE;
    g_ov.osd_view               = VK_NULL_HANDLE;
    g_ov.osd_img                = VK_NULL_HANDLE;
    g_ov.osd_mem                = VK_NULL_HANDLE;
    g_ov.pipe_pass1             = VK_NULL_HANDLE;
    g_ov.rp_pass1               = VK_NULL_HANDLE;
    g_ov.pl_pass1               = VK_NULL_HANDLE;
    g_ov.dsl_pass1              = VK_NULL_HANDLE;
    g_ov.pipe_pass2             = VK_NULL_HANDLE;
    g_ov.rp_pass2               = VK_NULL_HANDLE;
    g_ov.pl_pass2               = VK_NULL_HANDLE;
    g_ov.dsl_pass2              = VK_NULL_HANDLE;
    g_ov.desc_pass2             = VK_NULL_HANDLE;
    g_ov.linear_sampler         = VK_NULL_HANDLE;
    g_ov.nearest_sampler        = VK_NULL_HANDLE;
    g_ov.desc_pool              = VK_NULL_HANDLE;
    g_ov.cmd_pool               = VK_NULL_HANDLE;
    g_ov.resources_built        = false;
    g_ov.osd_initialized        = false;
    g_ov.scene_copy_initialized = false;
    g_vk_stats.pipeline_ready   = false;
}

bool CreateHostBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                      VkBuffer& out_buf, VkDeviceMemory& out_mem, void*& out_map) noexcept {
    out_buf = VK_NULL_HANDLE;
    out_mem = VK_NULL_HANDLE;
    out_map = nullptr;

    VkBufferCreateInfo bci{};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = size;
    bci.usage       = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (g_ov.fn.CreateBuffer(g_ov.device, &bci, nullptr, &out_buf) != VK_SUCCESS) {
        out_buf = VK_NULL_HANDLE;
        return false;
    }

    auto cleanup = [&]() noexcept {
        if (out_map && out_mem) { g_ov.fn.UnmapMemory(g_ov.device, out_mem); out_map = nullptr; }
        if (out_buf) { g_ov.fn.DestroyBuffer(g_ov.device, out_buf, nullptr); out_buf = VK_NULL_HANDLE; }
        if (out_mem) { g_ov.fn.FreeMemory(g_ov.device, out_mem, nullptr); out_mem = VK_NULL_HANDLE; }
    };

    VkMemoryRequirements req{};
    g_ov.fn.GetBufferMemoryRequirements(g_ov.device, out_buf, &req);
    const uint32_t mtype = FindMemoryType(
        req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mtype == UINT32_MAX) { cleanup(); return false; }

    VkMemoryAllocateInfo mai{};
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize  = req.size;
    mai.memoryTypeIndex = mtype;
    if (g_ov.fn.AllocateMemory(g_ov.device, &mai, nullptr, &out_mem) != VK_SUCCESS) {
        out_mem = VK_NULL_HANDLE;
        cleanup();
        return false;
    }
    if (g_ov.fn.BindBufferMemory(g_ov.device, out_buf, out_mem, 0) != VK_SUCCESS) { cleanup(); return false; }
    if (g_ov.fn.MapMemory(g_ov.device, out_mem, 0, size, 0, &out_map) != VK_SUCCESS) {
        out_map = nullptr;
        cleanup();
        return false;
    }
    return true;
}

bool CreateDeviceImage2D(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage,
                         VkImage& out_img, VkDeviceMemory& out_mem, VkImageView& out_view) noexcept {
    out_img  = VK_NULL_HANDLE;
    out_mem  = VK_NULL_HANDLE;
    out_view = VK_NULL_HANDLE;

    VkImageCreateInfo ici{};
    ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType     = VK_IMAGE_TYPE_2D;
    ici.format        = fmt;
    ici.extent        = {w, h, 1u};
    ici.mipLevels     = 1u;
    ici.arrayLayers   = 1u;
    ici.samples       = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
    ici.usage         = usage;
    ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (g_ov.fn.CreateImage(g_ov.device, &ici, nullptr, &out_img) != VK_SUCCESS) {
        out_img = VK_NULL_HANDLE;
        return false;
    }

    auto cleanup = [&]() noexcept {
        if (out_view) { g_ov.fn.DestroyImageView(g_ov.device, out_view, nullptr); out_view = VK_NULL_HANDLE; }
        if (out_img)  { g_ov.fn.DestroyImage(g_ov.device, out_img, nullptr); out_img = VK_NULL_HANDLE; }
        if (out_mem)  { g_ov.fn.FreeMemory(g_ov.device, out_mem, nullptr); out_mem = VK_NULL_HANDLE; }
    };

    VkMemoryRequirements req{};
    g_ov.fn.GetImageMemoryRequirements(g_ov.device, out_img, &req);
    uint32_t mtype = FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mtype == UINT32_MAX) mtype = FindMemoryType(req.memoryTypeBits, 0u);
    if (mtype == UINT32_MAX) { cleanup(); return false; }

    VkMemoryAllocateInfo mai{};
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize  = req.size;
    mai.memoryTypeIndex = mtype;
    if (g_ov.fn.AllocateMemory(g_ov.device, &mai, nullptr, &out_mem) != VK_SUCCESS) {
        out_mem = VK_NULL_HANDLE;
        cleanup();
        return false;
    }
    if (g_ov.fn.BindImageMemory(g_ov.device, out_img, out_mem, 0) != VK_SUCCESS) { cleanup(); return false; }

    VkImageViewCreateInfo ivci{};
    ivci.sType                           = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image                           = out_img;
    ivci.viewType                        = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format                          = fmt;
    ivci.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
    ivci.subresourceRange.levelCount     = 1u;
    ivci.subresourceRange.layerCount     = 1u;
    if (g_ov.fn.CreateImageView(g_ov.device, &ivci, nullptr, &out_view) != VK_SUCCESS) {
        out_view = VK_NULL_HANDLE;
        cleanup();
        return false;
    }
    return true;
}

bool BuildOverlayResourcesLocked() noexcept {
    if (g_ov.resources_built) return true;
    if (g_ov.init_failed) return false;
    if (!g_ov.device || !g_ov.fn.complete() || !g_ov.has_mem_props ||
        g_ov.swap_images.empty() || g_ov.extent.width == 0u || g_ov.extent.height == 0u) {
        return false;
    }

    // Load SPIR-V modules lazily if not already cached
    if (g_ov.spv_fullscreen_vert.empty()) {
        g_ov.spv_fullscreen_vert = LoadSpirvWords(g_vk_shader_dir + "/fullscreen_tri.vert.spv");
        g_ov.spv_rotor_frag      = LoadSpirvWords(g_vk_shader_dir + "/rdr2_rotor_cone.frag.spv");
        g_ov.spv_rf_frag         = LoadSpirvWords(g_vk_shader_dir + "/rdr2_rf_postprocess.frag.spv");
    }
    if (g_ov.spv_fullscreen_vert.empty() || g_ov.spv_rotor_frag.empty() || g_ov.spv_rf_frag.empty()) {
        g_ov.init_failed = true;
        LogVkOverlay("SPIR-V shader files missing under realdrone_shaders/ — pass-through mode active.");
        return false;
    }

    VkDevice dev = g_ov.device;
    const uint32_t img_count = static_cast<uint32_t>(g_ov.swap_images.size());

    auto make_shader = [&](const std::vector<uint32_t>& words) -> VkShaderModule {
        VkShaderModuleCreateInfo smci{};
        smci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = words.size() * sizeof(uint32_t);
        smci.pCode    = words.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        if (g_ov.fn.CreateShaderModule(dev, &smci, nullptr, &sm) != VK_SUCCESS) return VK_NULL_HANDLE;
        return sm;
    };

    VkShaderModule sm_vert  = make_shader(g_ov.spv_fullscreen_vert);
    VkShaderModule sm_rotor = make_shader(g_ov.spv_rotor_frag);
    VkShaderModule sm_rf    = make_shader(g_ov.spv_rf_frag);
    if (!sm_vert || !sm_rotor || !sm_rf) {
        if (sm_vert)  g_ov.fn.DestroyShaderModule(dev, sm_vert, nullptr);
        if (sm_rotor) g_ov.fn.DestroyShaderModule(dev, sm_rotor, nullptr);
        if (sm_rf)    g_ov.fn.DestroyShaderModule(dev, sm_rf, nullptr);
        g_ov.init_failed = true;
        LogVkOverlay("vkCreateShaderModule failed.");
        return false;
    }

    auto cleanup_shaders = [&]() {
        g_ov.fn.DestroyShaderModule(dev, sm_vert, nullptr);
        g_ov.fn.DestroyShaderModule(dev, sm_rotor, nullptr);
        g_ov.fn.DestroyShaderModule(dev, sm_rf, nullptr);
    };

    // 1. Command pool + descriptor pool + linear clamp sampler
    VkCommandPoolCreateInfo cpci{};
    cpci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = g_ov.gfx_queue_family;
    if (g_ov.fn.CreateCommandPool(dev, &cpci, nullptr, &g_ov.cmd_pool) != VK_SUCCESS) {
        cleanup_shaders(); DestroySwapchainOverlayResourcesLocked(); g_ov.init_failed = true; return false;
    }

    VkDescriptorPoolSize pool_sizes[2]{};
    pool_sizes[0].type            = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    pool_sizes[0].descriptorCount = img_count + 2u;
    pool_sizes[1].type            = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    pool_sizes[1].descriptorCount = 4u;
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets       = img_count + 2u;
    dpci.poolSizeCount = 2u;
    dpci.pPoolSizes    = pool_sizes;
    if (g_ov.fn.CreateDescriptorPool(dev, &dpci, nullptr, &g_ov.desc_pool) != VK_SUCCESS) {
        cleanup_shaders(); DestroySwapchainOverlayResourcesLocked(); g_ov.init_failed = true; return false;
    }

    VkSamplerCreateInfo sci{};
    sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter    = VK_FILTER_LINEAR;
    sci.minFilter    = VK_FILTER_LINEAR;
    sci.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (g_ov.fn.CreateSampler(dev, &sci, nullptr, &g_ov.linear_sampler) != VK_SUCCESS) {
        cleanup_shaders(); DestroySwapchainOverlayResourcesLocked(); g_ov.init_failed = true; return false;
    }

    // Dedicated nearest-neighbor clamp sampler for razor-sharp MAX7456 / Betaflight bitmap OSD glyphs
    VkSamplerCreateInfo nsci = sci;
    nsci.magFilter = VK_FILTER_NEAREST;
    nsci.minFilter = VK_FILTER_NEAREST;
    if (g_ov.fn.CreateSampler(dev, &nsci, nullptr, &g_ov.nearest_sampler) != VK_SUCCESS) {
        cleanup_shaders(); DestroySwapchainOverlayResourcesLocked(); g_ov.init_failed = true; return false;
    }

    // 2. Scene copy image (for Pass 2 sampling) + OSD RGBA8 texture
    if (g_ov.can_transfer_src) {
        if (!CreateDeviceImage2D(g_ov.extent.width, g_ov.extent.height, g_ov.format,
                                 VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                 g_ov.scene_copy_img, g_ov.scene_copy_mem, g_ov.scene_copy_view)) {
            g_ov.can_transfer_src = false;
        }
    }
    if (!CreateDeviceImage2D(kOsdTexW, kOsdTexH, VK_FORMAT_R8G8B8A8_UNORM,
                             VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                             g_ov.osd_img, g_ov.osd_mem, g_ov.osd_view)) {
        cleanup_shaders(); DestroySwapchainOverlayResourcesLocked(); g_ov.init_failed = true; return false;
    }

    // 3. Pass 1: Post-TAA Rolling-Shutter Rotor Cone (premultiplied alpha over swapchain)
    {
        VkDescriptorSetLayoutBinding b0{};
        b0.binding         = 0u;
        b0.descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        b0.descriptorCount = 1u;
        b0.stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT;
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 1u;
        dslci.pBindings    = &b0;
        if (g_ov.fn.CreateDescriptorSetLayout(dev, &dslci, nullptr, &g_ov.dsl_pass1) != VK_SUCCESS) {
            cleanup_shaders(); DestroySwapchainOverlayResourcesLocked(); g_ov.init_failed = true; return false;
        }

        VkPipelineLayoutCreateInfo plci{};
        plci.sType          = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts    = &g_ov.dsl_pass1;
        if (g_ov.fn.CreatePipelineLayout(dev, &plci, nullptr, &g_ov.pl_pass1) != VK_SUCCESS) {
            cleanup_shaders(); DestroySwapchainOverlayResourcesLocked(); g_ov.init_failed = true; return false;
        }

        VkAttachmentDescription att{};
        att.format         = g_ov.format;
        att.samples        = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp         = VK_ATTACHMENT_LOAD_OP_LOAD;
        att.storeOp        = VK_ATTACHMENT_STORE_OP_STORE;
        att.stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att.initialLayout  = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        att.finalLayout    = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

        VkAttachmentReference cref{0u, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sp{};
        sp.pipelineBindPoint    = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sp.colorAttachmentCount = 1u;
        sp.pColorAttachments    = &cref;

        // Cover graphics, compute (DLSS/post-FX), and transfer writes performed by RDR2 prior to Present
        VkSubpassDependency dep{};
        dep.srcSubpass    = VK_SUBPASS_EXTERNAL;
        dep.dstSubpass    = 0u;
        dep.srcStageMask  = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        dep.dstStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

        VkRenderPassCreateInfo rpci{};
        rpci.sType           = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpci.attachmentCount = 1u;
        rpci.pAttachments    = &att;
        rpci.subpassCount    = 1u;
        rpci.pSubpasses      = &sp;
        rpci.dependencyCount = 1u;
        rpci.pDependencies   = &dep;
        if (g_ov.fn.CreateRenderPass(dev, &rpci, nullptr, &g_ov.rp_pass1) != VK_SUCCESS) {
            cleanup_shaders(); DestroySwapchainOverlayResourcesLocked(); g_ov.init_failed = true; return false;
        }

        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage  = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = sm_vert;
        stages[0].pName  = "main";
        stages[1].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage  = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = sm_rotor;
        stages[1].pName  = "main";

        VkPipelineVertexInputStateCreateInfo   vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 0, nullptr, 0, nullptr};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkPipelineViewportStateCreateInfo      vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1u, nullptr, 1u, nullptr};
        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode    = VK_CULL_MODE_NONE;
        rs.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth   = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineColorBlendAttachmentState cba{};
        cba.blendEnable         = VK_TRUE;
        cba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.colorBlendOp        = VK_BLEND_OP_ADD;
        cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.alphaBlendOp        = VK_BLEND_OP_ADD;
        cba.colorWriteMask      = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 1u;
        cb.pAttachments    = &cba;

        VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2u, dyn_states};

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.stageCount          = 2u;
        gpci.pStages             = stages;
        gpci.pVertexInputState   = &vi;
        gpci.pInputAssemblyState = &ia;
        gpci.pViewportState      = &vp;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState   = &ms;
        gpci.pColorBlendState    = &cb;
        gpci.pDynamicState       = &dyn;
        gpci.layout              = g_ov.pl_pass1;
        gpci.renderPass          = g_ov.rp_pass1;
        if (g_ov.fn.CreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1u, &gpci, nullptr, &g_ov.pipe_pass1) != VK_SUCCESS) {
            cleanup_shaders(); DestroySwapchainOverlayResourcesLocked(); g_ov.init_failed = true; return false;
        }
    }

    // 4. Pass 2: 5.8 GHz Analog NTSC / HDZero 36-Slice RF Link + MAX7456/HD OSD
    if (g_ov.can_transfer_src && g_ov.scene_copy_view) {
        VkDescriptorSetLayoutBinding bindings[2]{};
        bindings[0].binding         = 0u;
        bindings[0].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[0].descriptorCount = 1u;
        bindings[0].stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT;
        bindings[1].binding         = 1u;
        bindings[1].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[1].descriptorCount = 1u;
        bindings[1].stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT;
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 2u;
        dslci.pBindings    = bindings;
        if (g_ov.fn.CreateDescriptorSetLayout(dev, &dslci, nullptr, &g_ov.dsl_pass2) != VK_SUCCESS) {
            cleanup_shaders(); DestroySwapchainOverlayResourcesLocked(); g_ov.init_failed = true; return false;
        }

        VkPushConstantRange pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0u, static_cast<uint32_t>(sizeof(RfLinkPushConstantsGpu))};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount         = 1u;
        plci.pSetLayouts            = &g_ov.dsl_pass2;
        plci.pushConstantRangeCount = 1u;
        plci.pPushConstantRanges    = &pcr;
        if (g_ov.fn.CreatePipelineLayout(dev, &plci, nullptr, &g_ov.pl_pass2) != VK_SUCCESS) {
            cleanup_shaders(); DestroySwapchainOverlayResourcesLocked(); g_ov.init_failed = true; return false;
        }

        VkAttachmentDescription att{};
        att.format         = g_ov.format;
        att.samples        = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp         = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att.storeOp        = VK_ATTACHMENT_STORE_OP_STORE;
        att.stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att.initialLayout  = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        att.finalLayout    = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

        VkAttachmentReference cref{0u, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sp{};
        sp.pipelineBindPoint    = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sp.colorAttachmentCount = 1u;
        sp.pColorAttachments    = &cref;

        VkSubpassDependency deps[2]{};
        deps[0].srcSubpass    = VK_SUBPASS_EXTERNAL;
        deps[0].dstSubpass    = 0u;
        deps[0].srcStageMask  = VK_PIPELINE_STAGE_TRANSFER_BIT;
        deps[0].dstStageMask  = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        deps[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        deps[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

        deps[1].srcSubpass    = 0u;
        deps[1].dstSubpass    = VK_SUBPASS_EXTERNAL;
        deps[1].srcStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        deps[1].dstStageMask  = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
        deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        deps[1].dstAccessMask = 0u;

        VkRenderPassCreateInfo rpci{};
        rpci.sType           = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpci.attachmentCount = 1u;
        rpci.pAttachments    = &att;
        rpci.subpassCount    = 1u;
        rpci.pSubpasses      = &sp;
        rpci.dependencyCount = 2u;
        rpci.pDependencies   = deps;
        if (g_ov.fn.CreateRenderPass(dev, &rpci, nullptr, &g_ov.rp_pass2) != VK_SUCCESS) {
            cleanup_shaders(); DestroySwapchainOverlayResourcesLocked(); g_ov.init_failed = true; return false;
        }

        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage  = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = sm_vert;
        stages[0].pName  = "main";
        stages[1].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage  = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = sm_rf;
        stages[1].pName  = "main";

        VkPipelineVertexInputStateCreateInfo   vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 0, nullptr, 0, nullptr};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkPipelineViewportStateCreateInfo      vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1u, nullptr, 1u, nullptr};
        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode    = VK_CULL_MODE_NONE;
        rs.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth   = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineColorBlendAttachmentState cba{};
        cba.blendEnable    = VK_FALSE;
        cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                             VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 1u;
        cb.pAttachments    = &cba;

        VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2u, dyn_states};

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.stageCount          = 2u;
        gpci.pStages             = stages;
        gpci.pVertexInputState   = &vi;
        gpci.pInputAssemblyState = &ia;
        gpci.pViewportState      = &vp;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState   = &ms;
        gpci.pColorBlendState    = &cb;
        gpci.pDynamicState       = &dyn;
        gpci.layout              = g_ov.pl_pass2;
        gpci.renderPass          = g_ov.rp_pass2;
        if (g_ov.fn.CreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1u, &gpci, nullptr, &g_ov.pipe_pass2) != VK_SUCCESS) {
            cleanup_shaders(); DestroySwapchainOverlayResourcesLocked(); g_ov.init_failed = true; return false;
        }

        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool     = g_ov.desc_pool;
        dsai.descriptorSetCount = 1u;
        dsai.pSetLayouts        = &g_ov.dsl_pass2;
        if (g_ov.fn.AllocateDescriptorSets(dev, &dsai, &g_ov.desc_pass2) != VK_SUCCESS) {
            cleanup_shaders(); DestroySwapchainOverlayResourcesLocked(); g_ov.init_failed = true; return false;
        }

        VkDescriptorImageInfo img_infos[2]{};
        img_infos[0] = {g_ov.linear_sampler,  g_ov.scene_copy_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        img_infos[1] = {g_ov.nearest_sampler, g_ov.osd_view,        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet writes[2]{};
        for (uint32_t b = 0; b < 2u; ++b) {
            writes[b].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[b].dstSet          = g_ov.desc_pass2;
            writes[b].dstBinding      = b;
            writes[b].descriptorCount = 1u;
            writes[b].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[b].pImageInfo      = &img_infos[b];
        }
        g_ov.fn.UpdateDescriptorSets(dev, 2u, writes, 0u, nullptr);
    }

    cleanup_shaders();

    // 5. Per-swapchain-image framebuffers, command buffers, UBOs, OSD staging buffers & sync objects
    g_ov.frames.resize(img_count);
    std::vector<VkCommandBuffer> cmds(img_count, VK_NULL_HANDLE);
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool        = g_ov.cmd_pool;
    cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = img_count;
    if (g_ov.fn.AllocateCommandBuffers(dev, &cbai, cmds.data()) != VK_SUCCESS) {
        DestroySwapchainOverlayResourcesLocked(); g_ov.init_failed = true; return false;
    }

    const VkDeviceSize osd_stage_bytes = static_cast<VkDeviceSize>(kOsdTexW) * kOsdTexH * 4u;
    for (uint32_t i = 0; i < img_count; ++i) {
        OverlayFrameRes& fr = g_ov.frames[i];
        fr.swap_image = g_ov.swap_images[i];
        fr.cmd        = cmds[i];

        VkImageViewCreateInfo ivci{};
        ivci.sType                       = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image                       = fr.swap_image;
        ivci.viewType                    = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format                      = g_ov.format;
        ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        ivci.subresourceRange.levelCount = 1u;
        ivci.subresourceRange.layerCount = 1u;
        if (g_ov.fn.CreateImageView(dev, &ivci, nullptr, &fr.swap_view) != VK_SUCCESS) {
            DestroySwapchainOverlayResourcesLocked(); g_ov.init_failed = true; return false;
        }

        VkFramebufferCreateInfo fbci{};
        fbci.sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbci.renderPass      = g_ov.rp_pass1;
        fbci.attachmentCount = 1u;
        fbci.pAttachments    = &fr.swap_view;
        fbci.width           = g_ov.extent.width;
        fbci.height          = g_ov.extent.height;
        fbci.layers          = 1u;
        if (g_ov.fn.CreateFramebuffer(dev, &fbci, nullptr, &fr.fb_pass1) != VK_SUCCESS) {
            DestroySwapchainOverlayResourcesLocked(); g_ov.init_failed = true; return false;
        }
        if (g_ov.rp_pass2) {
            fbci.renderPass = g_ov.rp_pass2;
            if (g_ov.fn.CreateFramebuffer(dev, &fbci, nullptr, &fr.fb_pass2) != VK_SUCCESS) {
                DestroySwapchainOverlayResourcesLocked(); g_ov.init_failed = true; return false;
            }
        }

        // Create fence unsignaled + fence_submitted=false so failed submits never deadlock future waits
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0u};
        VkSemaphoreCreateInfo smci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, nullptr, 0u};
        fr.fence_submitted = false;
        if (g_ov.fn.CreateFence(dev, &fci, nullptr, &fr.fence) != VK_SUCCESS ||
            g_ov.fn.CreateSemaphore(dev, &smci, nullptr, &fr.done_sem) != VK_SUCCESS) {
            DestroySwapchainOverlayResourcesLocked(); g_ov.init_failed = true; return false;
        }

        if (!CreateHostBuffer(sizeof(Rdr2RotorOverlayUbo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                              fr.ubo_buf, fr.ubo_mem, fr.ubo_mapped) ||
            !CreateHostBuffer(osd_stage_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                              fr.osd_stage_buf, fr.osd_stage_mem, fr.osd_stage_mapped)) {
            DestroySwapchainOverlayResourcesLocked(); g_ov.init_failed = true; return false;
        }

        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool     = g_ov.desc_pool;
        dsai.descriptorSetCount = 1u;
        dsai.pSetLayouts        = &g_ov.dsl_pass1;
        if (g_ov.fn.AllocateDescriptorSets(dev, &dsai, &fr.desc_pass1) != VK_SUCCESS) {
            DestroySwapchainOverlayResourcesLocked(); g_ov.init_failed = true; return false;
        }
        VkDescriptorBufferInfo bi{fr.ubo_buf, 0, sizeof(Rdr2RotorOverlayUbo)};
        VkWriteDescriptorSet w{};
        w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet          = fr.desc_pass1;
        w.dstBinding      = 0u;
        w.descriptorCount = 1u;
        w.descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w.pBufferInfo     = &bi;
        g_ov.fn.UpdateDescriptorSets(dev, 1u, &w, 0u, nullptr);
    }

    g_ov.resources_built      = true;
    g_vk_stats.pipeline_ready = true;
    char buf[224]{};
    std::snprintf(buf, sizeof(buf),
                  "Post-TAA Vulkan overlay pipelines READY (%ux%u, fmt=%u, enc=%u, %u images, pass2_rf=%s).",
                  g_ov.extent.width, g_ov.extent.height,
                  static_cast<unsigned>(g_ov.format),
                  static_cast<unsigned>(g_ov.color_encoding),
                  img_count,
                  g_ov.pipe_pass2 ? "ON" : "OFF");
    LogVkOverlay(buf);
    return true;
}

VkResult VKAPI_CALL Detour_vkCreateInstance(
    const VkInstanceCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkInstance* pInstance)
{
    const VkResult res = g_orig_vkCreateInstance(pCreateInfo, pAllocator, pInstance);
    if (res == VK_SUCCESS && pInstance && *pInstance && g_orig_vkGetInstanceProcAddr) {
        std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
        g_ov.instance = *pInstance;
        g_ov.GetPhysMemProps = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
            g_orig_vkGetInstanceProcAddr(*pInstance, "vkGetPhysicalDeviceMemoryProperties"));
        g_ov.GetPhysQueueProps = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
            g_orig_vkGetInstanceProcAddr(*pInstance, "vkGetPhysicalDeviceQueueFamilyProperties"));
        g_ov.GetPhysSurfCaps = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR>(
            g_orig_vkGetInstanceProcAddr(*pInstance, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR"));
    }
    return res;
}

VkResult VKAPI_CALL Detour_vkCreateDevice(
    VkPhysicalDevice physicalDevice,
    const VkDeviceCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkDevice* pDevice)
{
    const VkResult res = g_orig_vkCreateDevice(physicalDevice, pCreateInfo, pAllocator, pDevice);
    if (res == VK_SUCCESS && pDevice && *pDevice) {
        std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
        g_ov.physical_device = physicalDevice;
        g_ov.device          = *pDevice;
        g_ov.init_failed     = false;

        if (g_ov.GetPhysMemProps) {
            g_ov.GetPhysMemProps(physicalDevice, &g_ov.mem_props);
            g_ov.has_mem_props = true;
        }
        g_ov.gfx_queue_family = (pCreateInfo && pCreateInfo->queueCreateInfoCount > 0u)
                                    ? pCreateInfo->pQueueCreateInfos[0].queueFamilyIndex
                                    : 0u;
        if (g_ov.GetPhysQueueProps && pCreateInfo) {
            uint32_t qcount = 0u;
            g_ov.GetPhysQueueProps(physicalDevice, &qcount, nullptr);
            if (qcount > 0u && qcount <= 64u) {
                std::vector<VkQueueFamilyProperties> qprops(qcount);
                g_ov.GetPhysQueueProps(physicalDevice, &qcount, qprops.data());
                for (uint32_t i = 0; i < pCreateInfo->queueCreateInfoCount; ++i) {
                    const uint32_t fam = pCreateInfo->pQueueCreateInfos[i].queueFamilyIndex;
                    if (fam < qcount && (qprops[fam].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0u) {
                        g_ov.gfx_queue_family = fam;
                        break;
                    }
                }
            }
        }
        LoadDeviceDispatch(*pDevice);
        LogVkOverlay("Captured RDR2 VkDevice + dispatch table.");
    }
    return res;
}

void VKAPI_CALL Detour_vkDestroyDevice(
    VkDevice device,
    const VkAllocationCallbacks* pAllocator)
{
    PFN_vkDestroyDevice orig_destroy = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
        orig_destroy = g_orig_vkDestroyDevice;
        if (g_ov.device == device) {
            DestroySwapchainOverlayResourcesLocked();
            g_ov.device          = VK_NULL_HANDLE;
            g_ov.physical_device = VK_NULL_HANDLE;
            g_ov.has_mem_props   = false;
            g_ov.fn              = {};
            g_ov.swapchain       = VK_NULL_HANDLE;
            g_ov.format          = VK_FORMAT_UNDEFINED;
            g_ov.color_space     = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
            g_ov.color_encoding  = SwapchainColorEncoding::UnormSrgbEncoded;
            g_ov.extent          = {0u, 0u};
            g_ov.init_failed     = false;
            g_ov.swap_images.clear();
        }
    }
    if (orig_destroy) {
        orig_destroy(device, pAllocator);
    }
}

VkResult VKAPI_CALL Detour_vkCreateSwapchainKHR(
    VkDevice device,
    const VkSwapchainCreateInfoKHR* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkSwapchainKHR* pSwapchain)
{
    VkSwapchainCreateInfoKHR mod_ci{};
    const VkSwapchainCreateInfoKHR* use_ci = pCreateInfo;
    bool can_transfer_src = false;
    PFN_vkCreateSwapchainKHR orig_create = nullptr;

    {
        std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
        orig_create = g_orig_vkCreateSwapchainKHR;
    }
    if (!orig_create) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    if (pCreateInfo) {
        mod_ci = *pCreateInfo;
        VkImageUsageFlags supported = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        {
            std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
            if (g_ov.GetPhysSurfCaps && g_ov.physical_device && mod_ci.surface) {
                VkSurfaceCapabilitiesKHR caps{};
                if (g_ov.GetPhysSurfCaps(g_ov.physical_device, mod_ci.surface, &caps) == VK_SUCCESS) {
                    supported = caps.supportedUsageFlags;
                }
            }
        }
        if ((supported & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0u) {
            mod_ci.imageUsage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        }
        if ((supported & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0u) {
            mod_ci.imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        }
        can_transfer_src = (mod_ci.imageUsage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0u;
        use_ci = &mod_ci;
    }

    const VkResult res = orig_create(device, use_ci, pAllocator, pSwapchain);
    if (res == VK_SUCCESS && use_ci && pSwapchain && *pSwapchain != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
        const VkDevice prev_device = g_ov.device;
        DestroySwapchainOverlayResourcesLocked();
        g_ov.device = device;
        if (device != prev_device || !g_ov.fn.complete()) {
            LoadDeviceDispatch(device);
        }
        g_ov.swapchain        = *pSwapchain;
        g_ov.format           = use_ci->imageFormat;
        g_ov.color_space      = use_ci->imageColorSpace;
        g_ov.color_encoding   = ClassifySwapchainColorEncoding(g_ov.format, g_ov.color_space);
        g_ov.extent           = use_ci->imageExtent;
        g_ov.can_transfer_src = can_transfer_src;
        g_ov.init_failed      = false;
        g_ov.swap_images.clear();

        if (g_ov.fn.GetSwapchainImagesKHR) {
            uint32_t img_count = 0u;
            if (g_ov.fn.GetSwapchainImagesKHR(device, *pSwapchain, &img_count, nullptr) == VK_SUCCESS && img_count > 0u) {
                g_ov.swap_images.resize(img_count);
                const VkResult img_res = g_ov.fn.GetSwapchainImagesKHR(
                    device, *pSwapchain, &img_count, g_ov.swap_images.data());
                if (img_res == VK_SUCCESS || img_res == VK_INCOMPLETE) {
                    g_ov.swap_images.resize(img_count);
                } else {
                    g_ov.swap_images.clear();
                }
            }
        }

        g_vk_stats.active_api       = Rdr2GraphicsApi::Vulkan;
        g_vk_stats.swapchain_width  = use_ci->imageExtent.width;
        g_vk_stats.swapchain_height = use_ci->imageExtent.height;
        g_vk_stats.swapchain_images = static_cast<uint32_t>(g_ov.swap_images.size());
    }
    return res;
}

void VKAPI_CALL Detour_vkDestroySwapchainKHR(
    VkDevice device,
    VkSwapchainKHR swapchain,
    const VkAllocationCallbacks* pAllocator)
{
    PFN_vkDestroySwapchainKHR orig_destroy = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
        orig_destroy = g_orig_vkDestroySwapchainKHR;
        if (g_ov.swapchain == swapchain) {
            DestroySwapchainOverlayResourcesLocked();
            g_ov.swapchain = VK_NULL_HANDLE;
            g_ov.swap_images.clear();
        }
    }
    if (orig_destroy) {
        orig_destroy(device, swapchain, pAllocator);
    }
}

VkResult VKAPI_CALL Detour_vkQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* pPresentInfo) {
    // Runs post-TAA / post-DLSS directly on RDR2's Vulkan swapchain (NO sl.interposer.dll!)
    PFN_vkQueuePresentKHR orig_present = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
        orig_present = g_orig_vkQueuePresentKHR;
    }
    if (!orig_present) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!pPresentInfo || pPresentInfo->swapchainCount != 1u ||
        !pPresentInfo->pSwapchains || !pPresentInfo->pImageIndices) {
        return orig_present(queue, pPresentInfo);
    }

    VkPresentInfoKHR mod_present = *pPresentInfo;
    VkSemaphore      wait_sem    = VK_NULL_HANDLE;
    bool             submitted   = false;

    {
        std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
        g_vk_stats.present_frames++;

        Rdr2VulkanHook* owner = g_vk_hook_owner;
        WineShmClient*  shm   = g_vk_shm_client;
        const OverlayMode mode = owner ? owner->GetOverlayMode() : OverlayMode::Disabled;

        if (owner && owner->IsFlightActive() && mode != OverlayMode::Disabled &&
            shm && shm->IsConnected() &&
            pPresentInfo->pSwapchains[0] == g_ov.swapchain) {
            const uint32_t img_idx = pPresentInfo->pImageIndices[0];
            fpv::shm::ShmHostRenderSnapshot snap{};
            if (BuildOverlayResourcesLocked() &&
                img_idx < static_cast<uint32_t>(g_ov.frames.size()) &&
                shm->ReadLatestRenderSnapshot(snap)) {

                OverlayFrameRes& fr = g_ov.frames[img_idx];
                const uint32_t seed = ++g_vk_frame_seed;

                const Rdr2RotorOverlayUbo ubo = BuildRotorOverlayUbo(
                    snap, g_ov.extent.width, g_ov.extent.height,
                    0.0083f, 0.0010f, g_ov.color_encoding);
                const RfLinkPushConstantsGpu pc = BuildRfLinkPushConstants(
                    snap, mode, seed, g_ov.color_encoding);
                const bool use_pass2 = (g_ov.pipe_pass2 != VK_NULL_HANDLE &&
                                        fr.fb_pass2 != VK_NULL_HANDLE &&
                                        g_ov.scene_copy_img != VK_NULL_HANDLE);

                bool frame_slot_ready = true;
                if (fr.fence_submitted) {
                    if (g_ov.fn.WaitForFences(g_ov.device, 1u, &fr.fence, VK_TRUE, 500000000ULL) == VK_SUCCESS &&
                        g_ov.fn.ResetFences(g_ov.device, 1u, &fr.fence) == VK_SUCCESS) {
                        fr.fence_submitted = false;
                    } else {
                        frame_slot_ready = false;
                    }
                }

                if (frame_slot_ready) {
                    std::memcpy(fr.ubo_mapped, &ubo, sizeof(ubo));
                    if (use_pass2) {
                        const OsdCellGrid osd = FormatTelemetryOsdGrid(snap, mode);
                        RasterizeOsdGridIntoFixedTexture(
                            osd, static_cast<uint8_t*>(fr.osd_stage_mapped), kOsdTexW, kOsdTexH);
                    }

                    if (g_ov.fn.ResetCommandBuffer(fr.cmd, 0u) == VK_SUCCESS) {
                        VkCommandBufferBeginInfo cbbi{};
                        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

                        if (g_ov.fn.BeginCommandBuffer(fr.cmd, &cbbi) == VK_SUCCESS) {
                            VkViewport vp{0.0f, 0.0f,
                                          static_cast<float>(g_ov.extent.width),
                                          static_cast<float>(g_ov.extent.height),
                                          0.0f, 1.0f};
                            VkRect2D sc{{0, 0}, g_ov.extent};

                            // Upload freshly rasterized OSD texture (432x240 RGBA8) only when Pass 2 runs
                            if (use_pass2) {
                                VkImageMemoryBarrier osd_to_dst{};
                                osd_to_dst.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                                osd_to_dst.srcAccessMask       = g_ov.osd_initialized
                                                                     ? VkAccessFlags{VK_ACCESS_SHADER_READ_BIT}
                                                                     : VkAccessFlags{0u};
                                osd_to_dst.dstAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT;
                                osd_to_dst.oldLayout           = g_ov.osd_initialized
                                                                     ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                                                     : VK_IMAGE_LAYOUT_UNDEFINED;
                                osd_to_dst.newLayout           = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                                osd_to_dst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                osd_to_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                osd_to_dst.image               = g_ov.osd_img;
                                osd_to_dst.subresourceRange    = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
                                g_ov.fn.CmdPipelineBarrier(
                                    fr.cmd,
                                    g_ov.osd_initialized ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
                                                         : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                    VK_PIPELINE_STAGE_TRANSFER_BIT, 0u, 0u, nullptr, 0u, nullptr, 1u, &osd_to_dst);

                                VkBufferImageCopy bic{};
                                bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
                                bic.imageExtent      = {kOsdTexW, kOsdTexH, 1u};
                                g_ov.fn.CmdCopyBufferToImage(
                                    fr.cmd, fr.osd_stage_buf, g_ov.osd_img,
                                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &bic);

                                VkImageMemoryBarrier osd_to_read = osd_to_dst;
                                osd_to_read.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                                osd_to_read.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                                osd_to_read.oldLayout     = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                                osd_to_read.newLayout     = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                                g_ov.fn.CmdPipelineBarrier(
                                    fr.cmd,
                                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                    0u, 0u, nullptr, 0u, nullptr, 1u, &osd_to_read);
                            }

                            // Pass 1: Post-TAA CMOS Rolling-Shutter Rotor Cone (z_near = 5 mm)
                            VkRenderPassBeginInfo rp1{};
                            rp1.sType       = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
                            rp1.renderPass  = g_ov.rp_pass1;
                            rp1.framebuffer = fr.fb_pass1;
                            rp1.renderArea  = sc;
                            g_ov.fn.CmdBeginRenderPass(fr.cmd, &rp1, VK_SUBPASS_CONTENTS_INLINE);
                            g_ov.fn.CmdBindPipeline(fr.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_ov.pipe_pass1);
                            g_ov.fn.CmdSetViewport(fr.cmd, 0u, 1u, &vp);
                            g_ov.fn.CmdSetScissor(fr.cmd, 0u, 1u, &sc);
                            g_ov.fn.CmdBindDescriptorSets(
                                fr.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_ov.pl_pass1,
                                0u, 1u, &fr.desc_pass1, 0u, nullptr);
                            g_ov.fn.CmdDraw(fr.cmd, 3u, 1u, 0u, 0u);
                            g_ov.fn.CmdEndRenderPass(fr.cmd);

                            // Pass 2: 5.8 GHz Analog NTSC / HDZero 36-Slice RF Link + MAX7456/HD OSD
                            if (use_pass2) {
                                VkImageMemoryBarrier pre_copy[2]{};
                                pre_copy[0].sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                                pre_copy[0].srcAccessMask       = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                                pre_copy[0].dstAccessMask       = VK_ACCESS_TRANSFER_READ_BIT;
                                pre_copy[0].oldLayout           = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                                pre_copy[0].newLayout           = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                                pre_copy[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                pre_copy[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                pre_copy[0].image               = fr.swap_image;
                                pre_copy[0].subresourceRange    = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};

                                pre_copy[1].sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                                pre_copy[1].srcAccessMask       = g_ov.scene_copy_initialized
                                                                      ? VkAccessFlags{VK_ACCESS_SHADER_READ_BIT}
                                                                      : VkAccessFlags{0u};
                                pre_copy[1].dstAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT;
                                pre_copy[1].oldLayout           = g_ov.scene_copy_initialized
                                                                      ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                                                      : VK_IMAGE_LAYOUT_UNDEFINED;
                                pre_copy[1].newLayout           = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                                pre_copy[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                pre_copy[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                pre_copy[1].image               = g_ov.scene_copy_img;
                                pre_copy[1].subresourceRange    = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};

                                const VkPipelineStageFlags pre_copy_src_stage =
                                    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                    (g_ov.scene_copy_initialized ? VkPipelineStageFlags{VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT}
                                                                 : VkPipelineStageFlags{0u});
                                g_ov.fn.CmdPipelineBarrier(
                                    fr.cmd,
                                    pre_copy_src_stage, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                    0u, 0u, nullptr, 0u, nullptr, 2u, pre_copy);

                                VkImageCopy ic{};
                                ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
                                ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
                                ic.extent         = {g_ov.extent.width, g_ov.extent.height, 1u};
                                g_ov.fn.CmdCopyImage(
                                    fr.cmd,
                                    fr.swap_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    g_ov.scene_copy_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    1u, &ic);

                                VkImageMemoryBarrier copy_to_read = pre_copy[1];
                                copy_to_read.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                                copy_to_read.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                                copy_to_read.oldLayout     = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                                copy_to_read.newLayout     = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                                g_ov.fn.CmdPipelineBarrier(
                                    fr.cmd,
                                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                    0u, 0u, nullptr, 0u, nullptr, 1u, &copy_to_read);

                                VkRenderPassBeginInfo rp2{};
                                rp2.sType       = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
                                rp2.renderPass  = g_ov.rp_pass2;
                                rp2.framebuffer = fr.fb_pass2;
                                rp2.renderArea  = sc;
                                g_ov.fn.CmdBeginRenderPass(fr.cmd, &rp2, VK_SUBPASS_CONTENTS_INLINE);
                                g_ov.fn.CmdBindPipeline(fr.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_ov.pipe_pass2);
                                g_ov.fn.CmdSetViewport(fr.cmd, 0u, 1u, &vp);
                                g_ov.fn.CmdSetScissor(fr.cmd, 0u, 1u, &sc);
                                g_ov.fn.CmdBindDescriptorSets(
                                    fr.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_ov.pl_pass2,
                                    0u, 1u, &g_ov.desc_pass2, 0u, nullptr);
                                g_ov.fn.CmdPushConstants(
                                    fr.cmd, g_ov.pl_pass2, VK_SHADER_STAGE_FRAGMENT_BIT,
                                    0u, static_cast<uint32_t>(sizeof(pc)), &pc);
                                g_ov.fn.CmdDraw(fr.cmd, 3u, 1u, 0u, 0u);
                                g_ov.fn.CmdEndRenderPass(fr.cmd);
                            } else {
                                // Transition swapchain image cleanly back to PRESENT_SRC_KHR when Pass 2 unavailable
                                VkImageMemoryBarrier back_to_present{};
                                back_to_present.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                                back_to_present.srcAccessMask       = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                                back_to_present.dstAccessMask       = 0u;
                                back_to_present.oldLayout           = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                                back_to_present.newLayout           = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
                                back_to_present.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                back_to_present.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                back_to_present.image               = fr.swap_image;
                                back_to_present.subresourceRange    = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
                                g_ov.fn.CmdPipelineBarrier(
                                    fr.cmd,
                                    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                    0u, 0u, nullptr, 0u, nullptr, 1u, &back_to_present);
                            }

                            if (g_ov.fn.EndCommandBuffer(fr.cmd) == VK_SUCCESS) {
                                // Stack-allocated wait stage array avoids per-frame heap allocation at 144 Hz
                                VkPipelineStageFlags wait_stages_stack[16];
                                std::vector<VkPipelineStageFlags> wait_stages_heap;
                                const VkPipelineStageFlags* wait_stages_ptr = nullptr;
                                if (pPresentInfo->waitSemaphoreCount > 0u) {
                                    if (pPresentInfo->waitSemaphoreCount <= 16u) {
                                        for (uint32_t w = 0; w < pPresentInfo->waitSemaphoreCount; ++w) {
                                            wait_stages_stack[w] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
                                        }
                                        wait_stages_ptr = wait_stages_stack;
                                    } else {
                                        wait_stages_heap.assign(
                                            pPresentInfo->waitSemaphoreCount, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
                                        wait_stages_ptr = wait_stages_heap.data();
                                    }
                                }

                                VkSubmitInfo si{};
                                si.sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                                si.waitSemaphoreCount   = pPresentInfo->waitSemaphoreCount;
                                si.pWaitSemaphores      = pPresentInfo->pWaitSemaphores;
                                si.pWaitDstStageMask    = wait_stages_ptr;
                                si.commandBufferCount   = 1u;
                                si.pCommandBuffers      = &fr.cmd;
                                si.signalSemaphoreCount = 1u;
                                si.pSignalSemaphores    = &fr.done_sem;

                                if (g_ov.fn.QueueSubmit(queue, 1u, &si, fr.fence) == VK_SUCCESS) {
                                    fr.fence_submitted = true;
                                    if (use_pass2) {
                                        g_ov.osd_initialized        = true;
                                        g_ov.scene_copy_initialized = true;
                                    }
                                    wait_sem  = fr.done_sem;
                                    submitted = true;
                                    g_vk_stats.overlay_draws++;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (submitted) {
        mod_present.waitSemaphoreCount = 1u;
        mod_present.pWaitSemaphores    = &wait_sem;
        return orig_present(queue, &mod_present);
    }
    return orig_present(queue, pPresentInfo);
}

PFN_vkVoidFunction VKAPI_CALL Detour_vkGetDeviceProcAddr(VkDevice device, const char* pName) {
    PFN_vkGetDeviceProcAddr orig_gdpa = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
        orig_gdpa = g_orig_vkGetDeviceProcAddr;
    }
    if (!orig_gdpa) return nullptr;
    PFN_vkVoidFunction fn = orig_gdpa(device, pName);
    if (!fn || !pName) return fn;

    auto intercept = [&](const char* target_name, auto& orig_slot, PFN_vkVoidFunction detour_fn) -> PFN_vkVoidFunction {
        if (std::strcmp(pName, target_name) != 0) return nullptr;
        std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
        if (!orig_slot && fn != detour_fn) {
            orig_slot = reinterpret_cast<std::remove_reference_t<decltype(orig_slot)>>(fn);
        }
        return detour_fn;
    };

    if (auto r = intercept("vkQueuePresentKHR", g_orig_vkQueuePresentKHR,
                           reinterpret_cast<PFN_vkVoidFunction>(&Detour_vkQueuePresentKHR))) return r;
    if (auto r = intercept("vkCreateSwapchainKHR", g_orig_vkCreateSwapchainKHR,
                           reinterpret_cast<PFN_vkVoidFunction>(&Detour_vkCreateSwapchainKHR))) return r;
    if (auto r = intercept("vkDestroySwapchainKHR", g_orig_vkDestroySwapchainKHR,
                           reinterpret_cast<PFN_vkVoidFunction>(&Detour_vkDestroySwapchainKHR))) return r;
    if (auto r = intercept("vkDestroyDevice", g_orig_vkDestroyDevice,
                           reinterpret_cast<PFN_vkVoidFunction>(&Detour_vkDestroyDevice))) return r;
    return fn;
}

PFN_vkVoidFunction VKAPI_CALL Detour_vkGetInstanceProcAddr(VkInstance instance, const char* pName) {
    PFN_vkGetInstanceProcAddr orig_gipa = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
        orig_gipa = g_orig_vkGetInstanceProcAddr;
    }
    if (!orig_gipa) return nullptr;
    PFN_vkVoidFunction fn = orig_gipa(instance, pName);
    if (!fn || !pName) return fn;

    if (instance && !g_ov.instance) {
        std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
        if (!g_ov.instance) {
            g_ov.instance = instance;
            g_ov.GetPhysMemProps = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
                orig_gipa(instance, "vkGetPhysicalDeviceMemoryProperties"));
            g_ov.GetPhysQueueProps = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
                orig_gipa(instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
            g_ov.GetPhysSurfCaps = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR>(
                orig_gipa(instance, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR"));
        }
    }

    auto intercept = [&](const char* target_name, auto& orig_slot, PFN_vkVoidFunction detour_fn) -> PFN_vkVoidFunction {
        if (std::strcmp(pName, target_name) != 0) return nullptr;
        std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
        if (!orig_slot && fn != detour_fn) {
            orig_slot = reinterpret_cast<std::remove_reference_t<decltype(orig_slot)>>(fn);
        }
        return detour_fn;
    };

    if (auto r = intercept("vkCreateInstance", g_orig_vkCreateInstance,
                           reinterpret_cast<PFN_vkVoidFunction>(&Detour_vkCreateInstance))) return r;
    if (auto r = intercept("vkCreateDevice", g_orig_vkCreateDevice,
                           reinterpret_cast<PFN_vkVoidFunction>(&Detour_vkCreateDevice))) return r;
    if (auto r = intercept("vkDestroyDevice", g_orig_vkDestroyDevice,
                           reinterpret_cast<PFN_vkVoidFunction>(&Detour_vkDestroyDevice))) return r;
    if (auto r = intercept("vkGetDeviceProcAddr", g_orig_vkGetDeviceProcAddr,
                           reinterpret_cast<PFN_vkVoidFunction>(&Detour_vkGetDeviceProcAddr))) return r;
    if (auto r = intercept("vkCreateSwapchainKHR", g_orig_vkCreateSwapchainKHR,
                           reinterpret_cast<PFN_vkVoidFunction>(&Detour_vkCreateSwapchainKHR))) return r;
    if (auto r = intercept("vkDestroySwapchainKHR", g_orig_vkDestroySwapchainKHR,
                           reinterpret_cast<PFN_vkVoidFunction>(&Detour_vkDestroySwapchainKHR))) return r;
    if (auto r = intercept("vkQueuePresentKHR", g_orig_vkQueuePresentKHR,
                           reinterpret_cast<PFN_vkVoidFunction>(&Detour_vkQueuePresentKHR))) return r;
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

void Rdr2VulkanHook::BindShmClient(WineShmClient* shm_client) noexcept {
    std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
#if defined(_WIN32) && REALDRONE_HAS_MINHOOK && REALDRONE_HAS_VULKAN_HEADERS
    g_vk_shm_client = shm_client;
#else
    (void)shm_client;
#endif
}

bool Rdr2VulkanHook::Install(
    WineShmClient* shm_client,
    Rdr2GraphicsApi preferred_api,
    const std::string& shader_dir)
{
    if (installed_.load(std::memory_order_acquire)) {
        BindShmClient(shm_client);
        return true;
    }

    preferred_api_ = preferred_api;
    shader_dir_    = shader_dir;

    {
        std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
#if defined(_WIN32) && REALDRONE_HAS_MINHOOK && REALDRONE_HAS_VULKAN_HEADERS
        g_vk_shm_client       = shm_client;
        g_vk_shader_dir       = shader_dir;
#else
        (void)shm_client;
#endif
        g_vk_hook_owner       = this;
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
            g_ov.spv_fullscreen_vert = LoadSpirvWords(shader_dir_ + "/fullscreen_tri.vert.spv");
            g_ov.spv_rotor_frag      = LoadSpirvWords(shader_dir_ + "/rdr2_rotor_cone.frag.spv");
            g_ov.spv_rf_frag         = LoadSpirvWords(shader_dir_ + "/rdr2_rf_postprocess.frag.spv");
            g_ov.init_failed         = false;
        }

        auto hook_api = [](const char* name, void* detour, void** orig, void** target) -> bool {
            if (MH_CreateHookApiEx(L"vulkan-1.dll", name, detour, orig, target) == MH_OK) {
                return MH_EnableHook(*target) == MH_OK;
            }
            return false;
        };

        bool hooked = false;
        hooked |= hook_api("vkGetInstanceProcAddr",
                           reinterpret_cast<void*>(&Detour_vkGetInstanceProcAddr),
                           reinterpret_cast<void**>(&g_orig_vkGetInstanceProcAddr),
                           &g_target_vkGetInstanceProcAddr);
        hooked |= hook_api("vkGetDeviceProcAddr",
                           reinterpret_cast<void*>(&Detour_vkGetDeviceProcAddr),
                           reinterpret_cast<void**>(&g_orig_vkGetDeviceProcAddr),
                           &g_target_vkGetDeviceProcAddr);
        (void)hook_api("vkCreateInstance",
                       reinterpret_cast<void*>(&Detour_vkCreateInstance),
                       reinterpret_cast<void**>(&g_orig_vkCreateInstance),
                       &g_target_vkCreateInstance);
        (void)hook_api("vkCreateDevice",
                       reinterpret_cast<void*>(&Detour_vkCreateDevice),
                       reinterpret_cast<void**>(&g_orig_vkCreateDevice),
                       &g_target_vkCreateDevice);
        (void)hook_api("vkDestroyDevice",
                       reinterpret_cast<void*>(&Detour_vkDestroyDevice),
                       reinterpret_cast<void**>(&g_orig_vkDestroyDevice),
                       &g_target_vkDestroyDevice);
        hooked |= hook_api("vkQueuePresentKHR",
                           reinterpret_cast<void*>(&Detour_vkQueuePresentKHR),
                           reinterpret_cast<void**>(&g_orig_vkQueuePresentKHR),
                           &g_target_vkQueuePresentKHR);
        (void)hook_api("vkCreateSwapchainKHR",
                       reinterpret_cast<void*>(&Detour_vkCreateSwapchainKHR),
                       reinterpret_cast<void**>(&g_orig_vkCreateSwapchainKHR),
                       &g_target_vkCreateSwapchainKHR);
        (void)hook_api("vkDestroySwapchainKHR",
                       reinterpret_cast<void*>(&Detour_vkDestroySwapchainKHR),
                       reinterpret_cast<void**>(&g_orig_vkDestroySwapchainKHR),
                       &g_target_vkDestroySwapchainKHR);

        if (hooked) {
            std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
            g_vk_stats.vulkan_hooked = true;
            g_vk_stats.active_api    = Rdr2GraphicsApi::Vulkan;
            installed_.store(true, std::memory_order_release);
            LogVkOverlay("MinHook attached to vulkan-1.dll.");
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
    {
        std::lock_guard<std::mutex> lock(g_vk_hook_mutex);
        DestroySwapchainOverlayResourcesLocked();
    }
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
    unhook(g_target_vkCreateDevice);
    unhook(g_target_vkDestroyDevice);
    unhook(g_target_vkCreateInstance);
    unhook(g_target_vkGetDeviceProcAddr);
    unhook(g_target_vkGetInstanceProcAddr);
    g_orig_vkQueuePresentKHR     = nullptr;
    g_orig_vkCreateSwapchainKHR  = nullptr;
    g_orig_vkDestroySwapchainKHR = nullptr;
    g_orig_vkCreateDevice        = nullptr;
    g_orig_vkDestroyDevice       = nullptr;
    g_orig_vkCreateInstance      = nullptr;
    g_orig_vkGetDeviceProcAddr   = nullptr;
    g_orig_vkGetInstanceProcAddr = nullptr;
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
        g_vk_stats.vulkan_hooked  = false;
        g_vk_stats.pipeline_ready = false;
        g_vk_stats.dxgi_fallback  = false;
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
