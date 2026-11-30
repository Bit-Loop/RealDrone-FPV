// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// RealDrone-FPV (libfpv-hetero) — Stage 1 Standalone Urban Canyon / Saint Denis Alley Test Scene
#pragma once

#include "libfpv_hetero/gpu_types.h"
#include "libfpv_hetero/shm_protocol.h"
#include "libfpv_hetero/types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace fpv::testbed {

struct CanyonSceneGeometry {
    shm::ShmCollisionChunkMsg chunk{};
    Vec3f pilot_pos_world{0.0f, -6.0f, 1.65f};
    Vec3f hover_origin_world{0.0f, 0.0f, 1.20f};
    Vec3f wall_strike_x_m{3.0f, 0.0f, 2.0f};      // Brick canyon wall face at x = +3.0 m
    Vec3f nlos_rf_target_world{8.5f, 10.5f, 3.0f}; // Behind concrete building corner from pilot
};

inline void AppendQuadTriangles(
    shm::ShmCollisionChunkMsg& msg,
    const Vec3f& a,
    const Vec3f& b,
    const Vec3f& c,
    const Vec3f& d,
    gpu::ItuMaterialId mat) noexcept
{
    if (msg.num_triangles + 2u > shm::kMaxChunkTriangles) {
        return;
    }
    auto push_tri = [&](const Vec3f& v0, const Vec3f& v1, const Vec3f& v2) {
        shm::ShmCollisionTriangle& t = msg.triangles[msg.num_triangles++];
        t.v0            = v0;
        t.v1            = v1;
        t.v2            = v2;
        t.itu_mat_id    = static_cast<uint8_t>(mat);
        t.surface_flags = 0u;
        t.reserved      = 0u;
    };
    push_tri(a, b, c);
    push_tri(a, c, d);
}

inline void AppendAxisAlignedBox(
    shm::ShmCollisionChunkMsg& msg,
    const Vec3f& center,
    const Vec3f& half_extents,
    gpu::ItuMaterialId mat,
    bool emit_box_primitive = true,
    bool emit_surface_triangles = true) noexcept
{
    if (emit_box_primitive && msg.num_boxes < shm::kMaxChunkBoxes) {
        shm::ShmCollisionBox& b = msg.boxes[msg.num_boxes++];
        b.center_world_m    = center;
        b.half_extents_m    = half_extents;
        b.rot_quat_xyzw[0]  = 0.0f;
        b.rot_quat_xyzw[1]  = 0.0f;
        b.rot_quat_xyzw[2]  = 0.0f;
        b.rot_quat_xyzw[3]  = 1.0f;
        b.itu_mat_id        = static_cast<uint8_t>(mat);
        b.surface_flags     = 0u;
        b.reserved          = 0u;
    }

    if (!emit_surface_triangles) {
        return;
    }

    const float x0 = center.x - half_extents.x;
    const float x1 = center.x + half_extents.x;
    const float y0 = center.y - half_extents.y;
    const float y1 = center.y + half_extents.y;
    const float z0 = center.z - half_extents.z;
    const float z1 = center.z + half_extents.z;

    // +Z top, -Z bottom
    AppendQuadTriangles(msg, {x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1}, mat);
    AppendQuadTriangles(msg, {x0, y1, z0}, {x1, y1, z0}, {x1, y0, z0}, {x0, y0, z0}, mat);
    // +X right, -X left
    AppendQuadTriangles(msg, {x1, y0, z0}, {x1, y1, z0}, {x1, y1, z1}, {x1, y0, z1}, mat);
    AppendQuadTriangles(msg, {x0, y1, z0}, {x0, y0, z0}, {x0, y0, z1}, {x0, y1, z1}, mat);
    // +Y front, -Y back
    AppendQuadTriangles(msg, {x1, y1, z0}, {x0, y1, z0}, {x0, y1, z1}, {x1, y1, z1}, mat);
    AppendQuadTriangles(msg, {x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}, {x0, y0, z1}, mat);
}

// Builds a deterministic Stage 1 canyon / alley scene with ground, brick blade-strike wall,
// concrete NLOS building corner, and metal canyon reflector for 5.8 GHz multipath RF.
inline CanyonSceneGeometry BuildUrbanCanyonTestScene() noexcept {
    CanyonSceneGeometry scene{};
    scene.chunk.chunk_coord_32m = {0, 0, 0};
    scene.chunk.flags           = shm::kChunkFlagReplace;
    scene.chunk.chunk_version   = 1ULL;

    // 1. Ground slab (top face at z = 0.0 m, MediumDryGround)
    AppendAxisAlignedBox(
        scene.chunk,
        Vec3f{0.0f, 0.0f, -0.5f},
        Vec3f{16.0f, 16.0f, 0.5f},
        gpu::ItuMaterialId::MediumDryGround,
        true, true);

    // 2. Right alley brick wall (inner face at x = +3.0 m, y in [-6, +4], z in [0, 8])
    AppendAxisAlignedBox(
        scene.chunk,
        Vec3f{3.5f, -1.0f, 4.0f},
        Vec3f{0.5f, 5.0f, 4.0f},
        gpu::ItuMaterialId::Brick,
        true, true);

    // 3. Left alley metal warehouse facade (inner face at x = -4.0 m, strong specular 5.8 GHz reflector)
    AppendAxisAlignedBox(
        scene.chunk,
        Vec3f{-4.5f, 2.0f, 4.0f},
        Vec3f{0.5f, 8.0f, 4.0f},
        gpu::ItuMaterialId::Metal,
        true, true);

    // 4. Concrete corner building (x in [2.5, 9.5], y in [3.5, 8.5], z in [0, 9.0])
    //    Occludes direct chord between pilot (0, -6, 1.65) and NLOS target (8.5, 10.5, 3.0)
    AppendAxisAlignedBox(
        scene.chunk,
        Vec3f{6.0f, 6.0f, 4.5f},
        Vec3f{3.5f, 2.5f, 4.5f},
        gpu::ItuMaterialId::Concrete,
        true, true);

    return scene;
}

// Helper populating a tear-free ShmHostRenderSnapshot from authoritative 6-DOF + RF + Preset state.
inline shm::ShmHostRenderSnapshot BuildHostRenderSnapshot(
    const DroneState6DOF& state,
    const SimPresetParams& preset,
    const gpu::RfChannelState& rf,
    float ground_effect_ratio,
    uint8_t rewind_active,
    uint8_t osd_enabled) noexcept
{
    shm::ShmHostRenderSnapshot snap{};

    snap.sim_time_ns            = state.sim_time_ns;
    snap.drone_pos_world_m      = state.pos_world_m;
    snap.drone_vel_world_mps    = state.vel_world_mps;
    snap.drone_orientation      = state.orientation;
    snap.drone_omega_body_rad_s = ToVec3f(state.omega_body_rad_s);

    const Vec3d cam_off_w       = state.orientation.rotate(ToVec3d(preset.camera_offset_body_m));
    snap.camera_pos_world_m     = state.pos_world_m + cam_off_w;

    const double half_tilt = 0.5 * static_cast<double>(preset.camera_tilt_deg) * (kPi / 180.0);
    const Quatd q_tilt{std::cos(half_tilt), 0.0, -std::sin(half_tilt), 0.0};
    snap.camera_orientation = (state.orientation * q_tilt).normalized();
    snap.camera_fov_deg     = preset.camera_fov_deg;
    snap.camera_tilt_deg    = preset.camera_tilt_deg;

    snap.rotor_radius_m     = preset.rotor_radius_m;
    snap.hub_radius_m       = preset.hub_radius_m;
    snap.hinge_offset_m     = preset.hinge_offset_m;
    const float mid_pitch   = 0.5f * (preset.pitch_root_rad + preset.pitch_tip_rad);
    snap.mean_chord_proj_m  = preset.mean_chord_m * std::cos(mid_pitch);
    snap.num_blades         = preset.num_blades;

    for (int m = 0; m < kMaxMotors; ++m) {
        snap.rotor_hub_pos_body_m[m] = preset.motor_pos_body_m[m];
        snap.rotor_omega_rad_s[m]    = state.rotors.omega_rad_s[m];
        snap.rotor_psi0_rad[m]       = state.rotors.azimuth_rad[m];
        snap.rotor_tan_cone_angle[m] = std::tan(state.rotors.mean_beta_rad[m]);
        for (int b = 0; b < kMaxBladesPerRotor; ++b) {
            snap.blade_max_radius_m[m][b] = state.damage.surviving_radius_m[m][b];
            snap.blade_intact_mask[m][b]  = state.damage.intact_mask[m][b];
        }
    }

    snap.vbat_sag_v          = state.vbat_sag_v;
    snap.vbat_ocv_v          = state.vbat_ocv_v;
    snap.ibat_a              = state.ibat_a;
    snap.mah_drawn           = state.mah_drawn;
    snap.ground_effect_ratio = ground_effect_ratio;
    snap.elrs_rssi_dbm       = static_cast<int8_t>(std::clamp(rf.rssi_dbm, -120.0f, -20.0f));
    snap.elrs_lq_percent     = static_cast<uint8_t>(std::clamp(rf.link_quality_0_1 * 100.0f, 0.0f, 100.0f));
    snap.armed               = static_cast<uint8_t>(state.armed != 0u ? 1u : 0u);
    snap.crashed             = static_cast<uint8_t>(state.crashed != 0u ? 1u : 0u);
    snap.rewind_active       = rewind_active;
    snap.flight_mode         = static_cast<uint8_t>(state.flight_mode);
    snap.osd_enabled         = osd_enabled;
    snap.osd_cols            = static_cast<uint8_t>(shm::kOsdMaxCols);
    snap.osd_rows            = static_cast<uint8_t>(shm::kOsdMaxRows);
    snap.rf                  = rf;

    return snap;
}

} // namespace fpv::testbed
