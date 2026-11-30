// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
//
// RealDrone-FPV (libfpv-hetero) — JoltPhysics 4 GiB LRU Spatial Chunk Cache
// & 16-32 kHz Swept Blade-Tip / Viscoelastic Whoop-Duct Torus CCD (Core 10)

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "libfpv_hetero/shm_protocol.h"
#include "libfpv_hetero/types.h"

namespace fpv::world {

inline constexpr float    kChunkSizeMeters       = 32.0f;
inline constexpr uint64_t kDefaultLruBudgetBytes = 4ULL << 30; // 4.0 GiB DDR5 LRU budget

struct WorldTriangle {
    Vec3f   v0;
    Vec3f   v1;
    Vec3f   v2;
    uint8_t itu_mat_id = 1u; // fpv::gpu::ItuMaterialId (1=Concrete)
};

struct WorldBox {
    Vec3f   center;
    Vec3f   half_extents;
    Quatd   rotation   = Quatd::Identity();
    uint8_t itu_mat_id = 1u;
};

struct WorldConvexHull {
    std::vector<Vec3f> points;
    Vec3f              position{};
    Quatd              rotation   = Quatd::Identity();
    uint8_t            itu_mat_id = 1u;
};

struct WorldHeightField {
    Vec3f              offset{};
    Vec3f              scale{1.0f, 1.0f, 1.0f};
    uint32_t           sample_count = 0u; // N x N grid (N >= 2, power-of-2 recommended)
    std::vector<float> heights;           // Row-major size N*N
    uint8_t            itu_mat_id   = 7u; // MediumDryGround
    bool               z_up_terrain = true; // True: input heights are Z-up over XY; False: Jolt native Y-up over XZ
};

struct ChunkGeometryDesc {
    Vec3i                         chunk_coord{};
    uint64_t                      version = 0ULL;
    std::vector<WorldTriangle>    triangles;
    std::vector<WorldBox>         boxes;
    std::vector<WorldConvexHull>  convex_hulls;
    std::vector<WorldHeightField> height_fields;
};

struct CacheStats {
    size_t   chunk_count         = 0;
    uint64_t memory_used_bytes   = 0;
    uint64_t memory_budget_bytes = 0;
    uint64_t total_inserts       = 0;
    uint64_t eviction_count      = 0;
    uint64_t blade_sweep_queries = 0;
    uint64_t duct_sweep_queries  = 0;
    uint64_t hull_sweep_queries  = 0;
};

struct RotorSweepInput {
    Vec3d    pos_prev_world{};
    Vec3d    pos_curr_world{};
    Quatd    quat_prev = Quatd::Identity();
    Quatd    quat_curr = Quatd::Identity();
    Vec3d    vel_world{};
    Vec3d    omega_body{};
    double   dt_s                = 1.0 / 32000.0;
    float    drone_mass_kg       = 0.680f;

    uint32_t num_rotors          = 4u;
    uint32_t num_blades          = 3u;
    Vec3f    hub_pos_body[kMaxMotors]{};
    Vec3f    rotor_axis_body[kMaxMotors]{
        {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}};

    float    r_hub_m             = 0.0097f;
    float    r_tip_m             = 0.06477f;
    float    mean_chord_m        = 0.01157f;
    float    hinge_offset_m      = 0.010f;
    float    blade_mass_kg       = 0.0014f;
    float    blade_thickness_m   = 0.0020f;

    float    omega_rad_s[kMaxMotors]{};
    float    psi_prev_rad[kMaxMotors]{};
    float    psi_curr_rad[kMaxMotors]{};

    float    fracture_speed_mps  = 12.0f; // Polycarbonate tip-strike fracture threshold
    float    yield_speed_mps     = 4.0f;  // Plastic bend onset threshold

    // Central airframe hull CCD (nose-first / belly-first rigid-body impacts against walls & terrain)
    bool     enable_airframe_hull = true;
    Vec3f    inertia_diag_kgm2    = {0.0038f, 0.0042f, 0.0068f};
    Vec3f    hull_half_extents_m  = {0.064f, 0.054f, 0.028f};
    Vec3f    hull_offset_body_m   = {0.0f, 0.0f, -0.004f};
    float    hull_restitution     = 0.28f;
    float    hull_friction_mu_k   = 0.38f;
};

struct BladeHitEvent {
    uint8_t  motor_idx             = 0;
    uint8_t  blade_idx             = 0;
    uint8_t  first_damaged_station = 0;
    uint8_t  itu_mat_id            = 1;
    uint16_t old_intact_mask       = 0xFFFFu;
    uint16_t new_intact_mask       = 0xFFFFu;
    float    hit_radius_m          = 0.0f;
    float    impact_speed_mps      = 0.0f;
    float    induced_bend_rad      = 0.0f;
    Vec3f    hit_pos_world{};
    Vec3f    hit_normal_world{};
    Vec3f    impulse_world{};
};

struct RotorSweepResult {
    bool          any_hit = false;
    uint32_t      hit_count = 0u;
    Vec3f         total_impulse_world{};
    Vec3f         total_torque_world{};
    float         rotor_delta_omega[kMaxMotors]{};
    float         modal_i_beta[kMaxMotors][kMaxBladesPerRotor]{};
    float         modal_i_theta[kMaxMotors][kMaxBladesPerRotor]{};
    float         rotor_imbalance_mr[kMaxMotors]{}; // Net centrifugal eccentricity [kg*m]
    BladeHitEvent events[16]{};
    uint32_t      event_count = 0u;

    // Central airframe hull contact diagnostics (accumulated into total_impulse_world / total_torque_world)
    bool          hull_hit           = false;
    uint8_t       hull_itu_mat_id    = 1u;
    float         hull_penetration_m = 0.0f;
    Vec3f         hull_contact_normal{};
    Vec3f         hull_contact_point{};
    Vec3f         hull_impulse_world{};
    Vec3f         hull_torque_world{};
};

struct AirframeHullSweepInput {
    Vec3d  pos_prev_world{};
    Vec3d  pos_curr_world{};
    Quatd  quat_prev           = Quatd::Identity();
    Quatd  quat_curr           = Quatd::Identity();
    Vec3d  vel_world{};
    Vec3d  omega_body{};
    double dt_s                = 1.0 / 32000.0;
    float  drone_mass_kg       = 0.680f;
    Vec3f  inertia_diag_kgm2   = {0.0038f, 0.0042f, 0.0068f};
    Vec3f  hull_half_extents_m = {0.064f, 0.054f, 0.028f};
    Vec3f  hull_offset_body_m  = {0.0f, 0.0f, -0.004f};
    float  restitution         = 0.28f;
    float  friction_mu_k       = 0.38f;
};

struct AirframeHullSweepResult {
    bool     any_contact         = false;
    bool     swept_hit           = false;
    uint32_t contact_point_count = 0u;
    uint8_t  itu_mat_id          = 1u;
    float    max_penetration_m   = 0.0f;
    float    impact_speed_mps    = 0.0f;
    Vec3f    contact_point_world{};
    Vec3f    contact_normal_world{};
    Vec3f    normal_impulse_world{};
    Vec3f    friction_impulse_world{};
    Vec3f    total_impulse_world{};
    Vec3f    total_torque_world{};
};

struct TerrainHeightResult {
    bool    hit        = false;
    float   height_z_m = 0.0f;
    Vec3f   normal{};
    uint8_t itu_mat_id = 0u;
};

struct WhoopDuctSweepInput {
    Vec3d    pos_prev_world{};
    Vec3d    pos_curr_world{};
    Quatd    quat_prev = Quatd::Identity();
    Quatd    quat_curr = Quatd::Identity();
    Vec3d    vel_world{};
    Vec3d    omega_body{};
    double   dt_s                = 1.0 / 32000.0;
    float    drone_mass_kg       = 0.0265f;

    uint32_t num_ducts           = 4u;
    Vec3f    duct_center_body[kMaxMotors]{};
    float    duct_major_radius_m = 0.0172f;
    float    duct_tube_radius_m  = 0.0018f;
    float    duct_height_m       = 0.0110f;

    float    stiffness_n_per_m   = 420.0f; // Polypropylene viscoelastic normal stiffness
    float    damping_ns_per_m    = 1.8f;   // Viscoelastic normal damping
    float    mu_k                = 0.18f;  // Kinetic wall-ride friction coefficient (spec mu_k = 0.18)
    float    restitution         = 0.35f;  // Swept approach bounce restitution
};

struct WhoopDuctSweepResult {
    bool     any_contact                  = false;
    uint32_t active_duct_mask             = 0u;
    uint32_t contact_point_count          = 0u;
    float    max_penetration_m            = 0.0f;
    Vec3f    avg_contact_normal{};
    Vec3f    total_normal_impulse_world{};
    Vec3f    total_friction_impulse_world{};
    Vec3f    total_impulse_world{};
    Vec3f    total_torque_world{};
    float    effective_mu_k               = 0.0f; // |J_friction| / |J_normal| during wall-ride
};

struct RayHitResult {
    bool    hit        = false;
    float   fraction   = 1.0f;
    Vec3f   position{};
    Vec3f   normal{};
    uint8_t itu_mat_id = 0u;
};

class JoltWorldCache {
public:
    explicit JoltWorldCache(uint64_t lru_budget_bytes = kDefaultLruBudgetBytes,
                            uint32_t max_bodies       = 65536u);
    ~JoltWorldCache();

    JoltWorldCache(const JoltWorldCache&)            = delete;
    JoltWorldCache& operator=(const JoltWorldCache&) = delete;

    // Thread-safe immutable 32x32x32 m chunk insertion/update & LRU eviction.
    // Shape compilation (JPH::MeshShape/Box/ConvexHull/HeightField) executes off-lock.
    bool InsertOrUpdateChunk(const ChunkGeometryDesc& desc);
    bool IngestShmChunk(const fpv::shm::ShmCollisionChunkMsg& msg);
    bool EvictChunk(const Vec3i& chunk_coord);
    void Clear();

    bool       ContainsChunk(const Vec3i& chunk_coord) const;
    CacheStats GetStats() const;

    // General raycast & vertical terrain height query helpers against cached world geometry (back-face safe).
    RayHitResult        CastRay(const Vec3f& origin, const Vec3f& direction_and_length) const;
    TerrainHeightResult QueryTerrainHeight(float world_x,
                                           float world_y,
                                           float query_top_z = 2000.0f,
                                           float max_depth_m = 4000.0f) const;

    // Core 10 (16-32 kHz) swept blade-tip arc CCD (+ optional central airframe hull CCD) updating
    // __mmask16 intact_mask, plastic bend delta_theta_bend, modal inertias, imbalance & impact impulses.
    RotorSweepResult SweepRotors32kHz(const RotorSweepInput& in, BladeDamageState& io_damage) const;

    // Core 10 (16-32 kHz) central airframe hull BoxShape CCD (nose-first / belly-first bounce & torque).
    AirframeHullSweepResult SweepAirframeHull32kHz(const AirframeHullSweepInput& in) const;

    // Core 10 (16-32 kHz) viscoelastic whoop-duct torus CCD (mu_k = 0.18 wall-ride).
    WhoopDuctSweepResult SweepWhoopDucts32kHz(const WhoopDuctSweepInput& in) const;

    // Helper: compute 32m chunk coordinate from world position.
    static Vec3i WorldToChunkCoord(const Vec3d& world_pos) noexcept;

    // Helper: populate sweep geometry inputs from SimPresetParams.
    static void PopulateRotorInputFromPreset(const SimPresetParams& preset, RotorSweepInput& out) noexcept;
    static void PopulateHullInputFromPreset(const SimPresetParams& preset, AirframeHullSweepInput& out) noexcept;
    static void PopulateDuctInputFromPreset(const SimPresetParams& preset, WhoopDuctSweepInput& out) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace fpv::world
