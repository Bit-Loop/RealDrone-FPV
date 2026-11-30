// SPDX-License-Identifier: GPL-3.0-or-later
// Live RTX 5070 (Blackwell sm_120) verification suite for RealDrone-FPV GPU CFD & 5.8 GHz RF:
//   1. SdfMaterialBrick 2,048B ABI + Lehmann FP16S precision + Smagorinsky/Guo moment conservation
//   2. CUDA 13.4 8-SM Green Context creation + 12 MiB L2 persisting carveout + 172/710 MiB static arenas
//   3. 4,000 Hz 64^3 inner wake impulse stability (500 steps, zero NaN, Ma_lat <= 0.40) + 64-station probe
//   4. Zero-copy sliding-torus origin shift stability across >= 10 cells during active downwash
//   5. Ground-effect stagnation pressure cushion over flat SDF floor bricks via CUDA Graph brick DMA
//   6. Live RTX 5070 Balanced128 (500 Hz) & HighDomain256 (125 Hz) step latency & throughput benchmark
//   7. Exact ITU-R P.2040-3 Table 3 5.800 GHz permittivity & |R(0)| dB + RHCP/LHCP + Knife-Edge L_KE_dB
//   8. Live 33-ray GPU RF ray-marching over Concrete/Metal SdfMaterialBricks + 512x512 RGBA16F link map
//   9. Simultaneous Inner+Outer sliding-torus parity, non-outer brick sync & odd-parity upload regressions
//  10. 3D bidirectional inverted thrust reversal wake stability (< 30 ms reversals + NaN splat guard)
//  11. Trilinear wake probe spatial smoothness across cell boundaries & wall-normal dp/dn = 0 pressure
//  12. Coanda vertical wall suction, zero opposite-face wrap-around, & ground-effect recirculation
//  13. 5.8 GHz dipole/cloverleaf toroidal null (-10 dB overhead/underneath) & sub-brick RF smoothness

#include "gpu_blackwell/fp16s_lbm.cuh"
#include "gpu_blackwell/gpu_cfd_engine.h"
#include "gpu_blackwell/green_context.h"
#include "gpu_blackwell/rf_multipath_58ghz.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace fpv;
using namespace fpv::gpu;

namespace {

int g_failures = 0;

#define CHECK_TRUE(cond, msg, ...)                                                     \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

#define CHECK_NEAR(actual, expected, tol, label)                                       \
    do {                                                                               \
        const double _a = static_cast<double>(actual);                                 \
        const double _e = static_cast<double>(expected);                               \
        const double _t = static_cast<double>(tol);                                    \
        if (!std::isfinite(_a) || std::fabs(_a - _e) > _t) {                           \
            std::fprintf(stderr, "[FAIL] %s:%d: %s got %.6f, expected %.6f (tol %.6f)\n", \
                         __FILE__, __LINE__, (label), _a, _e, _t);                     \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

// Helper: builds a realistic 4-rotor 5.1-inch quadcopter actuator splat (64 stations)
// pushing air downward (-Z) with total hover thrust `total_thrust_n`.
RotorActuatorSplat64 MakeQuadHoverSplat(const Vec3f& drone_pos, float total_thrust_n, uint64_t step_idx) {
    RotorActuatorSplat64 splat{};
    splat.step_index   = step_idx;
    splat.sim_time_ns  = step_idx * 250000ULL;
    splat.active_count = static_cast<uint32_t>(kWakeProbeStations);

    constexpr float kArm = 0.080f;
    constexpr float kRotorR = 0.06477f;
    const Vec3f hub_offsets[4] = {
        {-kArm, -kArm, 0.015f},
        {+kArm, -kArm, 0.015f},
        {-kArm, +kArm, 0.015f},
        {+kArm, +kArm, 0.015f}
    };

    const float per_station_force = total_thrust_n / static_cast<float>(kWakeProbeStations);
    for (int m = 0; m < 4; ++m) {
        const Vec3f hub = drone_pos + hub_offsets[m];
        for (int s = 0; s < 16; ++s) {
            const int idx = m * 16 + s;
            const float frac = (static_cast<float>(s) + 0.5f) / 16.0f;
            const float angle = kTwoPiF * frac * 4.0f + static_cast<float>(step_idx) * 0.25f;
            const float rad = (0.20f + 0.78f * frac) * kRotorR;
            splat.pos_world[idx] = Vec3f{
                hub.x + rad * std::cos(angle),
                hub.y + rad * std::sin(angle),
                hub.z
            };
            // Reaction force ON the air points DOWNWARD (-Z)
            splat.force_world_n[idx]   = Vec3f{0.0f, 0.0f, -per_station_force};
            splat.kernel_radius_m[idx] = 0.045f;
        }
    }
    return splat;
}

void MakeQuadProbePositions(const Vec3f& drone_pos, float z_offset_m, Vec3f out_pos[kWakeProbeStations]) {
    constexpr float kArm = 0.080f;
    constexpr float kRotorR = 0.06477f;
    const Vec3f hub_offsets[4] = {
        {-kArm, -kArm, z_offset_m},
        {+kArm, -kArm, z_offset_m},
        {-kArm, +kArm, z_offset_m},
        {+kArm, +kArm, z_offset_m}
    };
    for (int m = 0; m < 4; ++m) {
        const Vec3f hub = drone_pos + hub_offsets[m];
        for (int s = 0; s < 16; ++s) {
            const int idx = m * 16 + s;
            const float frac = (static_cast<float>(s) + 0.5f) / 16.0f;
            const float angle = kTwoPiF * frac * 2.0f;
            const float rad = (0.20f + 0.75f * frac) * kRotorR;
            out_pos[idx] = Vec3f{
                hub.x + rad * std::cos(angle),
                hub.y + rad * std::sin(angle),
                hub.z
            };
        }
    }
}

// Helper: build flat horizontal SDF floor bricks covering [-extent, +extent] in X/Y at z <= floor_z_m
std::vector<SdfMaterialBrick> BuildFlatFloorBricks(
    float voxel_size_m, float floor_z_m, float xy_half_extent_m, ItuMaterialId mat_id)
{
    std::vector<SdfMaterialBrick> bricks;
    const float brick_span = 8.0f * voxel_size_m;
    const int b_xy = static_cast<int>(std::ceil(xy_half_extent_m / brick_span));
    const int bz_top = FloorDiv8(static_cast<int>(std::floor(floor_z_m / voxel_size_m)));

    for (int bz = bz_top - 1; bz <= bz_top + 1; ++bz) {
        for (int by = -b_xy; by <= b_xy; ++by) {
            for (int bx = -b_xy; bx <= b_xy; ++bx) {
                SdfMaterialBrick brk{};
                brk.world_brick_coord = Vec3i{bx, by, bz};
                brk.morton_key = MortonEncodeBrickCoord(bx, by, bz);

                for (int lx = 0; lx < 8; ++lx) {
                    for (int ly = 0; ly < 8; ++ly) {
                        for (int lz = 0; lz < 8; ++lz) {
                            const int vz = bz * 8 + lz;
                            const float z_center = (static_cast<float>(vz) + 0.5f) * voxel_size_m;
                            const float sdf = z_center - floor_z_m;
                            SdfBrickSetDist(brk, lx, ly, lz, sdf);
                            const bool solid = (sdf <= 0.0f);
                            SdfBrickSetSolid(brk, lx, ly, lz, solid);
                            const uint32_t off = SdfBrickVoxelOffset(lx, ly, lz);
                            brk.itu_mat_id[off] = solid ? static_cast<uint8_t>(mat_id)
                                                        : static_cast<uint8_t>(ItuMaterialId::Air);
                        }
                    }
                }
                bricks.push_back(brk);
            }
        }
    }
    return bricks;
}

// Helper: build a finite axis-aligned box SDF brick cloud (for Concrete wall & Metal reflector RF tests)
std::vector<SdfMaterialBrick> BuildBoxSdfBricks(
    float voxel_size_m, const Vec3f& box_min, const Vec3f& box_max, ItuMaterialId mat_id)
{
    std::vector<SdfMaterialBrick> bricks;
    const float pad = 2.0f * voxel_size_m;
    const int vx0 = static_cast<int>(std::floor((box_min.x - pad) / voxel_size_m));
    const int vy0 = static_cast<int>(std::floor((box_min.y - pad) / voxel_size_m));
    const int vz0 = static_cast<int>(std::floor((box_min.z - pad) / voxel_size_m));
    const int vx1 = static_cast<int>(std::ceil((box_max.x + pad) / voxel_size_m));
    const int vy1 = static_cast<int>(std::ceil((box_max.y + pad) / voxel_size_m));
    const int vz1 = static_cast<int>(std::ceil((box_max.z + pad) / voxel_size_m));

    const int bx0 = FloorDiv8(vx0), bx1 = FloorDiv8(vx1);
    const int by0 = FloorDiv8(vy0), by1 = FloorDiv8(vy1);
    const int bz0 = FloorDiv8(vz0), bz1 = FloorDiv8(vz1);

    const Vec3f half_ext = (box_max - box_min) * 0.5f;
    const Vec3f center   = (box_max + box_min) * 0.5f;

    for (int bz = bz0; bz <= bz1; ++bz) {
        for (int by = by0; by <= by1; ++by) {
            for (int bx = bx0; bx <= bx1; ++bx) {
                SdfMaterialBrick brk{};
                brk.world_brick_coord = Vec3i{bx, by, bz};
                brk.morton_key = MortonEncodeBrickCoord(bx, by, bz);

                for (int lx = 0; lx < 8; ++lx) {
                    const float x = (static_cast<float>(bx * 8 + lx) + 0.5f) * voxel_size_m;
                    for (int ly = 0; ly < 8; ++ly) {
                        const float y = (static_cast<float>(by * 8 + ly) + 0.5f) * voxel_size_m;
                        for (int lz = 0; lz < 8; ++lz) {
                            const float z = (static_cast<float>(bz * 8 + lz) + 0.5f) * voxel_size_m;
                            const float qx = std::fabs(x - center.x) - half_ext.x;
                            const float qy = std::fabs(y - center.y) - half_ext.y;
                            const float qz = std::fabs(z - center.z) - half_ext.z;
                            const float ox = std::max(qx, 0.0f);
                            const float oy = std::max(qy, 0.0f);
                            const float oz = std::max(qz, 0.0f);
                            const float out_d = std::sqrt(ox * ox + oy * oy + oz * oz);
                            const float in_d  = std::min(std::max({qx, qy, qz}), 0.0f);
                            const float sdf   = out_d + in_d;

                            SdfBrickSetDist(brk, lx, ly, lz, sdf);
                            const bool solid = (sdf <= 0.0f);
                            SdfBrickSetSolid(brk, lx, ly, lz, solid);
                            const uint32_t off = SdfBrickVoxelOffset(lx, ly, lz);
                            brk.itu_mat_id[off] = solid ? static_cast<uint8_t>(mat_id)
                                                        : static_cast<uint8_t>(ItuMaterialId::Air);
                        }
                    }
                }
                bricks.push_back(brk);
            }
        }
    }
    return bricks;
}

// =============================================================================
// Test 1: ABI, FP16S Subnormal Resolution & Smagorinsky/Guo Moment Conservation
// =============================================================================
void TestAbiFp16sAndCollisionMath() {
    std::printf("\n=== [Test 1] ABI, Lehmann FP16S & Smagorinsky/HRR Guo Conservation ===\n");
    static_assert(sizeof(SdfMaterialBrick) == 2048, "SdfMaterialBrick size mismatch");
    static_assert(alignof(SdfMaterialBrick) == 256, "SdfMaterialBrick align mismatch");

    // Verify Lehmann FP16S subnormal reach (~1.82e-12) and subsonic precision
    const float tiny = 1.0e-10f;
    const __half h_tiny = FloatToFP16S(tiny);
    const float rt_tiny = FP16SToFloat(h_tiny);
    CHECK_TRUE(rt_tiny > 0.0f && std::fabs(rt_tiny - tiny) / tiny < 0.05f,
               "FP16S subnormal roundtrip failed for 1e-10: got %.3e", rt_tiny);

    const float typical = 0.0425f;
    const float rt_typ = FP16SToFloat(FloatToFP16S(typical));
    CHECK_NEAR(rt_typ, typical, 5e-5, "FP16S typical shifted DDF");

    // Verify Smagorinsky + Cumulant/HRR + Guo exact mass & momentum conservation
    float f_in[19];
    ComputeEquilibriumShifted(0.012f, 0.05f, -0.03f, -0.08f, f_in);
    // Perturb with non-equilibrium shear mode
    f_in[1] += 0.002f; f_in[2] += 0.002f;
    f_in[3] -= 0.002f; f_in[4] -= 0.002f;

    float mass_before = 0.0f, mx_before = 0.0f, my_before = 0.0f, mz_before = 0.0f;
    for (int i = 0; i < 19; ++i) {
        mass_before += f_in[i];
        mx_before   += static_cast<float>(kD3Q19Cx[i]) * f_in[i];
        my_before   += static_cast<float>(kD3Q19Cy[i]) * f_in[i];
        mz_before   += static_cast<float>(kD3Q19Cz[i]) * f_in[i];
    }

    const float Fx = 0.0005f, Fy = -0.0003f, Fz = -0.0020f;
    float f_out[19];
    float drho = 0.0f, ux = 0.0f, uy = 0.0f, uz = 0.0f;
    CollideSmagorinskyCumulantHRR(f_in, Fx, Fy, Fz, 0.5000045f, f_out, drho, ux, uy, uz);

    float mass_after = 0.0f, mx_after = 0.0f, my_after = 0.0f, mz_after = 0.0f;
    for (int i = 0; i < 19; ++i) {
        mass_after += f_out[i];
        mx_after   += static_cast<float>(kD3Q19Cx[i]) * f_out[i];
        my_after   += static_cast<float>(kD3Q19Cy[i]) * f_out[i];
        mz_after   += static_cast<float>(kD3Q19Cz[i]) * f_out[i];
    }

    CHECK_NEAR(mass_after, mass_before, 1e-6, "LBM mass conservation");
    CHECK_NEAR(mx_after, mx_before + Fx, 1e-6, "LBM Guo X momentum conservation");
    CHECK_NEAR(my_after, my_before + Fy, 1e-6, "LBM Guo Y momentum conservation");
    CHECK_NEAR(mz_after, mz_before + Fz, 1e-6, "LBM Guo Z momentum conservation");
    std::printf("  [OK] FP16S tiny(1e-10)->%.3e, Guo momentum conserved to <1e-6\n", rt_tiny);
}

// =============================================================================
// Test 2: Live RTX 5070 8-SM Green Context, 12 MiB L2 Pinning & Static Arenas
// =============================================================================
void TestGreenContextAndL2Pinning() {
    std::printf("\n=== [Test 2] Live RTX 5070 8-SM Green Context & 12 MiB L2 Pinning ===\n");
    {
        GpuCfdEngine eng;
        GpuCfdConfig cfg{};
        cfg.outer_tier = OuterGridTier::Balanced128;
        CHECK_TRUE(eng.initialize(cfg), "Balanced128 init failed: %s", eng.lastError().c_str());

        const GpuHardwareInfo hw = eng.hardwareInfo();
        std::printf("  GPU: %s (sm_%d%d), Total SMs=%u, GreenCtx SMs=%u (Host Game=%u), "
                    "minPart=%u, align=%u, L2=%.2f MiB (persistingMax=%.2f MiB, set=%.2f MiB), "
                    "StaticVRAM=%.1f MiB\n",
                    hw.device_name, hw.compute_major, hw.compute_minor,
                    hw.total_device_sms, hw.green_ctx_sms, hw.host_game_sms_remaining,
                    hw.min_sm_partition_size, hw.sm_alignment,
                    static_cast<double>(hw.l2_cache_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(hw.l2_persisting_max_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(hw.l2_persisting_set_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(hw.static_vram_arena_bytes) / (1024.0 * 1024.0));

        CHECK_TRUE(hw.owns_green_ctx, "Expected live RTX 5070 to create an owned CUDA 13.4 Green Context");
        CHECK_TRUE(hw.green_ctx_sms >= 8u, "Expected Green Context >= 8 SMs, got %u", hw.green_ctx_sms);
        CHECK_TRUE(hw.total_device_sms >= 16u && hw.host_game_sms_remaining == hw.total_device_sms - hw.green_ctx_sms,
                   "Host game SMs remaining mismatch (%u vs %u - %u)",
                   hw.host_game_sms_remaining, hw.total_device_sms, hw.green_ctx_sms);
        CHECK_TRUE(hw.l2_pinning_active, "Expected 12 MiB L2 persisting carveout to be active");
        CHECK_TRUE(hw.static_vram_arena_bytes == kTotalVramBalancedMiB * 1024ULL * 1024ULL,
                   "Balanced128 arena must be 172 MiB, got %zu B", hw.static_vram_arena_bytes);
        eng.shutdown();
    }

    {
        GpuCfdEngine eng;
        GpuCfdConfig cfg{};
        cfg.outer_tier = OuterGridTier::HighDomain256;
        CHECK_TRUE(eng.initialize(cfg), "HighDomain256 init failed: %s", eng.lastError().c_str());
        const GpuHardwareInfo hw = eng.hardwareInfo();
        CHECK_TRUE(hw.owns_green_ctx && hw.green_ctx_sms >= 8u, "HighDomain256 Green Context failed");
        CHECK_TRUE(hw.static_vram_arena_bytes == kTotalVramHighDomainMiB * 1024ULL * 1024ULL,
                   "HighDomain256 arena must be 710 MiB, got %zu B", hw.static_vram_arena_bytes);
        std::printf("  [OK] HighDomain256 static arena verified: %.1f MiB (8-SM Green Ctx)\n",
                    static_cast<double>(hw.static_vram_arena_bytes) / (1024.0 * 1024.0));
        eng.shutdown();
    }
}

// =============================================================================
// Test 3: 4,000 Hz 64^3 Wake Impulse Stability (500 Steps, Zero NaN, Subsonic)
// =============================================================================
void TestInnerWakeStability500Steps() {
    std::printf("\n=== [Test 3] 4,000 Hz 64^3 Wake Impulse Stability (500 Steps) ===\n");
    GpuCfdEngine eng;
    GpuCfdConfig cfg{};
    cfg.outer_tier        = OuterGridTier::Balanced128;
    cfg.initial_drone_pos = Vec3f{0.0f, 0.0f, 2.0f};
    cfg.initial_pilot_pos = Vec3f{0.0f, -15.0f, 1.6f};
    cfg.ambient_wind_mps  = Vec3f{2.5f, 0.0f, 0.0f};
    cfg.enable_outer_grid = true;
    cfg.enable_rf_solver  = false;
    CHECK_TRUE(eng.initialize(cfg), "Engine init failed: %s", eng.lastError().c_str());

    Vec3f probe_pos[kWakeProbeStations];
    MakeQuadProbePositions(cfg.initial_drone_pos, -0.06f, probe_pos);
    RotorWakeProbe64 probe_out{};

    constexpr int kSteps = 500;
    for (int s = 0; s < kSteps; ++s) {
        const RotorActuatorSplat64 splat = MakeQuadHoverSplat(cfg.initial_drone_pos, 6.8f, static_cast<uint64_t>(s));
        const bool ok = eng.stepInner4kHz(
            cfg.initial_drone_pos, cfg.initial_pilot_pos, cfg.ambient_wind_mps,
            &splat, probe_pos, &probe_out, nullptr, nullptr, 0u, (s == kSteps - 1));
        CHECK_TRUE(ok, "stepInner4kHz failed at step %d: %s", s, eng.lastError().c_str());
    }

    GpuStepDiagnostics diag{};
    CHECK_TRUE(eng.computeDiagnostics(1.85f, diag), "computeDiagnostics failed");

    float mean_uz = 0.0f;
    for (int i = 0; i < kWakeProbeStations; ++i) {
        mean_uz += probe_out.wake_vel_world_mps[i].z;
    }
    mean_uz /= static_cast<float>(kWakeProbeStations);

    std::printf("  500 steps @ 4,000 Hz: nan=%u, max_Ma_lat=%.4f (max_speed=%.2f m/s), "
                "probe_mean_uz=%.2f m/s, drho=[%.5f, %.5f], valid_mask=%08x_%08x\n",
                diag.nan_count, diag.max_lattice_mach, diag.max_speed_mps,
                mean_uz, diag.min_delta_rho, diag.max_delta_rho,
                probe_out.valid_mask_hi, probe_out.valid_mask_lo);

    CHECK_TRUE(diag.nan_count == 0u, "Detected %u NaN cells after 500 steps!", diag.nan_count);
    CHECK_TRUE(diag.max_lattice_mach > 0.01f && diag.max_lattice_mach <= 0.40f,
               "Lattice Mach out of subsonic envelope: %.4f", diag.max_lattice_mach);
    CHECK_TRUE(mean_uz < -0.8f, "Expected downward induced wake velocity < -0.8 m/s, got %.3f m/s", mean_uz);
    CHECK_TRUE(probe_out.valid_mask_lo == 0xFFFFFFFFu && probe_out.valid_mask_hi == 0xFFFFFFFFu,
               "All 64 wake probe stations should be valid inside inner 64^3 box");
}

// =============================================================================
// Test 4: Zero-Copy Sliding-Torus Shift Stability During Active Flight
// =============================================================================
void TestSlidingTorusShiftStability() {
    std::printf("\n=== [Test 4] Zero-Copy Sliding-Torus Shift Stability (35 m/s Dive) ===\n");
    GpuCfdEngine eng;
    GpuCfdConfig cfg{};
    cfg.outer_tier        = OuterGridTier::Balanced128;
    cfg.initial_drone_pos = Vec3f{0.0f, 0.0f, 10.0f};
    cfg.ambient_wind_mps  = Vec3f{1.0f, -0.5f, 0.0f};
    cfg.enable_outer_grid = true;
    cfg.enable_rf_solver  = false;
    CHECK_TRUE(eng.initialize(cfg), "Init failed: %s", eng.lastError().c_str());

    const Vec3i start_origin = eng.innerOrigin();
    Vec3f pos = cfg.initial_drone_pos;
    const Vec3f vel_mps{30.0f, 15.0f, -10.0f}; // |v| = 35.0 m/s fast FPV forward descent
    Vec3f probe_pos[kWakeProbeStations];
    RotorWakeProbe64 probe_out{};

    constexpr int kSteps = 420;
    for (int s = 0; s < kSteps; ++s) {
        pos += vel_mps * kInnerDtSeconds;
        const RotorActuatorSplat64 splat = MakeQuadHoverSplat(pos, 8.5f, static_cast<uint64_t>(s));
        MakeQuadProbePositions(pos, -0.05f, probe_pos);
        const bool ok = eng.stepInner4kHz(
            pos, cfg.initial_pilot_pos, cfg.ambient_wind_mps,
            &splat, probe_pos, &probe_out, nullptr, nullptr, 0u, (s == kSteps - 1));
        CHECK_TRUE(ok, "Sliding-torus step %d failed: %s", s, eng.lastError().c_str());
    }

    const Vec3i end_origin = eng.innerOrigin();
    const Vec3i shifted = end_origin - start_origin;
    GpuStepDiagnostics diag{};
    CHECK_TRUE(eng.computeDiagnostics(pos.z - 0.15f, diag), "Diagnostics failed");

    std::printf("  420 steps @ 35 m/s: origin shifted (%d, %d, %d) cells, nan=%u, max_Ma_lat=%.4f (%.2f m/s)\n",
                shifted.x, shifted.y, shifted.z, diag.nan_count, diag.max_lattice_mach, diag.max_speed_mps);

    CHECK_TRUE(std::abs(shifted.x) >= 50 && std::abs(shifted.y) >= 25 && std::abs(shifted.z) >= 15,
               "Expected multi-axis sliding-torus origin shift, got (%d,%d,%d)", shifted.x, shifted.y, shifted.z);
    CHECK_TRUE(diag.nan_count == 0u, "Detected %u NaNs during sliding-torus shifts", diag.nan_count);
    CHECK_TRUE(diag.max_lattice_mach <= 0.40f && diag.max_lattice_mach > 0.01f,
               "Sliding-torus Mach out of subsonic range: %.4f", diag.max_lattice_mach);
}

// =============================================================================
// Test 5: Ground-Effect Cushion Pressure Buildup over Flat SDF Floor Brick
//         (Uploaded via CUDA Graph LaunchStepWithBrickStream!)
// =============================================================================
void TestGroundEffectCushionPressure() {
    std::printf("\n=== [Test 5] Ground-Effect Cushion Pressure over Flat SDF Floor Brick ===\n");
    const Vec3f hover_pos{0.0f, 0.0f, 0.28f}; // 0.28 m (~4.3 rotor radii) above z = 0.0 m floor
    const float plane_z = 0.075f;             // Probe pressure plane 7.5 cm above floor
    Vec3f probe_pos[kWakeProbeStations];
    MakeQuadProbePositions(hover_pos, -0.05f, probe_pos);
    RotorWakeProbe64 probe_out{};

    // Case A: Free-air baseline (no floor bricks)
    GpuStepDiagnostics free_diag{};
    {
        GpuCfdEngine eng;
        GpuCfdConfig cfg{};
        cfg.outer_tier         = OuterGridTier::Balanced128;
        cfg.initial_drone_pos  = hover_pos;
        cfg.brick_voxel_size_m = 0.125f;
        cfg.enable_outer_grid  = false;
        cfg.enable_rf_solver   = false;
        CHECK_TRUE(eng.initialize(cfg), "Free-air init failed");

        for (int s = 0; s < 320; ++s) {
            const RotorActuatorSplat64 splat = MakeQuadHoverSplat(hover_pos, 9.0f, static_cast<uint64_t>(s));
            CHECK_TRUE(eng.stepInner4kHz(hover_pos, cfg.initial_pilot_pos, Vec3f{}, &splat,
                                         probe_pos, &probe_out, nullptr, nullptr, 0u, (s == 319)),
                       "Free-air step failed");
        }
        CHECK_TRUE(eng.computeDiagnostics(plane_z, free_diag), "Free-air diag failed");
    }

    // Case B: Hover over flat SDF concrete floor at z = 0.0 m streamed via CUDA Graph LaunchStepWithBrickStream!
    GpuStepDiagnostics ground_diag{};
    {
        GpuCfdEngine eng;
        GpuCfdConfig cfg{};
        cfg.outer_tier         = OuterGridTier::Balanced128;
        cfg.initial_drone_pos  = hover_pos;
        cfg.brick_voxel_size_m = 0.125f;
        cfg.enable_outer_grid  = false;
        cfg.enable_rf_solver   = false;
        CHECK_TRUE(eng.initialize(cfg), "Ground-effect init failed");

        const auto floor_bricks = BuildFlatFloorBricks(cfg.brick_voxel_size_m, 0.0f, 2.0f, ItuMaterialId::Concrete);
        CHECK_TRUE(!floor_bricks.empty(), "Floor brick list empty");

        for (int s = 0; s < 320; ++s) {
            const RotorActuatorSplat64 splat = MakeQuadHoverSplat(hover_pos, 9.0f, static_cast<uint64_t>(s));
            // Stream the flat SDF floor bricks on step 0 directly through CUDA Graph cudaGraphExecMemcpyNodeSetParams!
            const SdfMaterialBrick* dirty_ptr = (s == 0) ? floor_bricks.data() : nullptr;
            const uint32_t dirty_cnt = (s == 0) ? static_cast<uint32_t>(floor_bricks.size()) : 0u;
            CHECK_TRUE(eng.stepInner4kHz(hover_pos, cfg.initial_pilot_pos, Vec3f{}, &splat,
                                         probe_pos, &probe_out, nullptr, dirty_ptr, dirty_cnt, (s == 319)),
                       "Ground-effect step %d failed: %s", s, eng.lastError().c_str());
        }
        CHECK_TRUE(eng.computeDiagnostics(plane_z, ground_diag), "Ground-effect diag failed");
    }

    std::printf("  Floor bricks streamed via Graph DMA: solid_cells=%u, nan=%u, max_Ma_lat=%.4f\n",
                ground_diag.solid_cell_count, ground_diag.nan_count, ground_diag.max_lattice_mach);
    std::printf("  Pressure @ z=%.3fm: Free-Air mean=%.3f Pa (max=%.3f Pa) vs Ground-Effect mean=%.3f Pa (max=%.3f Pa)\n",
                plane_z,
                free_diag.probe_plane_mean_pa, free_diag.probe_plane_max_pa,
                ground_diag.probe_plane_mean_pa, ground_diag.probe_plane_max_pa);

    CHECK_TRUE(ground_diag.nan_count == 0u, "Ground-effect NaN detected");
    CHECK_TRUE(ground_diag.solid_cell_count > 10000u,
               "Expected floor SDF to mark >10,000 solid inner cells, got %u", ground_diag.solid_cell_count);
    CHECK_TRUE(ground_diag.max_lattice_mach <= 0.40f, "Ground-effect Mach exceeded 0.40");
    CHECK_TRUE(ground_diag.probe_plane_max_pa > free_diag.probe_plane_max_pa + 0.5f &&
               ground_diag.probe_plane_mean_pa > free_diag.probe_plane_mean_pa,
               "Expected clear ground-effect cushion pressure buildup above floor!");
}

// =============================================================================
// Test 6: Live RTX 5070 Balanced128 (500 Hz) & HighDomain256 (125 Hz) Benchmark
// =============================================================================
void TestLiveBenchmarksBalancedAndHighDomain() {
    std::printf("\n=== [Test 6] Live RTX 5070 Latency & Bandwidth Benchmark ===\n");

    auto bench_tier = [&](OuterGridTier tier, const char* name, float target_outer_hz, uint32_t outer_dim) {
        GpuCfdEngine eng;
        GpuCfdConfig cfg{};
        cfg.outer_tier        = tier;
        cfg.enable_outer_grid = false; // Benchmark inner & outer cleanly in isolation
        cfg.enable_rf_solver  = false;
        CHECK_TRUE(eng.initialize(cfg), "%s init failed: %s", name, eng.lastError().c_str());

        Vec3f probe_pos[kWakeProbeStations];
        MakeQuadProbePositions(cfg.initial_drone_pos, -0.05f, probe_pos);
        const RotorActuatorSplat64 splat = MakeQuadHoverSplat(cfg.initial_drone_pos, 6.8f, 0u);

        // Warm up inner 64^3
        for (int i = 0; i < 20; ++i) {
            eng.stepInner4kHz(cfg.initial_drone_pos, cfg.initial_pilot_pos, Vec3f{}, &splat,
                              probe_pos, nullptr, nullptr, nullptr, 0u, false);
        }
        cudaDeviceSynchronize();

        // Time 200 inner 64^3 steps back-to-back on 8-SM Green Context
        cudaEvent_t t0{}, t1{};
        cudaEventCreate(&t0);
        cudaEventCreate(&t1);
        constexpr int kInnerIters = 200;
        cudaEventRecord(t0);
        for (int i = 0; i < kInnerIters; ++i) {
            eng.stepInner4kHz(cfg.initial_drone_pos, cfg.initial_pilot_pos, Vec3f{}, &splat,
                              probe_pos, nullptr, nullptr, nullptr, 0u, false);
        }
        cudaDeviceSynchronize();
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        float inner_ms = 0.0f;
        cudaEventElapsedTime(&inner_ms, t0, t1);
        const float inner_us_per_step = (inner_ms * 1000.0f) / static_cast<float>(kInnerIters);
        const double inner_mlups = (static_cast<double>(kInnerCells) * 1e-6) / (inner_us_per_step * 1e-6);

        // Warm up & time 30 outer steps
        float outer_us_sum = 0.0f;
        for (int i = 0; i < 5; ++i) eng.stepOuterOnce(nullptr);
        constexpr int kOuterIters = 30;
        for (int i = 0; i < kOuterIters; ++i) {
            float us = 0.0f;
            CHECK_TRUE(eng.stepOuterOnce(&us), "%s outer step failed", name);
            outer_us_sum += us;
        }
        const float outer_us_per_step = outer_us_sum / static_cast<float>(kOuterIters);
        const double outer_cells = static_cast<double>(outer_dim) * outer_dim * outer_dim;
        const double outer_mlups = (outer_cells * 1e-6) / (outer_us_per_step * 1e-6);
        const double bytes_per_step = outer_cells * 19.0 * 2.0 * 2.0; // 1 read + 1 write of 19xFP16S
        const double achieved_gbs = (bytes_per_step * 1e-9) / (outer_us_per_step * 1e-6);
        const double sustained_gbs_at_hz = (bytes_per_step * 1e-9) * static_cast<double>(target_outer_hz);
        const float outer_budget_us = 1.0e6f / target_outer_hz;

        std::printf("  [%s] Inner 64^3 (4000 Hz, budget 250 us): %.1f us/step (%.1f MLUPS)\n",
                    name, inner_us_per_step, inner_mlups);
        std::printf("  [%s] Outer %u^3 (%.0f Hz, budget %.0f us): %.1f us/step (%.1f MLUPS, "
                    "peak %.1f GB/s, sustained @ %.0f Hz = %.1f GB/s)\n",
                    name, outer_dim, target_outer_hz, outer_budget_us,
                    outer_us_per_step, outer_mlups, achieved_gbs, target_outer_hz, sustained_gbs_at_hz);

        CHECK_TRUE(inner_us_per_step < 250.0f, "%s inner 64^3 step %.1f us exceeds 250 us (4 kHz) budget!",
                   name, inner_us_per_step);
        CHECK_TRUE(outer_us_per_step < outer_budget_us, "%s outer step %.1f us exceeds %.0f us budget!",
                   name, outer_us_per_step, outer_budget_us);
        CHECK_TRUE(sustained_gbs_at_hz <= 170.0, "%s sustained GDDR7 traffic %.1f GB/s exceeds 170 GB/s envelope!",
                   name, sustained_gbs_at_hz);

        cudaEventDestroy(t0);
        cudaEventDestroy(t1);
        eng.shutdown();
    };

    bench_tier(OuterGridTier::Balanced128,   "Balanced128",   500.0f, kOuterBalancedDim);
    bench_tier(OuterGridTier::HighDomain256, "HighDomain256", 125.0f, kOuterHighDomainDim);
}

// =============================================================================
// Test 7: Exact ITU-R P.2040-3 Table 3 (5.800 GHz), RHCP/LHCP & Knife-Edge Math
// =============================================================================
void TestItuP2040AndKnifeEdgeMath() {
    std::printf("\n=== [Test 7] ITU-R P.2040-3 5.800 GHz Table 3, RHCP/LHCP & Knife-Edge ===\n");

    struct RefRow {
        ItuMaterialId id;
        const char*   name;
        double        eps_re;
        double        sigma;
        double        eps_im;
        double        r0_mag;
        double        r0_db;
    };

    // Exact reference values from docs/ARCHITECTURE_AND_MATH.md lines 832-839
    const RefRow table[] = {
        { ItuMaterialId::Concrete,        "Concrete",          5.240, 0.18272, 0.5663,    0.3941, -8.09  },
        { ItuMaterialId::Brick,           "Brick",             3.910, 0.03153, 0.0977,    0.3284, -9.67  },
        { ItuMaterialId::Plasterboard,    "Plasterboard",      2.730, 0.04433, 0.1374,    0.2465, -12.16 },
        { ItuMaterialId::WoodFoliage,     "Wood / Foliage",    1.990, 0.03093, 0.0958,    0.1711, -15.34 },
        { ItuMaterialId::Glass,           "Glass",             6.310, 0.03792, 0.1175,    0.4306, -7.32  },
        { ItuMaterialId::Metal,           "Metal (PEC)",       1.000, 1.0e7,   3.099e7,   0.9997, -0.00  },
        { ItuMaterialId::MediumDryGround, "Medium Dry Ground", 12.582, 0.61441, 1.9041,   0.5632, -4.99  },
        { ItuMaterialId::WetGround,       "Wet Ground",        14.851, 1.47417, 4.5687,   0.5994, -4.45  }
    };

    for (const auto& ref : table) {
        const uint8_t mid = static_cast<uint8_t>(ref.id);
        const ItuMaterialProps p = EvalItuMaterial58GHz(mid, 5.800);
        const FresnelCircularResult f0 = ComputeFresnelCircular(p.eps_r, 1.0);
        const double r0_mag = f0.r_perp.abs();
        const double r0_db  = 20.0 * std::log10(r0_mag);

        std::printf("  [%u] %-17s: eps'=%.3f, sigma=%.5f, eps''=%.4g, |R(0)|=%.4f (%.2f dB), alpha=%.2f Np/m\n",
                    mid, ref.name, p.eps_r_real, p.sigma_s_m, p.eps_r_imag, r0_mag, r0_db, p.alpha_np_m);

        CHECK_NEAR(p.eps_r_real, ref.eps_re, 0.002, ref.name);
        CHECK_NEAR(r0_mag, ref.r0_mag, 0.0008, ref.name);
        CHECK_NEAR(r0_db, ref.r0_db, 0.02, ref.name);

        // Verify RHCP <-> LHCP normal-incidence flip: Gamma_same(0) == 0, |Gamma_opp(0)| == |R(0)|
        CHECK_NEAR(f0.gamma_same.abs(), 0.0, 1e-12, "Normal Gamma_same must vanish");
        CHECK_NEAR(f0.gamma_opp.abs(), r0_mag, 1e-12, "Normal |Gamma_opp| must equal |R(0)|");

        // Verify grazing limit strictly above pseudo-Brewster angle:
        // Note: Metal PEC (|eps_r| = 3.1e7) has cos(theta_B) ~ 1/sqrt(3.1e7) ~ 1.8e-4 (theta_B ~ 89.99 deg).
        const double cos_grazing = (ref.id == ItuMaterialId::Metal) ? 1.0e-5 : 0.001;
        const FresnelCircularResult fg = ComputeFresnelCircular(p.eps_r, cos_grazing);
        CHECK_TRUE(fg.gamma_same.abs() > 0.90 && fg.gamma_opp.abs() < 0.15,
                   "%s grazing circular reflection unexpected: |Gs|=%.4f, |Go|=%.4f",
                   ref.name, fg.gamma_same.abs(), fg.gamma_opp.abs());
    }

    // Verify Circular Jones Axial Ratio isolation
    const CircularJonesWeights ideal_cp = ComputeCircularJonesWeights(0.0);
    const ItuMaterialProps concrete = EvalItuMaterial58GHz(static_cast<uint8_t>(ItuMaterialId::Concrete));
    const FresnelCircularResult f_norm = ComputeFresnelCircular(concrete.eps_r, 1.0);
    const ComplexD j1_ideal = EvalCircularJones1Bounce(ideal_cp, ideal_cp, f_norm.gamma_same, f_norm.gamma_opp, true);
    CHECK_NEAR(j1_ideal.abs(), 0.0, 1e-12, "Ideal RHCP->RHCP must completely reject normal 1-bounce");

    // 2-bounce normal reflection flips RHCP->LHCP->RHCP and recovers |R(0)|^2 in co-polar!
    const ComplexD j2_ideal = EvalCircularJones2Bounce(
        ideal_cp, ideal_cp, f_norm.gamma_same, f_norm.gamma_opp, f_norm.gamma_same, f_norm.gamma_opp, true);
    CHECK_NEAR(j2_ideal.abs(), f_norm.r_perp.normSq(), 1e-12, "Ideal 2-bounce RHCP->LHCP->RHCP recovery");

    // Verify Fresnel-Kirchhoff single knife-edge diffraction formula against exact analytical values
    CHECK_NEAR(ComputeKnifeEdgeLossDb(-1.50), 0.0,    1e-6, "L_KE(v=-1.5)");
    CHECK_NEAR(ComputeKnifeEdgeLossDb(-0.78), 0.0,    1e-6, "L_KE(v=-0.78)");
    CHECK_NEAR(ComputeKnifeEdgeLossDb( 0.00), 6.0328, 0.01, "L_KE(v=0.0 grazing)");
    CHECK_NEAR(ComputeKnifeEdgeLossDb( 1.00), 13.9257, 0.01, "L_KE(v=1.0)");
    CHECK_NEAR(ComputeKnifeEdgeLossDb( 2.00), 19.0428, 0.01, "L_KE(v=2.0)");
    std::printf("  [OK] Knife-edge L_KE: v=-0.78->0.00 dB, v=0->%.2f dB, v=1->%.2f dB, v=2->%.2f dB\n",
                ComputeKnifeEdgeLossDb(0.0), ComputeKnifeEdgeLossDb(1.0), ComputeKnifeEdgeLossDb(2.0));
}

// =============================================================================
// Test 8: Live GPU 33-Ray 5.8 GHz Multipath RF + 512x512 RGBA16F Link Map
// =============================================================================
void TestLiveGpuRfMultipathAndLinkMap() {
    std::printf("\n=== [Test 8] Live GPU 33-Ray 5.8 GHz Multipath RF & 512x512 Link Map ===\n");
    GpuCfdEngine eng;
    GpuCfdConfig cfg{};
    cfg.outer_tier         = OuterGridTier::Balanced128;
    cfg.brick_voxel_size_m = 0.25f; // 2.0 m^3 bricks
    cfg.tx_power_dbm       = 24.0f; // 250 mW
    cfg.tx_axial_ratio_db  = 2.0f;  // Realistic FPV circular antenna AR
    cfg.rx_axial_ratio_db  = 2.0f;
    cfg.enable_outer_grid  = false;
    cfg.enable_rf_solver   = true;
    CHECK_TRUE(eng.initialize(cfg), "RF engine init failed: %s", eng.lastError().c_str());

    const Vec3f pilot_pos{0.0f, 0.0f, 2.0f};
    const Vec3f drone_pos{20.0f, 0.0f, 2.0f}; // D = 20.0 m

    // Case A: Clear free-space LOS
    RfChannelState rf_los{};
    CHECK_TRUE(eng.solveRf58GHz(drone_pos, pilot_pos, rf_los, false), "LOS RF solve failed");
    std::printf("  [LOS  20m] FSPL=%.2f dB, RSSI=%.2f dBm, SINR=%.2f dB, pen=%.2f dB, KE=%.2f dB, blocked=%u\n",
                rf_los.fspl_db, rf_los.rssi_dbm, rf_los.sinr_db,
                rf_los.penetration_loss_db, rf_los.knife_edge_loss_db, rf_los.los_blocked);
    CHECK_NEAR(rf_los.fspl_db, 73.74, 0.05, "20m 5.8 GHz FSPL");
    CHECK_TRUE(rf_los.los_blocked == 0u, "Clear LOS must not report blocked");
    CHECK_TRUE(rf_los.active_rays == kRfRayCount, "Expected 33 active rays");
    CHECK_TRUE(rf_los.sinr_db > 45.0f, "Expected clear 20m 250mW SINR > 45 dB, got %.2f", rf_los.sinr_db);

    // Case B: Concrete slab wall blocking the chord at x in [9.5, 10.5] (1.0 m thick, 6 m wide/tall)
    const auto concrete_wall = BuildBoxSdfBricks(
        cfg.brick_voxel_size_m, Vec3f{9.5f, -3.0f, 0.0f}, Vec3f{10.5f, 3.0f, 5.0f}, ItuMaterialId::Concrete);
    CHECK_TRUE(eng.uploadSdfBricks(concrete_wall.data(), static_cast<uint32_t>(concrete_wall.size())),
               "Concrete wall brick upload failed");

    RfChannelState rf_blocked{};
    CHECK_TRUE(eng.solveRf58GHz(drone_pos, pilot_pos, rf_blocked, false), "Blocked RF solve failed");
    std::printf("  [Wall 20m] RSSI=%.2f dBm, SINR=%.2f dB, pen=%.2f dB, KE=%.2f dB, blocked=%u\n",
                rf_blocked.rssi_dbm, rf_blocked.sinr_db,
                rf_blocked.penetration_loss_db, rf_blocked.knife_edge_loss_db, rf_blocked.los_blocked);
    CHECK_TRUE(rf_blocked.los_blocked == 1u, "Concrete wall must block LOS");
    CHECK_TRUE(rf_blocked.penetration_loss_db > 20.0f,
               "Expected 1m concrete penetration loss > 20 dB, got %.2f dB", rf_blocked.penetration_loss_db);
    CHECK_TRUE(rf_blocked.knife_edge_loss_db > 6.0f,
               "Expected blocked wall knife-edge loss > 6 dB, got %.2f dB", rf_blocked.knife_edge_loss_db);
    CHECK_TRUE(rf_blocked.sinr_db < rf_los.sinr_db - 10.0f,
               "Expected concrete wall to drop SINR by >10 dB (LOS=%.2f vs Wall=%.2f)",
               rf_los.sinr_db, rf_blocked.sinr_db);

    // Case C: Parallel metal canyon corridor (y = +3.5m & y = -3.5m) generating live multipath echoes + 512x512 map
    auto metal_canyon = BuildBoxSdfBricks(
        cfg.brick_voxel_size_m, Vec3f{0.0f, 3.5f, -1.0f}, Vec3f{22.0f, 4.5f, 6.0f}, ItuMaterialId::Metal);
    auto metal_south = BuildBoxSdfBricks(
        cfg.brick_voxel_size_m, Vec3f{0.0f, -4.5f, -1.0f}, Vec3f{22.0f, -3.5f, 6.0f}, ItuMaterialId::Metal);
    metal_canyon.insert(metal_canyon.end(), metal_south.begin(), metal_south.end());
    CHECK_TRUE(eng.uploadSdfBricks(metal_canyon.data(), static_cast<uint32_t>(metal_canyon.size())),
               "Metal canyon upload failed");

    RfChannelState rf_canyon{};
    CHECK_TRUE(eng.solveRf58GHz(drone_pos, pilot_pos, rf_canyon, true), "Metal canyon RF + 512x512 map failed");
    std::printf("  [Metal Alley] SINR=%.2f dB, tau_rms=%.2f ns, ghost_delay=%.4f us, ghost_gain=%.4f\n",
                rf_canyon.sinr_db, rf_canyon.delay_spread_ns, rf_canyon.ghost_delay_us, rf_canyon.ghost_gain);
    CHECK_TRUE(rf_canyon.los_blocked == 0u, "Alley corridor LOS should remain open");
    CHECK_TRUE(rf_canyon.ghost_gain > 0.001f && rf_canyon.ghost_delay_us > 0.001f && rf_canyon.delay_spread_ns > 0.1f,
               "Expected non-zero multipath ghosting from metal corridor walls (gain=%.4f, delay=%.4f us, tau=%.2f ns)",
               rf_canyon.ghost_gain, rf_canyon.ghost_delay_us, rf_canyon.delay_spread_ns);

    // Read back 512x512 RGBA16F link map and verify non-zero finite content
    std::vector<uint64_t> link_map(static_cast<size_t>(kRfLinkMapDim) * kRfLinkMapDim, 0ULL);
    CHECK_TRUE(eng.readRfLinkMap512(link_map.data()), "512x512 RGBA16F readback failed");
    int finite_nonzero = 0;
    for (size_t i = 0; i < link_map.size(); i += 64u) {
        const uint64_t px = link_map[i];
        const float r = HalfBitsToFloat(static_cast<uint16_t>(px & 0xFFFFu));
        const float a = HalfBitsToFloat(static_cast<uint16_t>((px >> 48) & 0xFFFFu));
        if (std::isfinite(r) && std::isfinite(a) && a >= 0.0f && a <= 1.01f) {
            ++finite_nonzero;
        }
    }
    CHECK_TRUE(finite_nonzero == static_cast<int>(link_map.size() / 64u),
               "512x512 RGBA16F link map had invalid/NaN pixels (%d / %zu valid)",
               finite_nonzero, link_map.size() / 64u);
    std::printf("  [OK] 512x512 RGBA16F shared link map readback verified (all sampled pixels finite & valid)\n");
}

// =============================================================================
// Test 9: Regression Suite — Simultaneous Inner+Outer Sliding-Torus Parity,
//         Non-Outer-Tick Dirty Brick Sync, Odd-Parity uploadSdfBricks & Outer-Off Wind
// =============================================================================
void TestSlidingTorusParityAndBrickSyncRegressions() {
    std::printf("\n=== [Test 9] Simultaneous Inner+Outer Sliding-Torus Parity & Brick Sync Regressions ===\n");

    // 9A: Uniform +20 m/s wind, 0 rotor splat, rapid dx = +0.06 m/step for 128 steps (simultaneous inner+outer shifts)
    for (int mode = 0; mode < 2; ++mode) {
        const bool enable_outer = (mode == 1);
        GpuCfdEngine eng;
        GpuCfdConfig cfg{};
        cfg.outer_tier        = OuterGridTier::Balanced128;
        cfg.initial_drone_pos = Vec3f{0.0f, 0.0f, 5.0f};
        cfg.ambient_wind_mps  = Vec3f{20.0f, 0.0f, 0.0f};
        cfg.enable_outer_grid = enable_outer;
        cfg.enable_rf_solver  = false;
        CHECK_TRUE(eng.initialize(cfg), "9A init (outer=%d) failed: %s", mode, eng.lastError().c_str());

        const Vec3i start_inner = eng.innerOrigin();
        const Vec3i start_outer = eng.outerOrigin();
        Vec3f pos = cfg.initial_drone_pos;
        Vec3f probe_pos[kWakeProbeStations];
        RotorWakeProbe64 probe_out{};

        constexpr int kSteps = 128;
        for (int s = 0; s < kSteps; ++s) {
            pos.x += 0.06f; // Shifts inner every step & outer every outer tick!
            MakeQuadProbePositions(pos, 0.0f, probe_pos);
            CHECK_TRUE(eng.stepInner4kHz(pos, cfg.initial_pilot_pos, cfg.ambient_wind_mps,
                                         nullptr, probe_pos, &probe_out, nullptr, nullptr, 0u, (s == kSteps - 1)),
                       "9A step %d (outer=%d) failed: %s", s, mode, eng.lastError().c_str());
        }

        GpuStepDiagnostics diag{};
        CHECK_TRUE(eng.computeDiagnostics(pos.z, diag), "9A diag failed");

        float min_ux = 1e9f, max_ux = -1e9f;
        for (int i = 0; i < kWakeProbeStations; ++i) {
            min_ux = std::min(min_ux, probe_out.wake_vel_world_mps[i].x);
            max_ux = std::max(max_ux, probe_out.wake_vel_world_mps[i].x);
        }
        const Vec3i d_inner = eng.innerOrigin() - start_inner;
        const Vec3i d_outer = eng.outerOrigin() - start_outer;
        std::printf("  [9A outer=%d] d_inner=(%d,%d,%d) d_outer=(%d,%d,%d) probe_ux=[%.3f, %.3f] m/s, drho=[%.6f, %.6f], nan=%u\n",
                    mode, d_inner.x, d_inner.y, d_inner.z, d_outer.x, d_outer.y, d_outer.z,
                    min_ux, max_ux, diag.min_delta_rho, diag.max_delta_rho, diag.nan_count);

        CHECK_TRUE(diag.nan_count == 0u, "9A (outer=%d) NaN detected", mode);
        CHECK_TRUE(d_inner.x >= 100, "9A (outer=%d) expected inner shift >= 100 cells, got %d", mode, d_inner.x);
        if (enable_outer) {
            CHECK_TRUE(d_outer.x >= 20, "9A (outer=1) expected outer shift >= 20 cells, got %d", d_outer.x);
        }
        CHECK_TRUE(min_ux > 19.90f && max_ux < 20.10f,
                   "9A (outer=%d) uniform +20 m/s wind corrupted by parity/shift: [%.3f, %.3f]", mode, min_ux, max_ux);
        CHECK_TRUE(std::fabs(diag.min_delta_rho) < 1e-3f && std::fabs(diag.max_delta_rho) < 1e-3f,
                   "9A (outer=%d) spurious pressure shockwave drho=[%.6f, %.6f]", mode, diag.min_delta_rho, diag.max_delta_rho);
    }

    // 9B: Non-outer-tick dirty brick upload (step 3) + odd-parity vs even-parity uploadSdfBricks() invariance
    {
        auto run_clear_at_step = [&](int clear_step, float& out_mean_ux, float& out_max_drho, uint32_t& out_nan) {
            GpuCfdEngine eng;
            GpuCfdConfig cfg{};
            cfg.outer_tier         = OuterGridTier::Balanced128;
            cfg.initial_drone_pos  = Vec3f{0.0f, 0.0f, 2.0f};
            cfg.ambient_wind_mps   = Vec3f{15.0f, 0.0f, 0.0f};
            cfg.brick_voxel_size_m = 0.25f;
            cfg.enable_outer_grid  = true;
            cfg.enable_rf_solver   = false;
            CHECK_TRUE(eng.initialize(cfg), "9B init failed");

            const auto box_bricks = BuildBoxSdfBricks(
                cfg.brick_voxel_size_m, Vec3f{-0.35f, -0.35f, 1.65f}, Vec3f{0.35f, 0.35f, 2.35f}, ItuMaterialId::Concrete);
            Vec3f probe_pos[kWakeProbeStations];
            MakeQuadProbePositions(cfg.initial_drone_pos, 0.0f, probe_pos);
            RotorWakeProbe64 probe_out{};

            // Stream dirty bricks on tick 3 (odd, non-outer tick since outer_substeps == 8!)
            for (int s = 0; s < clear_step; ++s) {
                const SdfMaterialBrick* dirty = (s == 3) ? box_bricks.data() : nullptr;
                const uint32_t cnt = (s == 3) ? static_cast<uint32_t>(box_bricks.size()) : 0u;
                CHECK_TRUE(eng.stepInner4kHz(cfg.initial_drone_pos, cfg.initial_pilot_pos, cfg.ambient_wind_mps,
                                             nullptr, probe_pos, &probe_out, nullptr, dirty, cnt, (s == clear_step - 1)),
                           "9B step %d failed", s);
            }
            // Clear obstacle via uploadSdfBricks(nullptr, 0) at even (12) or odd (13) parity
            CHECK_TRUE(eng.uploadSdfBricks(nullptr, 0u, true), "9B clear uploadSdfBricks failed");

            // Advance 200 steps (50 ms -> 0.75 m advection) so wake clears cleanly
            for (int s = 0; s < 200; ++s) {
                CHECK_TRUE(eng.stepInner4kHz(cfg.initial_drone_pos, cfg.initial_pilot_pos, cfg.ambient_wind_mps,
                                             nullptr, probe_pos, &probe_out, nullptr, nullptr, 0u, (s == 199)),
                           "9B post-clear step %d failed", s);
            }
            GpuStepDiagnostics diag{};
            CHECK_TRUE(eng.computeDiagnostics(2.0f, diag), "9B diag failed");
            CHECK_TRUE(diag.solid_cell_count == 0u, "9B expected 0 solids after brick clear");

            float sum_ux = 0.0f;
            for (int i = 0; i < kWakeProbeStations; ++i) sum_ux += probe_out.wake_vel_world_mps[i].x;
            out_mean_ux  = sum_ux / static_cast<float>(kWakeProbeStations);
            out_max_drho = std::max(std::fabs(diag.min_delta_rho), std::fabs(diag.max_delta_rho));
            out_nan      = diag.nan_count;
        };

        float ux_even = 0.0f, drho_even = 0.0f; uint32_t nan_even = 0u;
        float ux_odd  = 0.0f, drho_odd  = 0.0f; uint32_t nan_odd  = 0u;
        run_clear_at_step(12, ux_even, drho_even, nan_even); // even inner_parity == 0
        run_clear_at_step(13, ux_odd,  drho_odd,  nan_odd);  // odd  inner_parity == 1

        std::printf("  [9B even/odd parity clear + non-outer brick] even: ux=%.3f drho=%.5f nan=%u | odd: ux=%.3f drho=%.5f nan=%u\n",
                    ux_even, drho_even, nan_even, ux_odd, drho_odd, nan_odd);
        CHECK_TRUE(nan_even == 0u && nan_odd == 0u, "9B NaNs detected");
        CHECK_TRUE(ux_even > 11.5f && ux_odd > 11.5f && std::fabs(ux_even - ux_odd) < 0.3f,
                   "9B even vs odd uploadSdfBricks parity mismatch (even=%.3f, odd=%.3f)", ux_even, ux_odd);
        CHECK_TRUE(drho_odd < 0.005f, "9B odd-parity uncovered air left residual pressure spike %.5f", drho_odd);
    }

    // 9C: enable_outer_grid = false mid-flight wind step propagates cleanly into inner halo (not frozen by outer grid!)
    {
        GpuCfdEngine eng;
        GpuCfdConfig cfg{};
        cfg.outer_tier        = OuterGridTier::Balanced128;
        cfg.initial_drone_pos = Vec3f{0.0f, 0.0f, 3.0f};
        cfg.ambient_wind_mps  = Vec3f{0.0f, 0.0f, 0.0f};
        cfg.enable_outer_grid = false;
        cfg.enable_rf_solver  = false;
        CHECK_TRUE(eng.initialize(cfg), "9C init failed");

        Vec3f probe_pos[kWakeProbeStations];
        for (int i = 0; i < kWakeProbeStations; ++i) {
            probe_pos[i] = Vec3f{-1.50f, 0.0f, 3.0f};
        }
        RotorWakeProbe64 probe_out{};
        const Vec3f new_wind{12.0f, 0.0f, 0.0f};
        // 250 steps (62.5 ms -> acoustic wave travels 7.2 m > 3.2 m box)
        for (int s = 0; s < 250; ++s) {
            CHECK_TRUE(eng.stepInner4kHz(cfg.initial_drone_pos, cfg.initial_pilot_pos, new_wind,
                                         nullptr, probe_pos, &probe_out, nullptr, nullptr, 0u, (s == 249)),
                       "9C step failed");
        }
        const float edge_ux = probe_out.wake_vel_world_mps[0].x;
        std::printf("  [9C outer=0 mid-flight wind 0->12 m/s] inflow edge ux=%.3f m/s\n", edge_ux);
        CHECK_TRUE(edge_ux > 9.0f && edge_ux <= 12.5f,
                   "9C outer=0 halo failed to track updated ambient wind (got %.3f m/s)", edge_ux);
    }
}

// =============================================================================
// Test 10: 3D Bidirectional Inverted Thrust Reversal Wake Stability (< 30 ms!)
// =============================================================================
void Test3DReverseThrustWakeStability() {
    std::printf("\n=== [Test 10] 3D Bidirectional Inverted Thrust Reversal Stability ===\n");
    GpuCfdEngine eng;
    GpuCfdConfig cfg{};
    cfg.outer_tier        = OuterGridTier::Balanced128;
    cfg.initial_drone_pos = Vec3f{0.0f, 0.0f, 2.0f};
    cfg.initial_pilot_pos = Vec3f{0.0f, -15.0f, 1.6f};
    cfg.ambient_wind_mps  = Vec3f{1.0f, 0.0f, 0.0f};
    cfg.enable_outer_grid = true;
    cfg.enable_rf_solver  = false;
    CHECK_TRUE(eng.initialize(cfg), "Test 10 init failed: %s", eng.lastError().c_str());

    Vec3f probe_below[kWakeProbeStations];
    Vec3f probe_above[kWakeProbeStations];
    MakeQuadProbePositions(cfg.initial_drone_pos, -0.06f, probe_below);
    MakeQuadProbePositions(cfg.initial_drone_pos, +0.08f, probe_above);
    RotorWakeProbe64 probe_out{};
    GpuStepDiagnostics diag{};

    float peak_ma_all = 0.0f;
    uint64_t step_idx = 0u;

    auto mean_uz = [](const RotorWakeProbe64& p) {
        float sum = 0.0f;
        for (int i = 0; i < kWakeProbeStations; ++i) sum += p.wake_vel_world_mps[i].z;
        return sum / static_cast<float>(kWakeProbeStations);
    };

    // Phase 1: 200 steps (50 ms) strong normal +16 N thrust -> downward (-Z) wake
    for (int s = 0; s < 200; ++s, ++step_idx) {
        const RotorActuatorSplat64 splat = MakeQuadHoverSplat(cfg.initial_drone_pos, +16.0f, step_idx);
        CHECK_TRUE(eng.stepInner4kHz(cfg.initial_drone_pos, cfg.initial_pilot_pos, cfg.ambient_wind_mps,
                                     &splat, probe_below, &probe_out, nullptr, nullptr, 0u, (s == 199)),
                   "Test 10 phase 1 step failed");
    }
    const float uz_downwash = mean_uz(probe_out);
    CHECK_TRUE(eng.computeDiagnostics(1.85f, diag), "Test 10 phase 1 diag failed");
    peak_ma_all = std::max(peak_ma_all, diag.max_lattice_mach);
    CHECK_TRUE(diag.nan_count == 0u, "Phase 1 NaN detected (%u)", diag.nan_count);
    CHECK_TRUE(diag.max_lattice_mach <= 0.40f, "Phase 1 Ma_lat %.4f > 0.40", diag.max_lattice_mach);
    CHECK_TRUE(uz_downwash < -2.5f, "Expected strong -Z downwash < -2.5 m/s, got %.3f", uz_downwash);

    // Phase 2: Rapid 3D reversal (+16 N -> -24 N in 60 steps = 15 ms < 30 ms!) + 160 steps sustained upwash
    for (int s = 0; s < 220; ++s, ++step_idx) {
        const float alpha = std::min(1.0f, static_cast<float>(s) / 60.0f);
        const float thrust_n = 16.0f * (1.0f - alpha) + (-24.0f) * alpha;
        RotorActuatorSplat64 splat = MakeQuadHoverSplat(cfg.initial_drone_pos, thrust_n, step_idx);
        // Inject a hostile NaN station on step 30 to confirm kernel sanitization!
        if (s == 30) {
            splat.force_world_n[0] = Vec3f{NAN, INFINITY, -NAN};
        }
        const bool sync_now = (s == 60 || s == 119 || s == 219);
        CHECK_TRUE(eng.stepInner4kHz(cfg.initial_drone_pos, cfg.initial_pilot_pos, cfg.ambient_wind_mps,
                                     &splat, probe_above, &probe_out, nullptr, nullptr, 0u, sync_now),
                   "Test 10 phase 2 step failed");
        if (sync_now) {
            CHECK_TRUE(eng.computeDiagnostics(2.15f, diag), "Test 10 phase 2 diag failed");
            peak_ma_all = std::max(peak_ma_all, diag.max_lattice_mach);
            CHECK_TRUE(diag.nan_count == 0u, "Phase 2 NaN detected at s=%d (%u)", s, diag.nan_count);
            CHECK_TRUE(diag.max_lattice_mach <= 0.40f, "Phase 2 Ma_lat %.4f > 0.40 at s=%d", diag.max_lattice_mach, s);
            CHECK_TRUE(probe_out.max_lattice_mach <= 0.40f, "Phase 2 probe Ma_lat %.4f > 0.40", probe_out.max_lattice_mach);
        }
    }
    const float uz_upwash = mean_uz(probe_out);
    CHECK_TRUE(uz_upwash > +3.0f, "Expected reversed +Z upwash > +3.0 m/s, got %.3f", uz_upwash);

    // Phase 3: Instantaneous hard step-flip slam (-32 N -> +32 N -> -32 N every 40 steps = 10 ms!)
    for (int s = 0; s < 160; ++s, ++step_idx) {
        const float thrust_n = ((s / 40) % 2 == 0) ? +32.0f : -32.0f;
        const RotorActuatorSplat64 splat = MakeQuadHoverSplat(cfg.initial_drone_pos, thrust_n, step_idx);
        const bool sync_now = ((s % 40) == 39);
        CHECK_TRUE(eng.stepInner4kHz(cfg.initial_drone_pos, cfg.initial_pilot_pos, cfg.ambient_wind_mps,
                                     &splat, probe_below, &probe_out, nullptr, nullptr, 0u, sync_now),
                   "Test 10 phase 3 slam step failed");
        if (sync_now) {
            CHECK_TRUE(eng.computeDiagnostics(2.0f, diag), "Test 10 phase 3 diag failed");
            peak_ma_all = std::max(peak_ma_all, diag.max_lattice_mach);
            CHECK_TRUE(diag.nan_count == 0u, "Phase 3 slam NaN detected at s=%d", s);
            CHECK_TRUE(diag.max_lattice_mach <= 0.40f, "Phase 3 slam Ma_lat %.4f > 0.40", diag.max_lattice_mach);
        }
    }

    // Phase 4: Return to +16 N normal hover -> verify wake cleanly returns to -Z downwash
    for (int s = 0; s < 160; ++s, ++step_idx) {
        const RotorActuatorSplat64 splat = MakeQuadHoverSplat(cfg.initial_drone_pos, +16.0f, step_idx);
        CHECK_TRUE(eng.stepInner4kHz(cfg.initial_drone_pos, cfg.initial_pilot_pos, cfg.ambient_wind_mps,
                                     &splat, probe_below, &probe_out, nullptr, nullptr, 0u, (s == 159)),
                   "Test 10 phase 4 recovery failed");
    }
    const float uz_recovered = mean_uz(probe_out);
    CHECK_TRUE(eng.computeDiagnostics(1.85f, diag), "Test 10 phase 4 diag failed");
    peak_ma_all = std::max(peak_ma_all, diag.max_lattice_mach);
    std::printf("  3D Reversal: downwash=%.2f m/s -> inverted_upwash=+%.2f m/s -> slam_recovery=%.2f m/s | "
                "peak_Ma_lat=%.4f, nan=%u\n",
                uz_downwash, uz_upwash, uz_recovered, peak_ma_all, diag.nan_count);
    CHECK_TRUE(diag.nan_count == 0u, "Phase 4 NaN detected");
    CHECK_TRUE(peak_ma_all <= 0.40f, "Peak Ma_lat %.4f exceeded 0.40 during 3D reversals", peak_ma_all);
    CHECK_TRUE(uz_recovered < -2.0f, "Expected recovered downwash < -2.0 m/s, got %.3f", uz_recovered);
}

// =============================================================================
// Test 11: Trilinear Wake Probe Spatial Smoothness (Zero Voxel-Staircase Jitter)
// =============================================================================
void TestTrilinearWakeProbeSmoothness() {
    std::printf("\n=== [Test 11] Trilinear Wake Probe Spatial Smoothness & Wall dp/dn=0 ===\n");
    const Vec3f hover_pos{0.0f, 0.0f, 0.30f};
    GpuCfdEngine eng;
    GpuCfdConfig cfg{};
    cfg.outer_tier         = OuterGridTier::Balanced128;
    cfg.initial_drone_pos  = hover_pos;
    cfg.brick_voxel_size_m = 0.125f;
    cfg.enable_outer_grid  = false;
    cfg.enable_rf_solver   = false;
    CHECK_TRUE(eng.initialize(cfg), "Test 11 init failed: %s", eng.lastError().c_str());

    const auto floor_bricks = BuildFlatFloorBricks(cfg.brick_voxel_size_m, 0.0f, 2.0f, ItuMaterialId::Concrete);
    CHECK_TRUE(eng.uploadSdfBricks(floor_bricks.data(), static_cast<uint32_t>(floor_bricks.size())),
               "Test 11 floor upload failed");

    // 11A: Line sweep crossing 4 consecutive 0.05 m LBM cell faces in 3.17 mm increments through rotor jet
    Vec3f sweep_x[kWakeProbeStations];
    for (int i = 0; i < kWakeProbeStations; ++i) {
        const float x = -0.10f + 0.20f * (static_cast<float>(i) / static_cast<float>(kWakeProbeStations - 1));
        sweep_x[i] = Vec3f{x, 0.08f, 0.23f};
    }

    RotorWakeProbe64 probe_x{};
    for (int s = 0; s < 240; ++s) {
        const RotorActuatorSplat64 splat = MakeQuadHoverSplat(hover_pos, 10.0f, static_cast<uint64_t>(s));
        CHECK_TRUE(eng.stepInner4kHz(hover_pos, cfg.initial_pilot_pos, Vec3f{}, &splat,
                                     sweep_x, &probe_x, nullptr, nullptr, 0u, (s == 239)),
                   "Test 11A step failed");
    }

    float min_uz = 1e9f, max_uz = -1e9f;
    float max_step_duz = 0.0f;
    int subcell_nonzero_deltas = 0;
    for (int i = 0; i < kWakeProbeStations; ++i) {
        const float uz = probe_x.wake_vel_world_mps[i].z;
        CHECK_TRUE(std::isfinite(uz), "Test 11A non-finite probe velocity at i=%d", i);
        min_uz = std::min(min_uz, uz);
        max_uz = std::max(max_uz, uz);
        if (i > 0) {
            const float du = std::fabs(uz - probe_x.wake_vel_world_mps[i - 1].z);
            max_step_duz = std::max(max_step_duz, du);
            if (du > 1e-3f) ++subcell_nonzero_deltas;
        }
    }
    const float uz_span = max_uz - min_uz;
    std::printf("  [11A X-sweep 64 pts / 0.20 m] uz=[%.2f, %.2f] m/s (span=%.2f), max_step_duz=%.4f m/s, "
                "nonzero_subcell_steps=%d/63\n",
                min_uz, max_uz, uz_span, max_step_duz, subcell_nonzero_deltas);
    CHECK_TRUE(uz_span > 1.5f, "Expected strong wake shear profile (> 1.5 m/s span), got %.3f", uz_span);
    CHECK_TRUE(max_step_duz < 0.20f * uz_span && max_step_duz < 0.80f,
               "Voxel-staircase jitter detected in wake probe! max_step_duz=%.4f (span=%.3f)", max_step_duz, uz_span);
    CHECK_TRUE(subcell_nonzero_deltas >= 45,
               "Expected smooth sub-voxel interpolation across >=45/63 intervals, got %d", subcell_nonzero_deltas);

    // 11B: Vertical Z-sweep right down to the solid floor (z = 0.025..0.275 m) verifying smooth dp/dn = 0 pressure
    Vec3f sweep_z[kWakeProbeStations];
    for (int i = 0; i < kWakeProbeStations; ++i) {
        const float z = 0.025f + 0.25f * (static_cast<float>(i) / static_cast<float>(kWakeProbeStations - 1));
        sweep_z[i] = Vec3f{0.08f, 0.08f, z};
    }
    RotorWakeProbe64 probe_z{};
    const RotorActuatorSplat64 splat = MakeQuadHoverSplat(hover_pos, 10.0f, 240u);
    CHECK_TRUE(eng.stepInner4kHz(hover_pos, cfg.initial_pilot_pos, Vec3f{}, &splat,
                                 sweep_z, &probe_z, nullptr, nullptr, 0u, true),
               "Test 11B probe step failed");

    float max_step_dp = 0.0f;
    for (int i = 0; i < kWakeProbeStations; ++i) {
        CHECK_TRUE(std::isfinite(probe_z.pressure_delta_pa[i]), "Test 11B non-finite pressure at i=%d", i);
        if (i > 0) {
            max_step_dp = std::max(max_step_dp, std::fabs(probe_z.pressure_delta_pa[i] - probe_z.pressure_delta_pa[i - 1]));
        }
    }
    const float dp_floor_adj = probe_z.pressure_delta_pa[1];  // z ~ 0.029 m (right above floor)
    const float dp_one_cell  = probe_z.pressure_delta_pa[12]; // z ~ 0.073 m
    std::printf("  [11B Z-sweep above floor] dp(z=0.029m)=%.2f Pa, dp(z=0.073m)=%.2f Pa, max_step_dp=%.2f Pa\n",
                dp_floor_adj, dp_one_cell, max_step_dp);
    CHECK_TRUE(dp_floor_adj > 5.0f && dp_floor_adj >= 0.70f * dp_one_cell,
               "Wall-adjacent pressure dropped artificially near solid floor (%.2f vs %.2f Pa)",
               dp_floor_adj, dp_one_cell);
    CHECK_TRUE(max_step_dp < 15.0f, "Expected smooth vertical pressure transition, got max_step_dp=%.2f Pa", max_step_dp);
}

// =============================================================================
// Test 12: Coanda Vertical Wall Suction, No Torus-Wrap Wall Ghost, & Ground Recirculation
// =============================================================================
void TestCoandaWallAndGroundRecirculation() {
    std::printf("\n=== [Test 12] Coanda Vertical Wall Suction & Ground-Effect Recirculation ===\n");

    // 12A: Vertical wall at x <= 0.0 m; hover close beside wall at x = 0.22 m
    {
        const Vec3f hover_pos{0.22f, 0.0f, 1.50f};
        Vec3f probe_pts[kWakeProbeStations];
        // Stations  0..15: wall-side gap (x = 0.05 m, 17 cm from drone CoM, 5 cm from wall)
        // Stations 16..31: symmetric open-air side (x = 0.39 m, 17 cm from drone CoM on +X open side)
        // Stations 32..63: downwash jet centerline below drone (x = 0.22 m, z in [1.10, 1.35])
        for (int i = 0; i < 16; ++i) {
            const float fy = static_cast<float>(i % 4) / 3.0f - 0.5f;
            const float fz = static_cast<float>(i / 4) / 3.0f;
            probe_pts[i]      = Vec3f{0.05f, fy * 0.20f, 1.15f + fz * 0.30f};
            probe_pts[16 + i] = Vec3f{0.39f, fy * 0.20f, 1.15f + fz * 0.30f};
        }
        for (int i = 0; i < 32; ++i) {
            const float fy = static_cast<float>(i % 4) / 3.0f - 0.5f;
            const float fz = static_cast<float>(i / 4) / 7.0f;
            probe_pts[32 + i] = Vec3f{0.22f, fy * 0.20f, 1.10f + fz * 0.25f};
        }

        auto run_wall_case = [&](bool with_wall, float& out_wall_side_dp, float& out_open_side_dp,
                                 float& out_jet_ux, float& out_far_edge_ux, GpuStepDiagnostics& out_diag) {
            GpuCfdEngine eng;
            GpuCfdConfig cfg{};
            cfg.outer_tier         = OuterGridTier::Balanced128;
            cfg.initial_drone_pos  = hover_pos;
            cfg.brick_voxel_size_m = 0.125f;
            cfg.enable_outer_grid  = false;
            cfg.enable_rf_solver   = false;
            CHECK_TRUE(eng.initialize(cfg), "Test 12A init failed");

            if (with_wall) {
                const auto wall_bricks = BuildBoxSdfBricks(
                    cfg.brick_voxel_size_m, Vec3f{-2.0f, -2.5f, -0.5f}, Vec3f{0.0f, 2.5f, 3.5f}, ItuMaterialId::Concrete);
                CHECK_TRUE(eng.uploadSdfBricks(wall_bricks.data(), static_cast<uint32_t>(wall_bricks.size())),
                           "Test 12A wall upload failed");
            }

            RotorWakeProbe64 probe_out{};
            for (int s = 0; s < 360; ++s) {
                const RotorActuatorSplat64 splat = MakeQuadHoverSplat(hover_pos, 11.0f, static_cast<uint64_t>(s));
                CHECK_TRUE(eng.stepInner4kHz(hover_pos, cfg.initial_pilot_pos, Vec3f{}, &splat,
                                             probe_pts, &probe_out, nullptr, nullptr, 0u, (s == 359)),
                           "Test 12A step failed");
            }
            CHECK_TRUE(eng.computeDiagnostics(1.30f, out_diag), "Test 12A diag failed");

            float sum_dp_w = 0.0f, sum_dp_o = 0.0f, sum_ux = 0.0f;
            for (int i = 0; i < 16; ++i) {
                sum_dp_w += probe_out.pressure_delta_pa[i];
                sum_dp_o += probe_out.pressure_delta_pa[16 + i];
            }
            for (int i = 32; i < 64; ++i) sum_ux += probe_out.wake_vel_world_mps[i].x;
            out_wall_side_dp = sum_dp_w / 16.0f;
            out_open_side_dp = sum_dp_o / 16.0f;
            out_jet_ux       = sum_ux / 32.0f;

            // Also verify opposite open +X boundary (lx = 62) has ZERO phantom wrap-around bounce-back!
            Vec3f far_probe[kWakeProbeStations];
            const float far_x = (static_cast<float>(eng.innerOrigin().x) + 61.5f) * kInnerDxMeters;
            for (int i = 0; i < kWakeProbeStations; ++i) {
                far_probe[i] = Vec3f{far_x, 0.0f, hover_pos.z};
            }
            const Vec3f wind_x{10.0f, 0.0f, 0.0f};
            for (int s = 0; s < 80; ++s) {
                CHECK_TRUE(eng.stepInner4kHz(hover_pos, cfg.initial_pilot_pos, wind_x, nullptr,
                                             far_probe, &probe_out, nullptr, nullptr, 0u, (s == 79)),
                           "Test 12A far-edge check failed");
            }
            out_far_edge_ux = probe_out.wake_vel_world_mps[0].x;
        };

        float dp_w_free = 0.0f, dp_o_free = 0.0f, ux_free = 0.0f, far_free = 0.0f;
        float dp_w_wall = 0.0f, dp_o_wall = 0.0f, ux_wall = 0.0f, far_wall = 0.0f;
        GpuStepDiagnostics diag_free{}, diag_wall{};
        run_wall_case(false, dp_w_free, dp_o_free, ux_free, far_free, diag_free);
        run_wall_case(true,  dp_w_wall, dp_o_wall, ux_wall, far_wall, diag_wall);

        std::printf("  [12A Coanda Wall] Free: dp(L/R)=(%.2f, %.2f) Pa, jet_ux=%.3f m/s, far_open_ux=%.2f | "
                    "Wall: dp(L/R)=(%.2f, %.2f) Pa, jet_ux=%.3f m/s, far_open_ux=%.2f, solids=%u, nan=%u, Ma=%.4f\n",
                    dp_w_free, dp_o_free, ux_free, far_free,
                    dp_w_wall, dp_o_wall, ux_wall, far_wall,
                    diag_wall.solid_cell_count, diag_wall.nan_count, diag_wall.max_lattice_mach);

        CHECK_TRUE(diag_wall.nan_count == 0u && diag_wall.max_lattice_mach <= 0.40f,
                   "Test 12A wall stability violated (nan=%u, Ma=%.4f)", diag_wall.nan_count, diag_wall.max_lattice_mach);
        CHECK_TRUE(diag_wall.solid_cell_count > 10000u, "Expected solid wall cells > 10000");
        // Free air must be laterally symmetric; beside the -X wall, restricted entrainment creates
        // low-pressure wall-side suction (dp_wall < 0, asymmetric vs open side) and deflects the
        // downwash jet strongly toward the -X wall (Coanda attachment: ux_wall < ux_free - 0.5 m/s).
        CHECK_TRUE(std::fabs(ux_free) < 0.15f && std::fabs(dp_w_free - dp_o_free) < 1.0f,
                   "Expected symmetric free-air baseline (ux=%.3f, dp_L=%.2f, dp_R=%.2f)", ux_free, dp_w_free, dp_o_free);
        CHECK_TRUE(dp_w_wall < -2.0f && ux_wall < ux_free - 0.50f,
                   "Expected Coanda wall suction & wallward jet attachment (dp_w=%.2f, ux %.3f vs %.3f)",
                   dp_w_wall, ux_wall, ux_free);
        // Opposite open +X boundary must remain open (zero phantom wrap-around solid from lx=0 wall!)
        CHECK_TRUE(std::fabs(far_wall - far_free) < 1.5f && far_wall > 5.0f,
                   "Detected phantom wrap-around boundary interference on opposite +X face (wall=%.2f vs free=%.2f)",
                   far_wall, far_free);
    }

    // 12B: Ground-effect radial wall-jet outflow & outer toroidal recirculation ring
    {
        const Vec3f hover_pos{0.0f, 0.0f, 0.25f};
        Vec3f probe_pts[kWakeProbeStations];
        // Stations 0..31: inner ring at r = 0.30 m, z = 0.06 m (radial wall-jet above floor)
        // Stations 32..63: outer ring at r = 0.65 m, z = 0.20 m (upward recirculation vortex curl)
        for (int i = 0; i < 32; ++i) {
            const float ang = kTwoPiF * static_cast<float>(i) / 32.0f;
            probe_pts[i]      = Vec3f{0.30f * std::cos(ang), 0.30f * std::sin(ang), 0.06f};
            probe_pts[32 + i] = Vec3f{0.65f * std::cos(ang), 0.65f * std::sin(ang), 0.20f};
        }

        auto run_ground_case = [&](bool with_floor, float& out_ur_walljet, float& out_uz_recirc,
                                   GpuStepDiagnostics& out_diag) {
            GpuCfdEngine eng;
            GpuCfdConfig cfg{};
            cfg.outer_tier         = OuterGridTier::Balanced128;
            cfg.initial_drone_pos  = hover_pos;
            cfg.brick_voxel_size_m = 0.125f;
            cfg.enable_outer_grid  = false;
            cfg.enable_rf_solver   = false;
            CHECK_TRUE(eng.initialize(cfg), "Test 12B init failed");

            if (with_floor) {
                const auto floor_bricks = BuildFlatFloorBricks(cfg.brick_voxel_size_m, 0.0f, 2.0f, ItuMaterialId::Concrete);
                CHECK_TRUE(eng.uploadSdfBricks(floor_bricks.data(), static_cast<uint32_t>(floor_bricks.size())),
                           "Test 12B floor upload failed");
            }

            RotorWakeProbe64 probe_out{};
            for (int s = 0; s < 400; ++s) {
                const RotorActuatorSplat64 splat = MakeQuadHoverSplat(hover_pos, 10.0f, static_cast<uint64_t>(s));
                CHECK_TRUE(eng.stepInner4kHz(hover_pos, cfg.initial_pilot_pos, Vec3f{}, &splat,
                                             probe_pts, &probe_out, nullptr, nullptr, 0u, (s == 399)),
                           "Test 12B step failed");
            }
            CHECK_TRUE(eng.computeDiagnostics(0.075f, out_diag), "Test 12B diag failed");

            float sum_ur = 0.0f, sum_uz = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float ang = kTwoPiF * static_cast<float>(i) / 32.0f;
                const Vec3f v = probe_out.wake_vel_world_mps[i];
                sum_ur += v.x * std::cos(ang) + v.y * std::sin(ang);
                sum_uz += probe_out.wake_vel_world_mps[32 + i].z;
            }
            out_ur_walljet = sum_ur / 32.0f;
            out_uz_recirc  = sum_uz / 32.0f;
        };

        float ur_free = 0.0f, uz_free = 0.0f;
        float ur_gnd  = 0.0f, uz_gnd  = 0.0f;
        GpuStepDiagnostics diag_free{}, diag_gnd{};
        run_ground_case(false, ur_free, uz_free, diag_free);
        run_ground_case(true,  ur_gnd,  uz_gnd,  diag_gnd);

        std::printf("  [12B Ground Recirc] Free: ur_jet=%.3f m/s, uz_ring=%.3f m/s | "
                    "Ground: ur_jet=%.3f m/s, uz_ring=%.3f m/s, nan=%u, Ma=%.4f\n",
                    ur_free, uz_free, ur_gnd, uz_gnd, diag_gnd.nan_count, diag_gnd.max_lattice_mach);

        CHECK_TRUE(diag_gnd.nan_count == 0u && diag_gnd.max_lattice_mach <= 0.40f,
                   "Test 12B ground stability violated");
        CHECK_TRUE(ur_gnd > ur_free + 1.0f && ur_gnd > 1.5f,
                   "Expected strong radial ground wall-jet outflow (gnd=%.3f vs free=%.3f m/s)", ur_gnd, ur_free);
        CHECK_TRUE(uz_gnd > uz_free + 0.02f,
                   "Expected ground-effect outer recirculation upwash (gnd=%.3f vs free=%.3f m/s)", uz_gnd, uz_free);
    }
}

// =============================================================================
// Test 13: 5.8 GHz Antenna Elevation Pattern & Sub-Brick RF Spatial Smoothness
// =============================================================================
void TestRfAntennaPatternAndSpatialSmoothness() {
    std::printf("\n=== [Test 13] 5.8 GHz Antenna Elevation Pattern & Sub-Brick RF Smoothness ===\n");

    // 13A: Analytical dipole/cloverleaf elevation pattern & live GPU -10 dB overhead/underneath toroidal null
    {
        const double g_horiz = EvalCloverleafElevationGainPow(Vec3f{1.0f, 0.0f, 0.0f}, Vec3f{0.0f, 0.0f, 1.0f});
        const double g_45deg = EvalCloverleafElevationGainPow(Vec3f{1.0f, 0.0f, 1.0f}, Vec3f{0.0f, 0.0f, 1.0f});
        const double g_over  = EvalCloverleafElevationGainPow(Vec3f{0.0f, 0.0f, 1.0f}, Vec3f{0.0f, 0.0f, 1.0f});
        const double g_under = EvalCloverleafElevationGainPow(Vec3f{0.0f, 0.0f, -1.0f}, Vec3f{0.0f, 0.0f, 1.0f});

        CHECK_NEAR(10.0 * std::log10(g_horiz),  0.0, 1e-6, "Cloverleaf horizon gain [dB]");
        CHECK_NEAR(10.0 * std::log10(g_over),  -5.0, 1e-4, "Cloverleaf overhead null per-ant [dB]");
        CHECK_NEAR(10.0 * std::log10(g_under), -5.0, 1e-4, "Cloverleaf underneath null per-ant [dB]");
        CHECK_TRUE(g_horiz > g_45deg && g_45deg > g_over, "Elevation pattern must decrease monotonically toward pole");

        GpuCfdEngine eng;
        GpuCfdConfig cfg{};
        cfg.outer_tier         = OuterGridTier::Balanced128;
        cfg.brick_voxel_size_m = 0.25f;
        cfg.tx_power_dbm       = 24.0f;
        cfg.tx_axial_ratio_db  = 1.5f;
        cfg.rx_axial_ratio_db  = 1.5f;
        cfg.enable_outer_grid  = false;
        cfg.enable_rf_solver   = true;
        CHECK_TRUE(eng.initialize(cfg), "Test 13A init failed");

        const Vec3f pilot{0.0f, 0.0f, 2.0f};
        RfChannelState rf_horiz{}, rf_over{}, rf_under{}, rf_over_banked{};
        eng.setAntennaDirections(Vec3f{0.0f, 0.0f, 1.0f}, Vec3f{0.0f, 0.0f, 1.0f});
        CHECK_TRUE(eng.solveRf58GHz(Vec3f{20.0f, 0.0f,  2.0f}, pilot, rf_horiz, false), "13A horiz solve failed");
        CHECK_TRUE(eng.solveRf58GHz(Vec3f{ 0.0f, 0.0f, 22.0f}, pilot, rf_over,  false), "13A over solve failed");
        CHECK_TRUE(eng.solveRf58GHz(Vec3f{ 0.0f, 0.0f,-18.0f}, pilot, rf_under, false), "13A under solve failed");

        // Bank drone 90 deg while directly overhead -> TX antenna becomes horizontal, recovering ~+5.0 dB
        eng.setAntennaDirections(Vec3f{1.0f, 0.0f, 0.0f}, Vec3f{0.0f, 0.0f, 1.0f});
        CHECK_TRUE(eng.solveRf58GHz(Vec3f{0.0f, 0.0f, 22.0f}, pilot, rf_over_banked, false), "13A banked solve failed");

        const float null_over_db  = rf_over.rssi_dbm  - rf_horiz.rssi_dbm;
        const float null_under_db = rf_under.rssi_dbm - rf_horiz.rssi_dbm;
        const float banked_rec_db = rf_over_banked.rssi_dbm - rf_over.rssi_dbm;
        std::printf("  [13A Toroidal Null @ 20m] horiz=%.2f dBm | overhead=%.2f dBm (%.2f dB) | "
                    "underneath=%.2f dBm (%.2f dB) | overhead_banked=%.2f dBm (+%.2f dB recovery)\n",
                    rf_horiz.rssi_dbm, rf_over.rssi_dbm, null_over_db,
                    rf_under.rssi_dbm, null_under_db, rf_over_banked.rssi_dbm, banked_rec_db);

        CHECK_NEAR(rf_over.fspl_db, rf_horiz.fspl_db, 0.01, "Equal 20m range FSPL");
        CHECK_NEAR(null_over_db,  -10.0, 0.25, "Combined TX+RX overhead toroidal null [dB]");
        CHECK_NEAR(null_under_db, -10.0, 0.25, "Combined TX+RX underneath toroidal null [dB]");
        CHECK_NEAR(banked_rec_db,  +5.0, 0.25, "90-deg banked TX recovery directly overhead [dB]");
    }

    // 13B: Continuous vertical sweep across Wood/Plasterboard wall top edge (z = 4.0 m) — zero +6 dB grazing pop!
    {
        GpuCfdEngine eng;
        GpuCfdConfig cfg{};
        cfg.outer_tier         = OuterGridTier::Balanced128;
        cfg.brick_voxel_size_m = 0.25f;
        cfg.tx_power_dbm       = 24.0f;
        cfg.tx_axial_ratio_db  = 2.0f;
        cfg.rx_axial_ratio_db  = 2.0f;
        cfg.enable_outer_grid  = false;
        cfg.enable_rf_solver   = true;
        CHECK_TRUE(eng.initialize(cfg), "Test 13B init failed");

        // 0.50 m thick Wood/Foliage slab at x in [9.75, 10.25], z in [0.0, 4.0]
        const auto wood_wall = BuildBoxSdfBricks(
            cfg.brick_voxel_size_m, Vec3f{9.75f, -4.0f, 0.0f}, Vec3f{10.25f, 4.0f, 4.0f}, ItuMaterialId::WoodFoliage);
        CHECK_TRUE(eng.uploadSdfBricks(wood_wall.data(), static_cast<uint32_t>(wood_wall.size())),
                   "Test 13B wood wall upload failed");

        const Vec3f pilot{0.0f, 0.0f, 4.0f}; // Aligned with wall top z = 4.0 m so grazing happens cleanly at drone z = 4.0 m
        constexpr int kSamples = 101;
        float max_d_rssi = 0.0f;
        float max_d_sinr = 0.0f;
        float max_d_pen  = 0.0f;
        float rssi_prev = 0.0f, sinr_prev = 0.0f, pen_prev = 0.0f;
        float rssi_low = 0.0f, rssi_high = 0.0f, pen_low = 0.0f, pen_high = 0.0f;

        for (int i = 0; i < kSamples; ++i) {
            const float z = 2.5f + 3.0f * (static_cast<float>(i) / static_cast<float>(kSamples - 1)); // 3 cm steps
            RfChannelState rf{};
            CHECK_TRUE(eng.solveRf58GHz(Vec3f{20.0f, 0.0f, z}, pilot, rf, false), "13B sweep failed at i=%d", i);
            CHECK_TRUE(std::isfinite(rf.rssi_dbm) && std::isfinite(rf.sinr_db) &&
                       std::isfinite(rf.penetration_loss_db) && std::isfinite(rf.knife_edge_loss_db),
                       "13B non-finite RF output at i=%d", i);
            if (i == 0) { rssi_low = rf.rssi_dbm; pen_low = rf.penetration_loss_db; }
            if (i == kSamples - 1) { rssi_high = rf.rssi_dbm; pen_high = rf.penetration_loss_db; }
            if (i > 0) {
                max_d_rssi = std::max(max_d_rssi, std::fabs(rf.rssi_dbm - rssi_prev));
                max_d_sinr = std::max(max_d_sinr, std::fabs(rf.sinr_db  - sinr_prev));
                max_d_pen  = std::max(max_d_pen,  std::fabs(rf.penetration_loss_db - pen_prev));
            }
            rssi_prev = rf.rssi_dbm;
            sinr_prev = rf.sinr_db;
            pen_prev  = rf.penetration_loss_db;
        }

        std::printf("  [13B Grazing Edge Sweep 101x3cm] RSSI %.2f->%.2f dBm (max_step=%.2f dB), "
                    "max_dSINR=%.2f dB, pen %.2f->%.2f dB (max_dPen=%.2f dB)\n",
                    rssi_low, rssi_high, max_d_rssi, max_d_sinr, pen_low, pen_high, max_d_pen);
        CHECK_TRUE(pen_low > 10.0f && pen_high < 0.05f,
                   "Expected Wood wall penetration to transition from >10 dB to 0 dB (%.2f -> %.2f)", pen_low, pen_high);
        CHECK_TRUE(rssi_high > rssi_low + 4.0f, "Expected clear LOS RSSI > blocked RSSI + 4 dB");
        CHECK_TRUE(max_d_rssi < 2.0f && max_d_sinr < 2.0f,
                   "Detected grazing edge pop or voxel-face flicker! max_dRSSI=%.2f dB, max_dSINR=%.2f dB",
                   max_d_rssi, max_d_sinr);
    }

    // 13C: Metal corridor multipath sweep across |chord_dir.z| = 0.9 overhead transition (zero basis snap!)
    {
        GpuCfdEngine eng;
        GpuCfdConfig cfg{};
        cfg.outer_tier         = OuterGridTier::Balanced128;
        cfg.brick_voxel_size_m = 0.25f;
        cfg.tx_power_dbm       = 24.0f;
        cfg.tx_axial_ratio_db  = 2.0f;
        cfg.rx_axial_ratio_db  = 2.0f;
        cfg.enable_outer_grid  = false;
        cfg.enable_rf_solver   = true;
        CHECK_TRUE(eng.initialize(cfg), "Test 13C init failed");

        auto canyon = BuildBoxSdfBricks(
            cfg.brick_voxel_size_m, Vec3f{-4.0f, 3.5f, -1.0f}, Vec3f{22.0f, 4.5f, 16.0f}, ItuMaterialId::Metal);
        auto south = BuildBoxSdfBricks(
            cfg.brick_voxel_size_m, Vec3f{-4.0f, -4.5f, -1.0f}, Vec3f{22.0f, -3.5f, 16.0f}, ItuMaterialId::Metal);
        canyon.insert(canyon.end(), south.begin(), south.end());
        CHECK_TRUE(eng.uploadSdfBricks(canyon.data(), static_cast<uint32_t>(canyon.size())),
                   "Test 13C metal canyon upload failed");

        const Vec3f pilot{0.0f, 0.0f, 2.0f};
        // Sweep 1: horizontal sweep inside metal canyon (x = 18.0 -> 20.0 m, 5 cm steps, crossing 8 voxel faces!)
        constexpr int kHorizSteps = 41;
        float max_d_delay_h = 0.0f, max_d_tau_h = 0.0f, max_d_gain_h = 0.0f;
        float min_delay_h = 1e9f, max_delay_h = 0.0f, max_gain_h = 0.0f;
        float prev_d = 0.0f, prev_t = 0.0f, prev_g = 0.0f;
        for (int i = 0; i < kHorizSteps; ++i) {
            const float x = 18.0f + 2.0f * (static_cast<float>(i) / static_cast<float>(kHorizSteps - 1));
            RfChannelState rf{};
            CHECK_TRUE(eng.solveRf58GHz(Vec3f{x, 0.0f, 2.0f}, pilot, rf, false), "13C horiz sweep failed at i=%d", i);
            CHECK_TRUE(std::isfinite(rf.ghost_delay_us) && std::isfinite(rf.delay_spread_ns) &&
                       std::isfinite(rf.ghost_gain) && std::isfinite(rf.sinr_db),
                       "13C horiz non-finite RF multipath at i=%d", i);
            min_delay_h = std::min(min_delay_h, rf.ghost_delay_us);
            max_delay_h = std::max(max_delay_h, rf.ghost_delay_us);
            max_gain_h  = std::max(max_gain_h,  rf.ghost_gain);
            if (i > 0) {
                max_d_delay_h = std::max(max_d_delay_h, std::fabs(rf.ghost_delay_us - prev_d));
                max_d_tau_h   = std::max(max_d_tau_h,   std::fabs(rf.delay_spread_ns - prev_t));
                max_d_gain_h  = std::max(max_d_gain_h,  std::fabs(rf.ghost_gain - prev_g));
            }
            prev_d = rf.ghost_delay_us;
            prev_t = rf.delay_spread_ns;
            prev_g = rf.ghost_gain;
        }
        std::printf("  [13C Metal Corridor Horiz Sweep] ghost_delay=[%.4f, %.4f] us (max_step=%.4f), "
                    "max_gain=%.4f (max_dGain=%.4f), max_dTau=%.2f ns\n",
                    min_delay_h, max_delay_h, max_d_delay_h, max_gain_h, max_d_gain_h, max_d_tau_h);
        CHECK_TRUE(max_gain_h > 0.05f && max_delay_h > 0.005f,
                   "Expected strong active multipath echoes inside metal corridor (gain=%.4f, delay=%.4f us)",
                   max_gain_h, max_delay_h);
        CHECK_TRUE(max_d_delay_h < 0.010f && max_d_gain_h < 0.05f && max_d_tau_h < 1.5f,
                   "Detected multipath voxel-face flicker (d_delay=%.4f us, d_gain=%.4f, d_tau=%.2f ns)",
                   max_d_delay_h, max_d_gain_h, max_d_tau_h);

        // Sweep 2: overhead sweep crossing |chord_dir.z| = 0.90 (x = 6.0 -> 2.0 m at z = 12.0 m)
        constexpr int kSteps = 41;
        float max_d_ghost_delay = 0.0f;
        float max_d_tau         = 0.0f;
        float max_gain_over     = 0.0f;
        float prev_delay = 0.0f, prev_tau = 0.0f;
        for (int i = 0; i < kSteps; ++i) {
            const float x = 6.0f - 4.0f * (static_cast<float>(i) / static_cast<float>(kSteps - 1));
            RfChannelState rf{};
            CHECK_TRUE(eng.solveRf58GHz(Vec3f{x, 0.0f, 12.0f}, pilot, rf, false), "13C over sweep failed at i=%d", i);
            CHECK_TRUE(std::isfinite(rf.ghost_delay_us) && std::isfinite(rf.delay_spread_ns) &&
                       std::isfinite(rf.ghost_gain) && std::isfinite(rf.sinr_db),
                       "13C over non-finite RF multipath at i=%d", i);
            max_gain_over = std::max(max_gain_over, rf.ghost_gain);
            if (i > 0) {
                max_d_ghost_delay = std::max(max_d_ghost_delay, std::fabs(rf.ghost_delay_us - prev_delay));
                max_d_tau         = std::max(max_d_tau, std::fabs(rf.delay_spread_ns - prev_tau));
            }
            prev_delay = rf.ghost_delay_us;
            prev_tau   = rf.delay_spread_ns;
        }
        std::printf("  [13C Overhead Elevation Crossing] max_gain=%.4f, max_d_ghost_delay=%.4f us, max_d_tau=%.2f ns\n",
                    max_gain_over, max_d_ghost_delay, max_d_tau);
        CHECK_TRUE(max_d_ghost_delay < 0.025f && max_d_tau < 5.0f,
                   "Detected multipath delay jump across overhead elevation crossing (d_delay=%.4f us, d_tau=%.2f ns)",
                   max_d_ghost_delay, max_d_tau);
    }
}

} // namespace

int main() {
    std::printf("RealDrone-FPV (libfpv-hetero) — Blackwell sm_120 GPU CFD & 5.8 GHz RF Test Suite\n");
    TestAbiFp16sAndCollisionMath();
    TestGreenContextAndL2Pinning();
    TestInnerWakeStability500Steps();
    TestSlidingTorusShiftStability();
    TestGroundEffectCushionPressure();
    TestLiveBenchmarksBalancedAndHighDomain();
    TestItuP2040AndKnifeEdgeMath();
    TestLiveGpuRfMultipathAndLinkMap();
    TestSlidingTorusParityAndBrickSyncRegressions();
    Test3DReverseThrustWakeStability();
    TestTrilinearWakeProbeSmoothness();
    TestCoandaWallAndGroundRecirculation();
    TestRfAntennaPatternAndSpatialSmoothness();

    if (g_failures == 0) {
        std::printf("\n[ALL PASSED] 13/13 Blackwell GPU CFD & 5.8 GHz RF test suites passed with 0 failures!\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "\n[FAILED] %d assertion failure(s)!\n", g_failures);
    return EXIT_FAILURE;
}
