// SPDX-License-Identifier: GPL-3.0-or-later
//
// RealDrone-FPV (libfpv-hetero) — World Collision & Firmware HIL Verification Suite
//
// Links real JoltPhysics 5.7.0 and exercises:
//   1. JoltWorldCache 4 GiB LRU spatial chunk cache (Mesh, Box, ConvexHull, HeightField, SHM ingestion)
//   2. 32 kHz swept blade-tip arc CCD truncating outer __mmask16 bits, plastic bend & imbalance
//   3. 32 kHz viscoelastic whoop-duct torus wall-ride CCD verifying mu_k = 0.18 friction ratio
//   4. Async CPU mesh-to-2,048B SdfMaterialBrick compiler, NanoVDB Mask<3> bits, FP16 SDF & Morton lookup
//   5. Exact integer-us multi-rate 3.2 kHz BMI270 alternating 312/313 us (zero drift over 64,000 ticks)
//      and 8 kHz ICM-42688-P (125 us exact) + 8 kHz Blackbox FpvBlackboxRing + SimITL 8 kHz patch check
//   6. Async 250 Hz & 500 Hz ExpressLRS crystal drift, Gaussian jitter, packet-loss gating & failsafe
//   7. RadioHidInput 16-channel EdgeTX HID parsing, calibration, deadband & 11-bit CRSF [172..1811]
//   8. Portable C11 Quicksilver SITL shim mapping all 12 AUX channels state.aux[0..11] & Blackbox ring

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "collision_world/jolt_world_cache.h"
#include "collision_world/sdf_brick_compiler.h"
#include "firmware_hil/multirate_scheduler.h"
#include "firmware_hil/quicksilver_sitl_shim.h"
#include "firmware_hil/radio_hid_input.h"
#include "firmware_hil/simitl_adapter.h"
#include "libfpv_hetero/firmware_vtable.h"
#include "libfpv_hetero/gpu_types.h"
#include "libfpv_hetero/shm_protocol.h"
#include "libfpv_hetero/types.h"

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                                      \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);             \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

#define EXPECT_NEAR(a, b, tol)                                                                 \
    do {                                                                                       \
        const double _va = static_cast<double>(a);                                             \
        const double _vb = static_cast<double>(b);                                             \
        if (std::fabs(_va - _vb) > static_cast<double>(tol)) {                                 \
            std::fprintf(stderr, "FAIL [%s:%d]: |%s (%.6f) - %s (%.6f)| > %.6f\n",             \
                         __FILE__, __LINE__, #a, _va, #b, _vb, static_cast<double>(tol));      \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

// Build a closed outward-winding 12-triangle axis-aligned box mesh [min_p, max_p]
std::vector<fpv::world::WorldTriangle> MakeClosedBoxMesh(const fpv::Vec3f& min_p,
                                                         const fpv::Vec3f& max_p,
                                                         uint8_t           itu_mat_id) {
    const fpv::Vec3f p000{min_p.x, min_p.y, min_p.z};
    const fpv::Vec3f p100{max_p.x, min_p.y, min_p.z};
    const fpv::Vec3f p110{max_p.x, max_p.y, min_p.z};
    const fpv::Vec3f p010{min_p.x, max_p.y, min_p.z};
    const fpv::Vec3f p001{min_p.x, min_p.y, max_p.z};
    const fpv::Vec3f p101{max_p.x, min_p.y, max_p.z};
    const fpv::Vec3f p111{max_p.x, max_p.y, max_p.z};
    const fpv::Vec3f p011{min_p.x, max_p.y, max_p.z};

    std::vector<fpv::world::WorldTriangle> tris;
    tris.reserve(12);
    auto add_quad = [&](const fpv::Vec3f& a, const fpv::Vec3f& b, const fpv::Vec3f& c, const fpv::Vec3f& d) {
        tris.push_back({a, b, c, itu_mat_id});
        tris.push_back({a, c, d, itu_mat_id});
    };
    // Outward CCW winding:
    add_quad(p100, p110, p111, p101); // +X
    add_quad(p010, p000, p001, p011); // -X
    add_quad(p110, p010, p011, p111); // +Y
    add_quad(p000, p100, p101, p001); // -Y
    add_quad(p001, p101, p111, p011); // +Z
    add_quad(p010, p110, p100, p000); // -Z
    return tris;
}

void TestJoltLruChunkCacheAndShapes() {
    std::printf("[TEST] 1. JoltWorldCache shapes (Mesh/Box/Convex/HeightField) & LRU eviction...\n");

    fpv::world::JoltWorldCache world(fpv::world::kDefaultLruBudgetBytes, 4096u);
    fpv::world::ChunkGeometryDesc chunk{};
    chunk.chunk_coord = {0, 0, 0};
    chunk.version     = 1u;
    chunk.triangles   = MakeClosedBoxMesh({5.0f, -2.0f, 0.0f}, {5.5f, 2.0f, 4.0f},
                                          static_cast<uint8_t>(fpv::gpu::ItuMaterialId::Concrete));
    chunk.boxes.push_back({{0.0f, 6.0f, 1.0f}, {0.5f, 0.5f, 1.0f}, fpv::Quatd::Identity(),
                           static_cast<uint8_t>(fpv::gpu::ItuMaterialId::Metal)});

    // Convex hull (tetrahedron / pyramid around x = -4, y = 0, z in [0..2])
    fpv::world::WorldConvexHull hull{};
    hull.position   = {-4.0f, 0.0f, 0.0f};
    hull.itu_mat_id = static_cast<uint8_t>(fpv::gpu::ItuMaterialId::Brick);
    hull.points     = {{-1.0f, -1.0f, 0.0f}, {1.0f, -1.0f, 0.0f}, {1.0f, 1.0f, 0.0f},
                       {-1.0f, 1.0f, 0.0f},  {0.0f, 0.0f, 2.0f}};
    chunk.convex_hulls.push_back(std::move(hull));

    // Flat Z-up heightfield ground at z = -0.5 m across x,y in [0..15]
    fpv::world::WorldHeightField hf{};
    hf.offset       = {0.0f, 0.0f, -0.5f};
    hf.scale        = {1.0f, 1.0f, 1.0f};
    hf.sample_count = 16u;
    hf.heights.assign(16u * 16u, 0.0f);
    hf.itu_mat_id   = static_cast<uint8_t>(fpv::gpu::ItuMaterialId::MediumDryGround);
    hf.z_up_terrain = true;
    chunk.height_fields.push_back(std::move(hf));

    EXPECT_TRUE(world.InsertOrUpdateChunk(chunk));
    EXPECT_TRUE(world.ContainsChunk({0, 0, 0}));

    // Raycast against MeshShape wall
    auto r_mesh = world.CastRay({3.0f, 0.0f, 1.5f}, {4.0f, 0.0f, 0.0f});
    EXPECT_TRUE(r_mesh.hit);
    EXPECT_NEAR(r_mesh.position.x, 5.0f, 0.01f);
    EXPECT_TRUE(r_mesh.itu_mat_id == static_cast<uint8_t>(fpv::gpu::ItuMaterialId::Concrete));

    // Raycast against BoxShape
    auto r_box = world.CastRay({0.0f, 4.0f, 1.0f}, {0.0f, 4.0f, 0.0f});
    EXPECT_TRUE(r_box.hit);
    EXPECT_NEAR(r_box.position.y, 5.5f, 0.01f);
    EXPECT_TRUE(r_box.itu_mat_id == static_cast<uint8_t>(fpv::gpu::ItuMaterialId::Metal));

    // Raycast against ConvexHullShape
    auto r_hull = world.CastRay({-4.0f, 0.0f, 4.0f}, {0.0f, 0.0f, -5.0f});
    EXPECT_TRUE(r_hull.hit);
    EXPECT_NEAR(r_hull.position.z, 2.0f, 0.03f);
    EXPECT_TRUE(r_hull.itu_mat_id == static_cast<uint8_t>(fpv::gpu::ItuMaterialId::Brick));

    // Raycast down against Z-up HeightFieldShape
    auto r_hf = world.CastRay({2.0f, 2.0f, 3.0f}, {0.0f, 0.0f, -5.0f});
    EXPECT_TRUE(r_hf.hit);
    EXPECT_NEAR(r_hf.position.z, -0.5f, 0.02f);
    EXPECT_TRUE(r_hf.itu_mat_id == static_cast<uint8_t>(fpv::gpu::ItuMaterialId::MediumDryGround));

    // Test SHM collision chunk ingestion & eviction
    fpv::shm::ShmCollisionChunkMsg shm_msg{};
    shm_msg.chunk_coord_32m = {1, 0, 0};
    shm_msg.flags           = fpv::shm::kChunkFlagReplace;
    shm_msg.chunk_version   = 2u;
    shm_msg.num_boxes       = 1u;
    shm_msg.boxes[0]        = {{35.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f}, {0.0f, 0.0f, 0.0f, 1.0f}, 2u, 0u, 0u};
    EXPECT_TRUE(world.IngestShmChunk(shm_msg));
    EXPECT_TRUE(world.ContainsChunk({1, 0, 0}));
    auto r_shm = world.CastRay({32.0f, 0.0f, 1.0f}, {5.0f, 0.0f, 0.0f});
    EXPECT_TRUE(r_shm.hit);
    EXPECT_NEAR(r_shm.position.x, 34.0f, 0.02f);

    // Deterministic LRU eviction under tight memory budget (12 KB -> fits ~2 mesh chunks, evicts oldest)
    fpv::world::JoltWorldCache small_lru(12000ULL, 1024u);
    for (int cx = 0; cx < 5; ++cx) {
        fpv::world::ChunkGeometryDesc c{};
        c.chunk_coord = {cx, 0, 0};
        const float x0 = static_cast<float>(cx) * 32.0f + 1.0f;
        c.triangles    = MakeClosedBoxMesh({x0, 0.0f, 0.0f}, {x0 + 1.0f, 1.0f, 1.0f}, 1u);
        EXPECT_TRUE(small_lru.InsertOrUpdateChunk(c));
    }
    const auto st = small_lru.GetStats();
    EXPECT_TRUE(st.eviction_count >= 2u);
    EXPECT_TRUE(st.memory_used_bytes <= st.memory_budget_bytes);
    EXPECT_TRUE(!small_lru.ContainsChunk({0, 0, 0})); // Oldest evicted
    EXPECT_TRUE(small_lru.ContainsChunk({4, 0, 0}));  // Newest retained
    std::printf("  PASS: chunks=%zu, used=%llu B / %llu B, evictions=%llu\n",
                st.chunk_count,
                static_cast<unsigned long long>(st.memory_used_bytes),
                static_cast<unsigned long long>(st.memory_budget_bytes),
                static_cast<unsigned long long>(st.eviction_count));
}

void TestSweptBladeTipCollision32kHz() {
    std::printf("[TEST] 2. 32 kHz swept blade-tip arc collision vs wall mesh (__mmask16 truncation)...\n");

    fpv::world::JoltWorldCache world(fpv::world::kDefaultLruBudgetBytes, 2048u);
    fpv::world::ChunkGeometryDesc wall_chunk{};
    wall_chunk.chunk_coord = {0, 0, 0};
    // Concrete wall whose -X face is at exact x = 1.000 m
    wall_chunk.triangles = MakeClosedBoxMesh({1.0f, -3.0f, -1.0f}, {1.5f, 3.0f, 4.0f},
                                             static_cast<uint8_t>(fpv::gpu::ItuMaterialId::Concrete));
    EXPECT_TRUE(world.InsertOrUpdateChunk(wall_chunk));

    const fpv::SimPresetParams preset = fpv::MakePreset51InchFreestyle();
    fpv::BladeDamageState      damage{};
    damage.resetIntact(preset.rotor_radius_m);

    fpv::world::RotorSweepInput in{};
    fpv::world::JoltWorldCache::PopulateRotorInputFromPreset(preset, in);
    in.dt_s = 1.0 / 32000.0;

    // Front motors M1 (+arm, -arm) & M3 (+arm, +arm) have hub.x = pos.x + 0.080 m.
    // Place drone CoM at x = 0.872 m -> front hubs at x = 0.952 m (0.048 m from wall at x = 1.000 m),
    // while rotor radius R = 0.06477 m -> outer ~26% of front blades sweep straight through wall!
    // Rear hubs M0/M2 sit at x = 0.792 m (0.208 m from wall -> 100% clear!).
    in.pos_prev_world = {0.8718, 0.0, 1.5};
    in.pos_curr_world = {0.8720, 0.0, 1.5};
    in.quat_prev      = fpv::Quatd::Identity();
    in.quat_curr      = fpv::Quatd::Identity();
    in.vel_world      = {2.0, 0.0, 0.0};

    // Spin at 25,000 RPM (~2618 rad/s -> tip speed ~169.6 m/s >> 12 m/s fracture threshold)
    const float omega_mag = 25000.0f * (fpv::kTwoPiF / 60.0f);
    for (int m = 0; m < 4; ++m) {
        in.omega_rad_s[m]  = static_cast<float>(preset.motor_spin_dir[m]) * omega_mag;
        in.psi_prev_rad[m] = 0.0f;
        in.psi_curr_rad[m] = 0.0f;
    }

    // Step 32 kHz for ~1 full revolution (80 steps * 31.25 us = 2.5 ms -> >1 revolution @ 25k RPM)
    uint32_t total_hits = 0u;
    fpv::Vec3f accum_impulse{};
    float      accum_delta_omega_m1 = 0.0f;
    fpv::world::RotorSweepResult last_res{};

    for (int step = 0; step < 80; ++step) {
        for (int m = 0; m < 4; ++m) {
            in.psi_prev_rad[m] = in.psi_curr_rad[m];
            in.psi_curr_rad[m] = in.psi_prev_rad[m] + in.omega_rad_s[m] * static_cast<float>(in.dt_s);
        }
        auto res = world.SweepRotors32kHz(in, damage);
        if (res.any_hit) {
            total_hits += res.hit_count;
            accum_impulse += res.total_impulse_world;
            accum_delta_omega_m1 += res.rotor_delta_omega[1];
            last_res = res;
        }
    }

    EXPECT_TRUE(total_hits >= 6u); // All 3 blades on both front rotors M1 and M3 struck the wall
    EXPECT_TRUE(accum_impulse.x < -0.01f); // Impulse pushes drone away from +X wall (-X direction)
    // M1 spins CW (-1), so braking impulse must be positive (+delta_omega) opposing negative omega
    EXPECT_TRUE(accum_delta_omega_m1 * in.omega_rad_s[1] < 0.0f);

    // Rear rotors M0 and M2 MUST remain completely undamaged (0xFFFF)
    for (int b = 0; b < 3; ++b) {
        EXPECT_TRUE(damage.intact_mask[0][b] == 0xFFFFu);
        EXPECT_TRUE(damage.intact_mask[2][b] == 0xFFFFu);
    }

    // Front rotors M1 and M3 MUST have cleanly truncated contiguous low __mmask16 bits!
    // Expected clearance = 0.048 m, r_hub = 0.00972 m, dr = 0.00344 m -> ~11 intact stations (0x07FF)
    for (int m : {1, 3}) {
        for (int b = 0; b < 3; ++b) {
            const uint16_t mask = damage.intact_mask[m][b];
            EXPECT_TRUE(mask != 0xFFFFu);
            EXPECT_TRUE(mask != 0x0000u);
            // Verify contiguous prefix of 1-bits (outer bits cleanly truncated): mask & (mask + 1) == 0
            EXPECT_TRUE((mask & static_cast<uint16_t>(mask + 1u)) == 0u);
            EXPECT_TRUE(damage.surviving_radius_m[m][b] <= 0.052f);
            EXPECT_TRUE(damage.surviving_radius_m[m][b] >= 0.038f);

            // Verify non-zero plastic root bend induced on surviving inner stations
            bool has_bend = false;
            for (int i = 0; i < 16; ++i) {
                if (std::fabs(damage.delta_theta_bend[m][b][i]) > 0.01f) has_bend = true;
            }
            EXPECT_TRUE(has_bend);
        }
    }

    // Also test single-blade clipping generates non-zero centrifugal imbalance delta(mr) > 0
    fpv::BladeDamageState asym_dmg{};
    asym_dmg.resetIntact(preset.rotor_radius_m);
    // Start M1 blade 0 pointing right toward +X wall, run just 1 step so only blade 0 clips!
    in.psi_prev_rad[1] = -0.05f;
    in.psi_curr_rad[1] = 0.05f;
    in.psi_prev_rad[3] = 2.0f;
    in.psi_curr_rad[3] = 2.0f;
    auto asym_res = world.SweepRotors32kHz(in, asym_dmg);
    EXPECT_TRUE(asym_res.any_hit);
    EXPECT_TRUE(asym_dmg.intact_mask[1][0] < 0xFFFFu);
    EXPECT_TRUE(asym_dmg.intact_mask[1][1] == 0xFFFFu);
    EXPECT_TRUE(asym_res.rotor_imbalance_mr[1] > 1e-6f);

    std::printf("  PASS: hits=%u, M1 mask=0x%04X (surv_R=%.4fm), Jx=%.4f N*s, asym_imbalance=%.3e kg*m\n",
                total_hits, damage.intact_mask[1][0], damage.surviving_radius_m[1][0],
                accum_impulse.x, asym_res.rotor_imbalance_mr[1]);
}

void TestViscoelasticWhoopDuctWallRide() {
    std::printf("[TEST] 3. 32 kHz viscoelastic whoop-duct torus wall-ride CCD (mu_k = 0.18)...\n");

    fpv::world::JoltWorldCache world(fpv::world::kDefaultLruBudgetBytes, 1024u);
    fpv::world::ChunkGeometryDesc wall_chunk{};
    wall_chunk.chunk_coord = {0, 0, 0};
    wall_chunk.triangles   = MakeClosedBoxMesh({1.0f, -5.0f, -1.0f}, {1.5f, 5.0f, 5.0f},
                                               static_cast<uint8_t>(fpv::gpu::ItuMaterialId::Concrete));
    EXPECT_TRUE(world.InsertOrUpdateChunk(wall_chunk));

    const fpv::SimPresetParams whoop = fpv::MakePresetWhoop65mm(false);
    fpv::world::WhoopDuctSweepInput in{};
    fpv::world::JoltWorldCache::PopulateDuctInputFromPreset(whoop, in);
    in.dt_s = 1.0 / 32000.0;

    // Front ducts M1/M3 sit at body x = +0.023 m with outer radius 0.0182 m -> outer edge at CoM.x + 0.0412 m.
    // Place CoM.x = 0.960 m -> duct outer edge at 1.0012 m => 1.2 mm viscoelastic compression into wall at x = 1.0 m!
    // Slide tangentially along +Y at 3.0 m/s (classic tinywhoop wall-ride!).
    in.pos_prev_world = {0.960, 0.0, 1.0};
    in.pos_curr_world = {0.960, 3.0 * in.dt_s, 1.0};
    in.quat_prev      = fpv::Quatd::Identity();
    in.quat_curr      = fpv::Quatd::Identity();
    in.vel_world      = {0.2, 3.0, 0.0}; // Gently pressing into wall while sliding along +Y
    in.omega_body     = {0.0, 0.0, 0.0};

    const auto res = world.SweepWhoopDucts32kHz(in);
    EXPECT_TRUE(res.any_contact);
    EXPECT_TRUE(res.contact_point_count == 2u); // Front-right (M1) and Front-left (M3) ducts touch +X wall
    EXPECT_TRUE((res.active_duct_mask & ((1u << 1u) | (1u << 3u))) == ((1u << 1u) | (1u << 3u)));
    EXPECT_TRUE((res.active_duct_mask & ((1u << 0u) | (1u << 2u))) == 0u); // Rear ducts clear
    EXPECT_NEAR(res.avg_contact_normal.x, -1.0f, 0.05f);
    EXPECT_TRUE(res.max_penetration_m > 0.0005f && res.max_penetration_m < 0.003f);
    EXPECT_TRUE(res.total_normal_impulse_world.x < -1e-6f);
    EXPECT_TRUE(res.total_friction_impulse_world.y < -1e-6f);
    // Exact kinetic wall-ride friction ratio mu_k = 0.18
    EXPECT_NEAR(res.effective_mu_k, 0.18f, 0.005f);

    std::printf("  PASS: ducts=0x%X, pen=%.3f mm, Jn_x=%.6f, Jf_y=%.6f, effective_mu_k=%.4f\n",
                res.active_duct_mask, res.max_penetration_m * 1000.0f,
                res.total_normal_impulse_world.x, res.total_friction_impulse_world.y, res.effective_mu_k);
}

void TestCpuMeshToSdfBrickAndMortonLookup() {
    std::printf("[TEST] 4. Async CPU mesh-to-2,048B SdfMaterialBrick, FP16 SDF & Morton lookup...\n");

    static_assert(sizeof(fpv::gpu::SdfMaterialBrick) == 2048, "SdfMaterialBrick must be 2048 bytes");
    static_assert(alignof(fpv::gpu::SdfMaterialBrick) == 256, "SdfMaterialBrick must be 256-byte aligned");

    fpv::world::SdfCompilerConfig cfg{};
    cfg.voxel_size_m        = 0.125f; // 8 voxels -> 1.0 m^3 per brick
    cfg.narrow_band_voxels  = 3.0f;   // 0.375 m narrow band
    cfg.worker_threads      = 3u;     // Simulate CCD1 Cores 11-13 async worker pool
    cfg.staging_ring_bricks = 1024u;

    fpv::world::SdfBrickCompiler compiler(cfg);

    fpv::world::ChunkGeometryDesc chunk{};
    chunk.chunk_coord = {0, 0, 0};
    // Closed concrete wall slab: x in [2.0, 2.5], y in [-1.0, 1.0], z in [0.0, 2.0]
    chunk.triangles = MakeClosedBoxMesh({2.0f, -1.0f, 0.0f}, {2.5f, 1.0f, 2.0f},
                                        static_cast<uint8_t>(fpv::gpu::ItuMaterialId::Concrete));
    // Adjacent solid metal pillar box: center (4.5, 0.0, 1.0), half-extents (0.5, 0.5, 1.0)
    chunk.boxes.push_back({{4.5f, 0.0f, 1.0f}, {0.5f, 0.5f, 1.0f}, fpv::Quatd::Identity(),
                           static_cast<uint8_t>(fpv::gpu::ItuMaterialId::Metal)});

    const uint64_t job_id = compiler.SubmitChunkAsync(chunk);
    EXPECT_TRUE(job_id >= 1u);
    compiler.WaitAllIdle();

    const auto stats = compiler.GetStats();
    EXPECT_TRUE(stats.jobs_completed == 1u);
    EXPECT_TRUE(stats.active_bricks > 10u);
    EXPECT_TRUE(stats.staging_pending == stats.active_bricks);
    EXPECT_TRUE(stats.staging_dropped == 0u);

    // Drain dirty bricks into a 256-byte-aligned staging buffer for PCIe 5.0 DMA
    std::vector<fpv::gpu::SdfMaterialBrick> dma_buf(stats.staging_pending);
    const uint32_t drained = compiler.DrainDirtyBricksForDma(dma_buf.data(), static_cast<uint32_t>(dma_buf.size()));
    EXPECT_TRUE(drained == stats.active_bricks);
    EXPECT_TRUE(compiler.GetStats().staging_pending == 0u);

    // Build Morton-sorted open-addressing hash table
    const fpv::world::MortonBrickHashTable table = compiler.BuildHashTableSnapshot();
    EXPECT_TRUE(table.BrickCount() == stats.active_bricks);
    EXPECT_TRUE(table.HashCapacity() >= table.BrickCount() * 2u);

    // Verify monotonic Morton Z-order sorting & 100% O(1) brick lookup
    const auto& bricks = table.Bricks();
    for (size_t i = 0; i < bricks.size(); ++i) {
        if (i > 0) {
            EXPECT_TRUE(bricks[i - 1].morton_key <= bricks[i].morton_key);
        }
        const auto& c = bricks[i].world_brick_coord;
        EXPECT_TRUE(table.LookupBrickIndex(c.x, c.y, c.z) == static_cast<uint32_t>(i));
    }
    EXPECT_TRUE(table.LookupBrick(99, 99, 99) == nullptr);

    // Exact signed distance & NanoVDB Mask<3> solid_mask checks on concrete triangle-mesh wall [2.0..2.5]
    float   sdf_in = 0.0f, sdf_out_l = 0.0f, sdf_out_r = 0.0f, sdf_metal = 0.0f;
    uint8_t mat_in = 0u, mat_out_l = 0u, mat_out_r = 0u, mat_metal = 0u;
    bool    sol_in = false, sol_out_l = true, sol_out_r = true, sol_metal = false;

    // 1. Interior of concrete slab [2.0..2.5]:
    //    - Off-cusp trilinear point (2.125, 0.0, 1.0) is linear across bracketing voxels -> exact -0.125 m!
    //    - Exact voxel center (2.1875, 0.0625, 1.0625) -> exact -0.1875 m!
    float sdf_vox_in = 0.0f;
    EXPECT_TRUE(table.SampleTrilinearSdf({2.125f, 0.0f, 1.0f}, sdf_in, mat_in));
    EXPECT_NEAR(sdf_in, -0.125f, 0.002f);
    EXPECT_TRUE(table.SampleVoxel({2.1875f, 0.0625f, 1.0625f}, sdf_vox_in, mat_in, sol_in));
    EXPECT_NEAR(sdf_vox_in, -0.1875f, 0.001f);
    EXPECT_TRUE(sol_in);
    EXPECT_TRUE(mat_in == static_cast<uint8_t>(fpv::gpu::ItuMaterialId::Concrete));

    // Verify exact NanoVDB Mask<3> bit offset manually on brick (2, 0, 1) at local (1, 0, 0) -> (2.1875, 0.0625, 1.0625)
    const auto* wall_brick = table.LookupBrick(2, 0, 1);
    EXPECT_TRUE(wall_brick != nullptr);
    if (wall_brick != nullptr) {
        const uint32_t nanovdb_off = ((1u & 7u) << 6) | ((0u & 7u) << 3) | (0u & 7u);
        const bool     bit_set     = ((wall_brick->solid_mask[nanovdb_off >> 6] >> (nanovdb_off & 63u)) & 1ULL) != 0ULL;
        EXPECT_TRUE(bit_set);
    }

    // 2. Exterior left of concrete wall at x = 1.75 m (0.25 m outside x = 2.0 face)
    EXPECT_TRUE(table.SampleTrilinearSdf({1.75f, 0.0f, 1.0f}, sdf_out_l, mat_out_l));
    EXPECT_NEAR(sdf_out_l, +0.25f, 0.002f);
    float sdf_tmp = 0.0f;
    uint8_t mat_tmp = 0u;
    EXPECT_TRUE(table.SampleVoxel({1.8125f, 0.0625f, 1.0625f}, sdf_tmp, mat_tmp, sol_out_l));
    EXPECT_NEAR(sdf_tmp, +0.1875f, 0.001f);
    EXPECT_TRUE(!sol_out_l);

    // 3. Exterior right of concrete wall at x = 2.75 m (0.25 m outside x = 2.5 face)
    EXPECT_TRUE(table.SampleTrilinearSdf({2.75f, 0.0f, 1.0f}, sdf_out_r, mat_out_r));
    EXPECT_NEAR(sdf_out_r, +0.25f, 0.002f);
    EXPECT_TRUE(table.SampleVoxel({2.6875f, 0.0625f, 1.0625f}, sdf_tmp, mat_tmp, sol_out_r));
    EXPECT_NEAR(sdf_tmp, +0.1875f, 0.001f);
    EXPECT_TRUE(!sol_out_r);

    // 4. Interior of metal pillar box [4.0..5.0] x [-0.5..0.5] x [0.0..2.0]:
    //    - Off-cusp point (4.25, 0.0, 1.0) -> exact -0.25 m
    //    - Voxel center (4.4375, 0.0625, 1.0625) -> exact -0.4375 m
    EXPECT_TRUE(table.SampleTrilinearSdf({4.25f, 0.0f, 1.0f}, sdf_metal, mat_metal));
    EXPECT_NEAR(sdf_metal, -0.25f, 0.002f);
    EXPECT_TRUE(table.SampleVoxel({4.4375f, 0.0625f, 1.0625f}, sdf_tmp, mat_metal, sol_metal));
    EXPECT_NEAR(sdf_tmp, -0.4375f, 0.001f);
    EXPECT_TRUE(sol_metal);
    EXPECT_TRUE(mat_metal == static_cast<uint8_t>(fpv::gpu::ItuMaterialId::Metal));

    std::printf("  PASS: compiled %zu 2KB bricks (hash_cap=%u), sdf_in=%.4fm, sdf_outL=%.4fm, sdf_metal=%.4fm\n",
                table.BrickCount(), table.HashCapacity(), sdf_in, sdf_out_l, sdf_metal);
}

void TestMultiRateBmi270AndIcm42688pZeroDrift() {
    std::printf("[TEST] 5. 3.2 kHz BMI270 alternating 312/313 us (zero drift / 64,000 ticks) & 8 kHz ICM-42688-P...\n");

    // Verify SimITL 8 kHz patch text changes TASK_GYROPID_DESIRED_PERIOD 250 -> 125
    const std::string patch_txt = fpv::hil::SimitlAdapter::GetSimitl8kHzPatchText();
    EXPECT_TRUE(patch_txt.find("-#define TASK_GYROPID_DESIRED_PERIOD     250") != std::string::npos);
    EXPECT_TRUE(patch_txt.find("+#define TASK_GYROPID_DESIRED_PERIOD     125") != std::string::npos);

    // A. BMI270 3.2 kHz over 64,000 BMI270 scheduler ticks (= 1,280,000 64 kHz sub-steps = EXACT 20,000,000 us)
    {
        std::vector<uint8_t> bbl_mem(4u * 1024u * 1024u, 0u);
        FpvBlackboxRing      bbl{};
        FpvBlackboxRingInit(&bbl, bbl_mem.data(), bbl_mem.size());

        fpv::hil::SimitlAdapter adapter;
        const FpvFirmwareVTable* vt = adapter.BindAndGetVTable();
        vt->init("whoop_bmi270.bin", FPV_IMU_BMI270_3P2KHZ, &bbl);

        FpvMultiRateScheduler sched{};
        FpvSchedulerInit(&sched, vt, FPV_IMU_BMI270_3P2KHZ, 500u, 0);

        FpvCrsfPacket tx{};
        for (int i = 0; i < 16; ++i) tx.ch_11bit[i] = FPV_CRSF_CHANNEL_MID;
        tx.ch_11bit[2] = 1200u; // ~63% throttle
        tx.ch_11bit[4] = 1811u; // AUX1 armed
        tx.lq_percent  = 100u;
        tx.rf_mode     = 9u;

        const float gyro[3] = {5.0f, -3.0f, 1.0f};
        const float acc[3]  = {0.0f, 0.0f, 1.0f};
        const float erpm[4] = {140000.0f, 140000.0f, 140000.0f, 140000.0f};
        float       motors[4]{};

        constexpr uint64_t kBmiTicks = 64000ULL;
        constexpr uint64_t kSteps64k = kBmiTicks * 20ULL; // 1,280,000 sub-steps = 20,000,000 us exact
        for (uint64_t step = 0ULL; step < kSteps64k; ++step) {
            StepMultiRateSitl64kHz(&sched, gyro, acc, 4.05f, 4.20f, 9.5f, erpm, &tx, 0, true, motors);
        }

        const auto& st = adapter.GetStats();
        EXPECT_TRUE(st.tick_count == kBmiTicks);
        EXPECT_TRUE(st.total_clock_us == 20000000ULL); // EXACT ZERO DRIFT over 64,000 BMI270 ticks!
        EXPECT_TRUE(sched.reported_time_us == 20000000ULL);
        EXPECT_TRUE(sched.sim_time_ns == 20000000000ULL);
        EXPECT_TRUE(st.delta_312_count == 32000ULL);
        EXPECT_TRUE(st.delta_313_count == 32000ULL);
        EXPECT_TRUE(st.other_delta_count == 0ULL);
        EXPECT_TRUE(st.min_delta_us == 312ULL);
        EXPECT_TRUE(st.max_delta_us == 313ULL);
        EXPECT_TRUE(st.armed);
        EXPECT_TRUE(motors[0] > 0.1f && motors[0] <= 1.0f);
        EXPECT_TRUE(FpvBlackboxAvailableBytes(&bbl) > 1024ULL);

        // Read back Blackbox header from lock-free ring
        char hdr[128]{};
        const uint32_t nread = FpvBlackboxReadBytes(&bbl, reinterpret_cast<uint8_t*>(hdr), 64u);
        EXPECT_TRUE(nread == 64u);
        EXPECT_TRUE(std::strncmp(hdr, "H Product:Blackbox", 18) == 0);

        std::printf("  PASS (BMI270 3.2kHz): ticks=%llu, clock=%llu us (0 drift), 312us=%llu, 313us=%llu, bbl=%llu B\n",
                    static_cast<unsigned long long>(st.tick_count),
                    static_cast<unsigned long long>(st.total_clock_us),
                    static_cast<unsigned long long>(st.delta_312_count),
                    static_cast<unsigned long long>(st.delta_313_count),
                    static_cast<unsigned long long>(st.bbl_bytes_written));
    }

    // B. ICM-42688-P 8.0 kHz over 64,000 sub-steps (= 8,000 ticks = EXACT 1,000,000 us)
    {
        fpv::hil::SimitlAdapter adapter;
        const FpvFirmwareVTable* vt = adapter.BindAndGetVTable();
        vt->init("5in_icm42688p.bin", FPV_IMU_ICM42688P_8KHZ, nullptr);

        FpvMultiRateScheduler sched{};
        FpvSchedulerInit(&sched, vt, FPV_IMU_ICM42688P_8KHZ, 500u, 0);

        FpvImuFrontend imu_fe{};
        FpvImuFrontendInit(&imu_fe, FPV_IMU_ICM42688P_8KHZ, 180.0f, 0.22f, 42ULL);

        FpvCrsfPacket tx{};
        for (int i = 0; i < 16; ++i) tx.ch_11bit[i] = FPV_CRSF_CHANNEL_MID;
        tx.ch_11bit[2] = 1100u;
        tx.ch_11bit[4] = 1811u;

        const float raw_gyro[3] = {10.0f, 0.0f, 0.0f};
        const float raw_acc[3]  = {0.0f, 0.0f, 1.0f};
        const float erpm[4]     = {150000.0f, 150000.0f, 150000.0f, 150000.0f};
        float       aaf_g[3]{}, aaf_a[3]{}, motors[4]{};

        for (uint64_t step = 0ULL; step < 64000ULL; ++step) {
            FpvImuFrontendStep64kHz(&imu_fe, raw_gyro, raw_acc, aaf_g, aaf_a);
            StepMultiRateSitl64kHz(&sched, aaf_g, aaf_a, 22.8f, 23.4f, 24.0f, erpm, &tx, 0, true, motors);
        }

        const auto& st = adapter.GetStats();
        EXPECT_TRUE(st.tick_count == 8000ULL);
        EXPECT_TRUE(st.total_clock_us == 1000000ULL);
        EXPECT_TRUE(st.delta_125_count == 8000ULL);
        EXPECT_TRUE(st.other_delta_count == 0ULL);
        // After 1 second of constant 10 dps input through unity-DC grommet + Butterworth AAF, gyro ~ 10 dps
        EXPECT_NEAR(aaf_g[0], 10.0f, 1.5f);

        std::printf("  PASS (ICM-42688-P 8kHz): ticks=%llu, clock=%llu us, 125us=%llu, aaf_g0=%.2f dps\n",
                    static_cast<unsigned long long>(st.tick_count),
                    static_cast<unsigned long long>(st.total_clock_us),
                    static_cast<unsigned long long>(st.delta_125_count),
                    aaf_g[0]);
    }
}

void TestAsyncElrs250And500HzJitterAndPacketLoss() {
    std::printf("[TEST] 6. Async 250 Hz & 500 Hz ExpressLRS jitter, crystal drift & packet-drop gating...\n");

    const float gyro[3] = {0.0f, 0.0f, 0.0f};
    const float acc[3]  = {0.0f, 0.0f, 1.0f};
    const float erpm[4] = {120000.0f, 120000.0f, 120000.0f, 120000.0f};

    FpvCrsfPacket tx{};
    for (int i = 0; i < 16; ++i) tx.ch_11bit[i] = FPV_CRSF_CHANNEL_MID;
    tx.ch_11bit[2] = 1300u;
    tx.ch_11bit[4] = 1811u; // Armed

    // A. 250 Hz ELRS over 2.0 s (128,000 steps) with +20 ppm drift, 25 us Gaussian jitter, 10% packet loss
    {
        fpv::hil::SimitlAdapter adapter;
        const FpvFirmwareVTable* vt = adapter.BindAndGetVTable();
        vt->init(nullptr, FPV_IMU_ICM42688P_8KHZ, nullptr);

        FpvMultiRateScheduler sched{};
        FpvSchedulerInit(&sched, vt, FPV_IMU_ICM42688P_8KHZ, 250u, +20000);
        FpvElrsLinkModel link{};
        FpvElrsLinkInit(&link, 250u, +20000, 25000u, 0.10f, 0xCAFEBABE1234ULL);

        float motors[4]{};
        for (uint64_t step = 0ULL; step < 128000ULL; ++step) {
            FpvSchedulerStep64kHz(&sched, &link, gyro, acc, 22.8f, 23.4f, 18.0f, erpm, &tx, false, motors);
        }

        const auto& st = adapter.GetStats();
        EXPECT_TRUE(link.total_slots >= 495ULL && link.total_slots <= 505ULL);
        EXPECT_TRUE(st.crsf_frames_received == link.delivered_packets);
        EXPECT_TRUE(st.crsf_frames_dropped == link.dropped_packets);
        EXPECT_TRUE(link.dropped_packets >= 25ULL && link.dropped_packets <= 85ULL); // ~10% of 500
        EXPECT_TRUE(link.max_interval_ns > link.min_interval_ns + 40000ULL);        // Genuine jitter spread
        const uint8_t lq = FpvElrsGetLinkQualityPercent(&link);
        EXPECT_TRUE(lq >= 75u && lq <= 98u);

        std::printf("  PASS (ELRS 250Hz): slots=%llu, rx=%llu, drop=%llu, LQ=%u%%, dt=[%.3f..%.3f] ms\n",
                    static_cast<unsigned long long>(link.total_slots),
                    static_cast<unsigned long long>(link.delivered_packets),
                    static_cast<unsigned long long>(link.dropped_packets),
                    lq,
                    static_cast<double>(link.min_interval_ns) * 1e-6,
                    static_cast<double>(link.max_interval_ns) * 1e-6);
    }

    // B. 500 Hz ELRS: 1.0 s clean link followed by 0.25 s total RF blackout -> deterministic failsafe cutoff
    {
        fpv::hil::SimitlAdapter adapter;
        const FpvFirmwareVTable* vt = adapter.BindAndGetVTable();
        vt->init(nullptr, FPV_IMU_ICM42688P_8KHZ, nullptr);

        FpvMultiRateScheduler sched{};
        FpvSchedulerInit(&sched, vt, FPV_IMU_ICM42688P_8KHZ, 500u, -15000);
        FpvElrsLinkModel link{};
        FpvElrsLinkInit(&link, 500u, -15000, 15000u, 0.0f, 0xDEADBEEF5678ULL);

        float motors[4]{};
        for (uint64_t step = 0ULL; step < 64000ULL; ++step) {
            FpvSchedulerStep64kHz(&sched, &link, gyro, acc, 22.8f, 23.4f, 18.0f, erpm, &tx, false, motors);
        }
        EXPECT_TRUE(link.delivered_packets >= 498ULL && link.delivered_packets <= 502ULL);
        EXPECT_TRUE(adapter.GetStats().armed);
        EXPECT_TRUE(!adapter.GetStats().failsafe_active);
        EXPECT_TRUE(motors[0] > 0.2f);

        // Force 0.25 s RF blackout (125 dropped frames > 50 failsafe threshold)
        for (uint64_t step = 0ULL; step < 16000ULL; ++step) {
            FpvSchedulerStep64kHz(&sched, &link, gyro, acc, 22.8f, 23.4f, 18.0f, erpm, &tx, true, motors);
        }
        EXPECT_TRUE(adapter.GetStats().failsafe_active);
        EXPECT_TRUE(!adapter.GetStats().armed);
        EXPECT_TRUE(FpvElrsGetLinkQualityPercent(&link) == 0u);
        for (int m = 0; m < 4; ++m) {
            EXPECT_NEAR(motors[m], 0.0f, 1e-6f);
        }

        std::printf("  PASS (ELRS 500Hz + failsafe): rx=%llu, drop=%llu, failsafe=%d, motor0=%.2f\n",
                    static_cast<unsigned long long>(link.delivered_packets),
                    static_cast<unsigned long long>(link.dropped_packets),
                    adapter.GetStats().failsafe_active ? 1 : 0,
                    motors[0]);
    }
}

void TestRadioHidCalibrationAndCrsfQuantization() {
    std::printf("[TEST] 7. RadioHidInput 16-ch EdgeTX HID parsing, calibration, deadband & 11-bit CRSF...\n");

    EXPECT_TRUE(fpv::hil::IsKnownFpvRadioVidPid(0x1209u, 0x4F54u)); // EdgeTX / OpenTX
    EXPECT_TRUE(fpv::hil::NormalizedToCrsf11Bit(-1.0f) == 172u);
    EXPECT_TRUE(fpv::hil::NormalizedToCrsf11Bit(0.0f) == 992u);
    EXPECT_TRUE(fpv::hil::NormalizedToCrsf11Bit(1.0f) == 1811u);

    fpv::hil::RadioHidInput radio;
    fpv::hil::ChannelCalibration cal_roll{};
    cal_roll.raw_min    = 0.0f;
    cal_roll.raw_center = 1024.0f;
    cal_roll.raw_max    = 2047.0f;
    cal_roll.deadband   = 0.05f;
    radio.SetChannelCalibration(0u, cal_roll);

    // Construct a 32-byte 16-channel EdgeTX report:
    // ch0 (roll) = 1050 (~0.025 -> inside 0.05 deadband -> must snap to 0.0 -> CRSF 992!)
    // ch1 (pitch) = 2047 (+1.0 -> CRSF 1811)
    // ch2 (throttle) = 0 (-1.0 -> CRSF 172)
    // ch4..15 (AUX1..12) = alternating 2047 / 0
    uint8_t report[32]{};
    auto put_u16 = [&](int ch, uint16_t val) {
        report[ch * 2]     = static_cast<uint8_t>(val & 0xFFu);
        report[ch * 2 + 1] = static_cast<uint8_t>((val >> 8u) & 0xFFu);
    };
    put_u16(0, 1050u);
    put_u16(1, 2047u);
    put_u16(2, 0u);
    put_u16(3, 1024u);
    for (int ch = 4; ch < 16; ++ch) {
        put_u16(ch, ((ch & 1) == 0) ? 2047u : 0u);
    }

    EXPECT_TRUE(radio.InjectRawHidReport(report, sizeof(report), 123456ULL));
    const auto snap = radio.ReadSnapshot();
    EXPECT_TRUE(snap.connected);
    EXPECT_NEAR(snap.normalized[0], 0.0f, 1e-6f);
    EXPECT_TRUE(snap.crsf_11bit[0] == 992u);
    EXPECT_NEAR(snap.normalized[1], 1.0f, 1e-5f);
    EXPECT_TRUE(snap.crsf_11bit[1] == 1811u);
    EXPECT_NEAR(snap.normalized[2], -1.0f, 1e-5f);
    EXPECT_TRUE(snap.crsf_11bit[2] == 172u);

    FpvCrsfPacket pkt{};
    radio.FillCrsfPacket(&pkt, 99u, 9u, -52, 9, 250u);
    EXPECT_TRUE(pkt.ch_11bit[0] == 992u);
    EXPECT_TRUE(pkt.ch_11bit[1] == 1811u);
    EXPECT_TRUE(pkt.ch_11bit[4] == 1811u);
    EXPECT_TRUE(pkt.ch_11bit[5] == 172u);
    EXPECT_TRUE(pkt.ch_11bit[14] == 1811u);
    EXPECT_TRUE(pkt.ch_11bit[15] == 172u);
    EXPECT_TRUE(pkt.tx_power_mw == 250u);

    std::printf("  PASS: ch0=%u (deadband=0), ch1=%u, ch2=%u, ch14=%u, ch15=%u\n",
                pkt.ch_11bit[0], pkt.ch_11bit[1], pkt.ch_11bit[2], pkt.ch_11bit[14], pkt.ch_11bit[15]);
}

void TestQuicksilverSitlShimAll12AuxAndBlackbox() {
    std::printf("[TEST] 8. Portable C11 Quicksilver SITL shim (all 12 AUX channels + FpvBlackboxRing)...\n");

    std::vector<uint8_t> bbl_mem(262144u, 0u);
    FpvBlackboxRing      bbl{};
    FpvBlackboxRingInit(&bbl, bbl_mem.data(), bbl_mem.size());

    const FpvFirmwareVTable* qs_vt = FpvGetQuicksilverVTable();
    EXPECT_TRUE(qs_vt != nullptr);
    qs_vt->init(nullptr, FPV_IMU_ICM42688P_8KHZ, &bbl);

    FpvMultiRateScheduler sched{};
    FpvSchedulerInit(&sched, qs_vt, FPV_IMU_ICM42688P_8KHZ, 500u, 0);

    // Enable AUX pattern covering ALL 12 AUX channels (0..11) including AUX 4..11!
    FpvCrsfPacket pkt{};
    pkt.ch_11bit[0] = 992u;
    pkt.ch_11bit[1] = 992u;
    pkt.ch_11bit[2] = 1250u; // throttle
    pkt.ch_11bit[3] = 992u;
    const uint8_t expected_aux[12] = {1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1};
    for (int a = 0; a < 12; ++a) {
        pkt.ch_11bit[4 + a] = expected_aux[a] ? 1811u : 172u;
    }

    const float gyro[3] = {0.0f, 0.0f, 0.0f};
    const float acc[3]  = {0.0f, 0.0f, 1.0f};
    const float erpm[4] = {100000.0f, 100000.0f, 100000.0f, 100000.0f};
    float       motors[4]{};

    // Run 800 steps of 64 kHz (= 100 ticks of 8 kHz = 12,500 us exact -> 6 CRSF frames @ 500 Hz)
    for (int step = 0; step < 800; ++step) {
        StepMultiRateSitl64kHz(&sched, gyro, acc, 4.10f, 4.25f, 8.0f, erpm, &pkt, 0, true, motors);
    }

    const FpvQuicksilverState* st = FpvQuicksilverGetState();
    EXPECT_TRUE(st != nullptr);
    EXPECT_TRUE(st->armed);
    EXPECT_TRUE(st->sim_time_us == 12500ULL);
    EXPECT_TRUE(FpvQuicksilverTimeCycles() == 6250000u); // 12,500,000 ns / 2 ns = 6,250,000 cycles exact
    for (int a = 0; a < 12; ++a) {
        EXPECT_TRUE(st->aux[a] == expected_aux[a]);
    }
    EXPECT_TRUE(motors[0] > 0.1f && motors[3] > 0.1f);
    EXPECT_TRUE(FpvBlackboxAvailableBytes(&bbl) > 256ULL);

    char hdr[64]{};
    FpvBlackboxReadBytes(&bbl, reinterpret_cast<uint8_t*>(hdr), 32u);
    EXPECT_TRUE(std::strncmp(hdr, "H Product:QUICKSILVER", 21) == 0);

    std::printf("  PASS: time_cycles=%u, aux[4..11] mapped, bbl=%llu B, motor0=%.3f\n",
                FpvQuicksilverTimeCycles(),
                static_cast<unsigned long long>(st->bbl_bytes_written),
                motors[0]);
}

} // namespace

int main() {
    TestJoltLruChunkCacheAndShapes();
    TestSweptBladeTipCollision32kHz();
    TestViscoelasticWhoopDuctWallRide();
    TestCpuMeshToSdfBrickAndMortonLookup();
    TestMultiRateBmi270AndIcm42688pZeroDrift();
    TestAsyncElrs250And500HzJitterAndPacketLoss();
    TestRadioHidCalibrationAndCrsfQuantization();
    TestQuicksilverSitlShimAll12AuxAndBlackbox();

    if (g_failures == 0) {
        std::printf("\n=== ALL 8 WORLD & FIRMWARE HIL TESTS PASSED (0 failures) ===\n");
        return 0;
    }
    std::fprintf(stderr, "\n=== FAILED: %d assertion(s) failed ===\n", g_failures);
    return 1;
}
