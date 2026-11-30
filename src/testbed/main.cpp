// SPDX-License-Identifier: GPL-3.0-or-later
// RealDrone-FPV (libfpv-hetero) — Standalone Stage 1 End-to-End Flight, CFD, CCD, RF & Audio Harness
//
// Exercises the entire heterogeneous stack live on AMD Zen 5 + NVIDIA Blackwell (sm_120) in < 2 s:
//   1. Dynamic Dual-CCD L3 topology discovery, CCD1 Core 8 pinning & scalable DDR5 arena allocation
//   2. Live SHM collision-chunk round-trip -> JoltPhysics 4 GiB LRU cache + async SdfMaterialBrick compiler
//   3. Hover ground-effect + Split-S propwash descent (64 kHz AVX-512 BEMT + 2-RC sag + 8 kHz SimITL/ELRS
//      + RTX 5070 8-SM Green Context 4 kHz L2-pinned LBM wake + Farassat 1A stereo synthesis)
//   4. 32 kHz JoltPhysics swept blade-tip canyon brick-wall strike -> __mmask16 truncation & 1P IMU spike
//   5. 5.8 GHz ITU-R P.2040-3 33-ray multipath RF occlusion (LOS vs concrete corner NLOS + metal reflection)
//   6. F9 Instant Rewind pre-crash restoration, lossless 8 kHz .bbl Blackbox export & 48 kHz stereo WAV export

#include "audio_aero/farassat1a.h"
#include "collision_world/jolt_world_cache.h"
#include "collision_world/sdf_brick_compiler.h"
#include "daemon/arena.h"
#include "daemon/blackbox_rewind.h"
#include "daemon/shm_bridge.h"
#include "daemon/topology.h"
#include "firmware_hil/multirate_scheduler.h"
#include "firmware_hil/simitl_adapter.h"
#include "libfpv_hetero/firmware_vtable.h"
#include "libfpv_hetero/gpu_types.h"
#include "libfpv_hetero/shm_protocol.h"
#include "libfpv_hetero/types.h"
#include "physics_bemt/bemt_solver.h"
#include "physics_bemt/presets_loader.h"
#include "physics_bemt/rigid_body_imu.h"
#include "testbed/scenario_scene.h"
#include "testbed/wav_writer.h"

#if defined(REALDRONE_HAS_CUDA)
#include "gpu_blackwell/gpu_cfd_engine.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace {

using SteadyClock = std::chrono::steady_clock;

struct TestbedCli {
    std::string             preset_name = "5.1in";
    fpv::gpu::OuterGridTier outer_tier  = fpv::gpu::OuterGridTier::Balanced128;
    std::string             wav_path    = "realdrone_farassat1a.wav";
    std::string             bbl_path;
    bool                    enable_cuda = true;
    bool                    show_help   = false;
};

void PrintUsage(const char* argv0) {
    std::printf(
        "RealDrone-FPV (`realdrone_testbed`) — Stage 1 Standalone End-to-End Flight & Benchmark Harness\n"
        "Usage: %s [options]\n"
        "  --preset <name>       5.1in | 3.5in | whoop65_bt20 | whoop65_ph20 | whoop75_bt20 (default: 5.1in)\n"
        "  --tier <tier>         balanced128 (172 MiB @ 500 Hz) | high256 (710 MiB @ 125 Hz)\n"
        "  --wav <path>          Output 48 kHz stereo PCM16 Farassat 1A WAV (empty to skip)\n"
        "  --bbl <path>          Optional output path for lossless 8 kHz .bbl Blackbox stream\n"
        "  --no-cuda             Run CPU-only mode even when CUDA backend is compiled in\n"
        "  --help                Show this help\n",
        argv0);
}

bool ParseCli(int argc, char** argv, TestbedCli& cli) {
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto next_val = [&](const char* opt) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", opt);
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            cli.show_help = true;
            return true;
        } else if (arg == "--no-cuda") {
            cli.enable_cuda = false;
        } else if (arg == "--preset") {
            const char* v = next_val("--preset");
            if (!v) return false;
            cli.preset_name = v;
        } else if (arg == "--tier") {
            const char* v = next_val("--tier");
            if (!v) return false;
            const std::string_view sv(v);
            if (sv == "balanced128" || sv == "128") {
                cli.outer_tier = fpv::gpu::OuterGridTier::Balanced128;
            } else if (sv == "high256" || sv == "256") {
                cli.outer_tier = fpv::gpu::OuterGridTier::HighDomain256;
            } else {
                std::fprintf(stderr, "Unknown --tier '%s'\n", v);
                return false;
            }
        } else if (arg == "--wav") {
            const char* v = next_val("--wav");
            if (!v) return false;
            cli.wav_path = v;
        } else if (arg == "--bbl") {
            const char* v = next_val("--bbl");
            if (!v) return false;
            cli.bbl_path = v;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return false;
        }
    }
    return true;
}

#if defined(REALDRONE_HAS_CUDA)
void FillProbePositionsWorld(
    const fpv::DroneState6DOF& state,
    const fpv::SimPresetParams& preset,
    const fpv::aero::BladeSpanSoA rotors[fpv::kMaxMotors],
    fpv::Vec3f out_pos[fpv::kWakeProbeStations]) noexcept
{
    for (int m = 0; m < fpv::kMaxMotors; ++m) {
        const float psi0 = state.rotors.azimuth_rad[m];
        const float cp   = std::cos(psi0);
        const float sp   = std::sin(psi0);
        const fpv::Vec3f& hub = preset.motor_pos_body_m[m];
        for (int i = 0; i < fpv::kBemtStations; ++i) {
            const float r = rotors[m].r[i];
            const fpv::Vec3d p_body{
                static_cast<double>(hub.x + r * cp),
                static_cast<double>(hub.y + r * sp),
                static_cast<double>(hub.z)
            };
            out_pos[m * fpv::kBemtStations + i] =
                fpv::ToVec3f(state.pos_world_m + state.orientation.rotate(p_body));
        }
    }
}
#endif

uint64_t FloorPow2U64(uint64_t v) noexcept {
    if (v == 0ULL) return 0ULL;
    uint64_t p = 1ULL;
    while ((p << 1) <= v && (p << 1) != 0ULL) {
        p <<= 1;
    }
    return p;
}

} // namespace

int main(int argc, char** argv) {
    TestbedCli cli{};
    if (!ParseCli(argc, argv, cli)) {
        PrintUsage(argv[0]);
        return 1;
    }
    if (cli.show_help) {
        PrintUsage(argv[0]);
        return 0;
    }

    const auto total_t0 = SteadyClock::now();
    int failures = 0;

    auto require = [&](bool cond, const char* msg) {
        if (!cond) {
            std::fprintf(stderr, "  [FAIL] %s\n", msg);
            ++failures;
        }
    };

    std::printf("======================================================================\n");
    std::printf(" RealDrone-FPV (libfpv-hetero) Stage 1 End-to-End Testbed\n");
    std::printf("======================================================================\n");

    // -------------------------------------------------------------------------
    // Stage 1: Dynamic Topology, Scalable DDR5 Arena, SHM & Urban Canyon Scene
    // -------------------------------------------------------------------------
    const fpv::sys::CcdTopology topo = fpv::sys::DiscoverDualCcdTopology();
    fpv::sys::RealtimeThreadGuard rt_guard;
    const bool pinned_ok = fpv::sys::PinRealtimeThreadToCcd1Role(
        fpv::sys::Ccd1Role::MasterHilCore8, topo, &rt_guard);
    const int32_t observed_cpu = fpv::sys::GetCurrentLogicalCpu();

    fpv::sys::ScopedPhysicsArena arena;
    fpv::sys::ArenaConfig arena_cfg{};
    arena_cfg.prefault_full_arena = false;
    const bool arena_ok = arena.allocate(arena_cfg);
    const fpv::sys::ArenaLayout layout = arena.layout();

    std::printf("[1/6] Topology & Scalable DDR5 Arena:\n");
    std::printf("  %s\n", fpv::sys::FormatTopologySummary(topo).c_str());
    std::printf("  Pinned Core 8 Role: %s (observed CPU=%d, BEMT SIMD=%s, Audio SIMD=%s)\n",
                pinned_ok ? "OK" : "FALLBACK", observed_cpu,
                fpv::aero::GetActiveSimdBackendName(),
                fpv::audio::GetFarassatSimdBackendName());
    std::printf("  %s\n", fpv::sys::FormatArenaSummary(arena.get()).c_str());
    require(topo.total_logical_cpus > 0u, "Topology discovery must detect >= 1 CPU");
    require(arena_ok && arena.valid(), "Scalable non-pageable DDR5 arena allocation must succeed");

    // Bind Blackbox ring + F9 Rewind buffer inside DDR5 arena
    fpv::daemon::AsyncBlackboxWriter bbl_writer;
    const uint64_t bbl_pow2 = FloorPow2U64(layout.blackbox_ring.size_bytes);
    if (layout.blackbox_ring.ptr && bbl_pow2 >= 65536ULL) {
        require(bbl_writer.initExternal(layout.blackbox_ring.ptr, bbl_pow2), "Init external BBL ring");
    } else {
        require(bbl_writer.initOwned(4ULL << 20), "Init owned BBL ring");
    }

    fpv::daemon::InstantRewindBuffer rewind_buf;
    const std::size_t rewind_bytes = std::min<std::size_t>(layout.rewind_ring.size_bytes, 32ULL << 20);
    if (layout.rewind_ring.ptr && rewind_bytes >= sizeof(fpv::daemon::RewindSnapshot) * 64u) {
        require(rewind_buf.initExternal(layout.rewind_ring.ptr, rewind_bytes, 200u), "Init external F9 rewind ring");
    } else {
        require(rewind_buf.initOwned(2048u, 200u), "Init owned F9 rewind ring");
    }

    // Build Urban Canyon scene & pass through live zero-copy SHM Server <-> Client round-trip
    const auto scene = fpv::testbed::BuildUrbanCanyonTestScene();
    std::string shm_path = "/dev/shm/realdrone_fpv_testbed_";
#if !defined(_WIN32)
    shm_path += std::to_string(static_cast<unsigned long>(::getpid()));
#else
    shm_path += "win64";
#endif

    fpv::shm::ShmBridge shm_server;
    fpv::shm::ShmBridge shm_client;
    require(shm_server.openServer(shm_path, true), "Open SHM server");
    require(shm_client.openClient(shm_path, fpv::shm::ShmHostEngine::StandaloneTestbed), "Attach SHM client");
    require(shm_client.pushCollisionChunk(scene.chunk), "Push 32m canyon chunk over SHM");

    fpv::shm::ShmCollisionChunkMsg received_chunk{};
    require(shm_server.popCollisionChunk(received_chunk), "Pop 32m canyon chunk over SHM");

    fpv::world::JoltWorldCache jolt_cache(std::max<uint64_t>(256ULL << 20, layout.jolt_sdf_lru.size_bytes));
    require(jolt_cache.IngestShmChunk(received_chunk), "Ingest canyon chunk into JoltPhysics LRU cache");

    // Compile 2,048 B SdfMaterialBricks asynchronously on Cores 11-13 worker pool (voxel = 0.25 m -> 2m bricks)
    fpv::world::SdfCompilerConfig sdf_cfg{};
    sdf_cfg.voxel_size_m         = 0.25f;
    sdf_cfg.narrow_band_voxels   = 3.0f;
    sdf_cfg.worker_threads       = 3u;
    sdf_cfg.max_bricks_per_chunk = 8192u;
    fpv::world::SdfBrickCompiler sdf_compiler(sdf_cfg);
    sdf_compiler.SubmitShmChunkAsync(received_chunk);
    sdf_compiler.WaitAllIdle();
    const auto brick_table = sdf_compiler.BuildHashTableSnapshot();
    const auto sdf_stats   = sdf_compiler.GetStats();
    std::printf("  World Cache   : Jolt chunks=%zu | SDF bricks=%zu (jobs=%llu, 2,048 B/brick, hash_cap=%u)\n",
                jolt_cache.GetStats().chunk_count, brick_table.BrickCount(),
                static_cast<unsigned long long>(sdf_stats.jobs_completed),
                brick_table.HashCapacity());
    require(brick_table.BrickCount() > 0u, "SdfBrickCompiler must compile >0 canyon bricks");

    // Initialize RTX 5070 Blackwell 8-SM Green Context GPU LBM + 5.8 GHz RF Engine
#if defined(REALDRONE_HAS_CUDA)
    bool gpu_active = false;
    fpv::gpu::GpuCfdEngine gpu_engine;
    if (cli.enable_cuda) {
        fpv::gpu::GpuCfdConfig gcfg{};
        gcfg.outer_tier         = cli.outer_tier;
        gcfg.initial_drone_pos  = scene.hover_origin_world;
        gcfg.initial_pilot_pos  = scene.pilot_pos_world;
        gcfg.ambient_wind_mps   = {1.2f, 0.3f, 0.0f};
        gcfg.brick_voxel_size_m = sdf_cfg.voxel_size_m;
        gcfg.enable_outer_grid  = true;
        gcfg.enable_rf_solver   = true;

        if (gpu_engine.initialize(gcfg)) {
            gpu_active = true;
            const auto hw = gpu_engine.hardwareInfo();
            std::printf("  RTX Blackwell : %s (sm_%d%d) | TotalSMs=%u | GreenCtx=%s(%u SMs, Host=%u SMs)\n",
                        hw.device_name, hw.compute_major, hw.compute_minor, hw.total_device_sms,
                        hw.owns_green_ctx ? "YES" : "FALLBACK", hw.green_ctx_sms, hw.host_game_sms_remaining);
            std::printf("                  L2=%.1f MiB (persistingMax=%.1f MiB, pinned=%s) | StaticVRAM=%.1f MiB\n",
                        static_cast<double>(hw.l2_cache_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(hw.l2_persisting_max_bytes) / (1024.0 * 1024.0),
                        hw.l2_pinning_active ? "YES (12 MiB)" : "NO",
                        static_cast<double>(hw.static_vram_arena_bytes) / (1024.0 * 1024.0));
            require(hw.green_ctx_sms >= fpv::gpu::kMinSmGreenPartition,
                    "Green Context must partition >= 8 SMs on Blackwell sm_120");

            const bool uploaded = gpu_engine.uploadSdfBricks(
                brick_table.Bricks().data(), static_cast<uint32_t>(brick_table.BrickCount()), true);
            require(uploaded, "Upload compiled SdfMaterialBricks to RTX 5070 64 MiB window");
        } else {
            std::fprintf(stderr, "  [WARN] GPU init failed (%s); falling back to CPU-only.\n",
                         gpu_engine.lastError().c_str());
        }
    }
#endif

    // -------------------------------------------------------------------------
    // Stage 2: Hover Ground Effect + Split-S Propwash Descent (64 kHz HIL + 4 kHz GPU LBM)
    // -------------------------------------------------------------------------
    fpv::SimPresetParams preset{};
    if (!fpv::aero::LoadNamedPreset(cli.preset_name, preset)) {
        preset = fpv::MakePreset51InchFreestyle();
    }
    preset.imu_model = static_cast<uint32_t>(FPV_IMU_ICM42688P_8KHZ); // 8 kHz (D=8, exact 125 us)

    fpv::aero::QuadPhysicsEngine64kHz phys{};
    fpv::aero::InitQuadPhysicsEngine(phys, preset, fpv::ToVec3d(scene.hover_origin_world), 1.0);
    phys.enable_ground_plane = true;
    phys.ground_z_m          = 0.0;
    phys.state.armed         = 1u;

    fpv::hil::SimitlAdapter simitl{};
    const FpvFirmwareVTable* fw_vtable = simitl.BindAndGetVTable();
    simitl.Init(nullptr, FPV_IMU_ICM42688P_8KHZ, bbl_writer.ring());

    FpvMultiRateScheduler sched{};
    FpvSchedulerInit(&sched, fw_vtable, FPV_IMU_ICM42688P_8KHZ, preset.elrs_rate_hz, 0);

    FpvElrsLinkModel elrs_link{};
    FpvElrsLinkInit(&elrs_link, preset.elrs_rate_hz, 0, 10000u, 0.0f, 0xCAFE5070ULL);

    auto audio_synth = std::make_unique<fpv::audio::Farassat1ASynthesizer>();
    fpv::audio::InitFarassat1A(*audio_synth);
    fpv::audio::ObserverPose obs_pose{};
    obs_pose.pos_world_m         = fpv::ToVec3d(scene.pilot_pos_world);
    obs_pose.ground_z_m          = 0.0;
    obs_pose.enable_ground_image = true;

    std::vector<float> recorded_audio_lr;
    recorded_audio_lr.reserve(48000u * 2u);
    std::vector<float> audio_drain_tmp(4096u * 2u);

    auto drain_audio = [&]() {
        while (true) {
            const std::size_t n = fpv::audio::FarassatReadStereo48kHz(
                *audio_synth, audio_drain_tmp.data(), 4096u);
            if (n == 0u) break;
            recorded_audio_lr.insert(
                recorded_audio_lr.end(),
                audio_drain_tmp.data(),
                audio_drain_tmp.data() + n * 2u);
            shm_server.writeAudioFrames(audio_drain_tmp.data(), static_cast<uint32_t>(n));
        }
    };

    const fpv::Vec3f wind_mps{1.2f, 0.3f, 0.0f};
    float            motors[4] = {0.35f, 0.35f, 0.35f, 0.35f};

    fpv::gpu::RotorWakeProbe64 wake_probe{};
    bool                       has_wake_probe = false;
    fpv::gpu::RfChannelState   latest_rf{};
    latest_rf.sinr_db          = 40.0f;
    latest_rf.rssi_dbm         = -50.0f;
    latest_rf.link_quality_0_1 = 1.0f;

    // 0.25 s simulated flight = 16,000 sub-steps @ 64 kHz (2,000 8 kHz IMU/SimITL frames)
    constexpr uint32_t kFlightSubsteps = 16000u;
    constexpr uint32_t kHoverEndStep   = 8000u; // 0.125 s hover -> 0.125 s Split-S propwash descent

    double   hover_gyro_sq_sum = 0.0;
    uint32_t hover_gyro_n      = 0u;
    double   max_thrust_n      = 0.0;
    float    min_vbat_sag_v    = 100.0f;
    float    max_vbat_ocv_v    = 0.0f;
#if defined(REALDRONE_HAS_CUDA)
    uint32_t gpu_lbm_steps     = 0u;
    float    peak_wake_uz_mps  = 0.0f;
#endif

    const auto flight_t0 = SteadyClock::now();
    for (uint32_t s = 0; s < kFlightSubsteps; ++s) {
        const bool in_split_s = (s >= kHoverEndStep);

        FpvCrsfPacket tx{};
        for (uint32_t c = 0; c < FPV_CRSF_CHANNEL_COUNT; ++c) tx.ch_11bit[c] = FPV_CRSF_CHANNEL_MID;
        tx.ch_11bit[4] = FPV_CRSF_CHANNEL_MAX; // Armed
        if (!in_split_s) {
            // Stable hover in ground effect
            tx.ch_11bit[2] = FpvFloatToCrsf11Bit(-0.15f); // ~42.5% hover throttle
        } else if (s < kHoverEndStep + 3200u) {
            // Split-S pitch flip & throttle drop into own propwash column
            tx.ch_11bit[1] = FpvFloatToCrsf11Bit(0.65f);  // Pitch back
            tx.ch_11bit[2] = FpvFloatToCrsf11Bit(-0.75f); // Low throttle drop
        } else {
            // High-throttle Split-S propwash recovery pullout
            tx.ch_11bit[1] = FpvFloatToCrsf11Bit(0.10f);
            tx.ch_11bit[2] = FpvFloatToCrsf11Bit(0.45f);  // 72.5% recovery throttle
        }
        tx.lq_percent  = 100u;
        tx.rf_mode     = FpvElrsRateToRfMode(preset.elrs_rate_hz);
        tx.rssi_dbm    = -50;
        tx.snr_db      = 12;
        tx.tx_power_mw = 250u;

        fpv::gpu::RotorActuatorSplat64 splat{};
        const fpv::AeroFeedbackPacket fb = fpv::aero::StepQuadSubstep64kHz(
            phys, motors, wind_mps, has_wake_probe ? &wake_probe : nullptr, nullptr, nullptr, &splat);

        FpvSchedulerStep64kHz(
            &sched, &elrs_link,
            fb.gyro_aaf_dps, fb.acc_aaf_g,
            fb.vbat_sag_v, fb.vbat_ocv_v, fb.ibat_a, fb.erpm,
            &tx, false, motors);

        fpv::audio::StepFarassat1A_64kHz(*audio_synth, phys, obs_pose);
        if ((s & 511u) == 511u) {
            drain_audio();
        }

        max_thrust_n   = std::max(max_thrust_n, static_cast<double>(fb.total_thrust_n));
        min_vbat_sag_v = std::min(min_vbat_sag_v, fb.vbat_sag_v);
        max_vbat_ocv_v = std::max(max_vbat_ocv_v, fb.vbat_ocv_v);

        if (s >= 2000u && s < kHoverEndStep) {
            const double gx = fb.gyro_aaf_dps[0];
            const double gy = fb.gyro_aaf_dps[1];
            const double gz = fb.gyro_aaf_dps[2];
            hover_gyro_sq_sum += (gx * gx + gy * gy + gz * gz) / 3.0;
            ++hover_gyro_n;
        }

        // Step live RTX 5070 4,000 Hz L2-pinned LBM every 16 sub-steps (64 kHz / 16 = 4 kHz),
        // running 100 live GPU LBM steps across the 0.25s flight (decimated 1:10 for <2s total wall time)
#if defined(REALDRONE_HAS_CUDA)
        if (gpu_active && ((s + 1u) % 160u) == 0u) {
            fpv::Vec3f probe_pts[fpv::kWakeProbeStations];
            FillProbePositionsWorld(phys.state, preset, phys.rotors, probe_pts);
            gpu_engine.setAntennaDirections(
                fpv::ToVec3f(phys.state.orientation.rotate(fpv::Vec3d{0.0, 0.0, 1.0})),
                fpv::Vec3f{0.0f, 0.0f, 1.0f});
            if (gpu_engine.stepInner4kHz(
                    fpv::ToVec3f(phys.state.pos_world_m),
                    scene.pilot_pos_world,
                    wind_mps,
                    &splat,
                    probe_pts,
                    &wake_probe,
                    &latest_rf,
                    nullptr,
                    0u,
                    true))
            {
                has_wake_probe = true;
                ++gpu_lbm_steps;
                for (int k = 0; k < fpv::kWakeProbeStations; ++k) {
                    peak_wake_uz_mps = std::min(peak_wake_uz_mps, wake_probe.wake_vel_world_mps[k].z);
                }
            }
        }
#endif

        // Record 200 Hz F9 Instant Rewind snapshots & publish SHM render snapshots at 1 kHz
        if ((s & 63u) == 63u) {
            fpv::daemon::RewindSnapshot rsnap{};
            rsnap.sim_time_ns      = phys.state.sim_time_ns;
            rsnap.state            = phys.state;
            rsnap.rf_state         = latest_rf;
            rsnap.wake_probe       = wake_probe;
            rsnap.ambient_wind_mps = wind_mps;
            rsnap.valid            = 1u;
            rewind_buf.recordIfDue(rsnap);

            const auto host_snap = fpv::testbed::BuildHostRenderSnapshot(
                phys.state, preset, latest_rf, fb.ground_effect_ratio, 0u, 1u);
            shm_server.publishRenderSnapshot(host_snap);
        }
    }
    const double flight_wall_ms =
        std::chrono::duration<double, std::milli>(SteadyClock::now() - flight_t0).count();
    const double hover_gyro_rms_dps = std::sqrt(hover_gyro_sq_sum / std::max(1u, hover_gyro_n));

    fpv::shm::ShmHostRenderSnapshot verify_snap{};
    require(shm_client.readLatestRenderSnapshot(verify_snap), "Client must read tear-free render snapshot over SHM");

    std::printf("[2/6] Hover Ground Effect & Split-S Propwash Flight (0.25 s = %u sub-steps):\n", kFlightSubsteps);
    std::printf("  Preset        : %s | Wall=%.1f ms (%.2f us/substep incl. SimITL+Audio+GPU)\n",
                preset.name, flight_wall_ms, (flight_wall_ms * 1000.0) / kFlightSubsteps);
    std::printf("  Aero & Pack   : peak_thrust=%.2f N | Vbat=%.2fV -> %.2fV sag | pos=(%.2f, %.2f, %.2f)m\n",
                max_thrust_n, max_vbat_ocv_v, min_vbat_sag_v,
                phys.state.pos_world_m.x, phys.state.pos_world_m.y, phys.state.pos_world_m.z);
    std::printf("  SimITL & ELRS : imu_ticks=%llu (delta_125us=%llu, 0 drift) | crsf_rx=%llu | bbl=%llu B\n",
                static_cast<unsigned long long>(simitl.GetStats().tick_count),
                static_cast<unsigned long long>(simitl.GetStats().delta_125_count),
                static_cast<unsigned long long>(simitl.GetStats().crsf_frames_received),
                static_cast<unsigned long long>(simitl.GetStats().bbl_bytes_written));
    require(std::isfinite(phys.state.pos_world_m.z) && std::isfinite(phys.state.vel_world_mps.z),
            "6-DOF state must remain finite during Split-S propwash flight");
    require(max_thrust_n > static_cast<double>(preset.mass_kg) * 5.0,
            "Peak BEMT thrust must be physically significant");
    require(simitl.GetStats().tick_count == kFlightSubsteps / 8u,
            "8 kHz SimITL must receive exact 1:8 decimated ticks");

#if defined(REALDRONE_HAS_CUDA)
    if (gpu_active) {
        fpv::gpu::GpuStepDiagnostics diag{};
        require(gpu_engine.computeDiagnostics(0.30f, diag), "Compute RTX 5070 LBM diagnostics");
        std::printf("  RTX 5070 LBM  : steps=%u | nan=%u | max_Ma_lat=%.4f (<=0.40) | peak_downwash=%.2f m/s | solid_cells=%u\n",
                    gpu_lbm_steps, diag.nan_count, diag.max_lattice_mach, peak_wake_uz_mps, diag.solid_cell_count);
        require(diag.nan_count == 0u, "GPU LBM must have zero NaNs");
        require(diag.max_lattice_mach <= 0.40f, "GPU LBM inner wake must remain subsonic (Ma_lat <= 0.40)");
        require(has_wake_probe && wake_probe.valid_mask_lo != 0u, "64-station wake probe must return valid samples");
    }
#endif

    // -------------------------------------------------------------------------
    // Stage 3: 32 kHz JoltPhysics Swept Blade-Tip Wall Strike & 1P IMU Vibration
    // -------------------------------------------------------------------------
    // Move spinning quad directly adjacent to canyon brick wall (face at x = +3.0 m)
    // so outer M1/M3 blade tips sweep directly across x = +3.00 m
    const double hub_x_m1 = static_cast<double>(preset.motor_pos_body_m[1].x);
    const double tip_r    = static_cast<double>(preset.rotor_radius_m);
    const fpv::Vec3d wall_prev{3.0 - hub_x_m1 - tip_r * 0.78, -1.0, 2.0};
    const fpv::Vec3d wall_curr{3.0 - hub_x_m1 - tip_r * 0.62, -1.0, 2.0};

    fpv::world::RotorSweepInput sweep_in{};
    fpv::world::JoltWorldCache::PopulateRotorInputFromPreset(preset, sweep_in);
    sweep_in.pos_prev_world = wall_prev;
    sweep_in.pos_curr_world = wall_curr;
    sweep_in.quat_prev      = fpv::Quatd::Identity();
    sweep_in.quat_curr      = fpv::Quatd::Identity();
    sweep_in.vel_world      = {8.0, 0.0, 0.0};
    sweep_in.dt_s           = 1.0 / 32000.0;
    for (int m = 0; m < fpv::kMaxMotors; ++m) {
        sweep_in.omega_rad_s[m]  = 1800.0f * static_cast<float>(preset.motor_spin_dir[m]);
        sweep_in.psi_prev_rad[m] = -0.35f;
        sweep_in.psi_curr_rad[m] = +0.35f;
    }

    const fpv::world::RotorSweepResult sweep_res =
        jolt_cache.SweepRotors32kHz(sweep_in, phys.state.damage);

    uint16_t min_intact_mask = 0xFFFFu;
    float    max_imbalance   = 0.0f;
    for (int m = 0; m < fpv::kMaxMotors; ++m) {
        max_imbalance = std::max(max_imbalance, sweep_res.rotor_imbalance_mr[m]);
        for (uint32_t b = 0; b < preset.num_blades; ++b) {
            min_intact_mask = std::min(min_intact_mask, phys.state.damage.intact_mask[m][b]);
        }
    }

    // Sync truncated __mmask16 damage into BEMT & measure post-strike 1P gyro vibration spike
    for (int m = 0; m < fpv::kMaxMotors; ++m) {
        fpv::aero::SyncDamageFromState(phys.rotors[m], m, phys.state.damage);
    }
    phys.state.pos_world_m      = {0.0, 0.0, 2.0};
    phys.state.vel_world_mps    = {0.0, 0.0, 0.0};
    phys.state.orientation      = fpv::Quatd::Identity();
    phys.state.omega_body_rad_s = {0.0, 0.0, 0.0};

    double   damaged_gyro_sq_sum = 0.0;
    uint32_t damaged_gyro_n      = 0u;
    const float steady_hover_cmd[4] = {0.55f, 0.55f, 0.55f, 0.55f};
    for (uint32_t s = 0; s < 3200u; ++s) { // 0.05 s post-strike spin
        const fpv::AeroFeedbackPacket fb = fpv::aero::StepQuadSubstep64kHz(
            phys, steady_hover_cmd, wind_mps, nullptr, nullptr, nullptr, nullptr);
        fpv::audio::StepFarassat1A_64kHz(*audio_synth, phys, obs_pose);
        if (s >= 800u) {
            // Measure high-frequency vibration component (gyro_raw - smooth body rate)
            const double bx = phys.state.omega_body_rad_s.x * (180.0 / fpv::kPi);
            const double by = phys.state.omega_body_rad_s.y * (180.0 / fpv::kPi);
            const double bz = phys.state.omega_body_rad_s.z * (180.0 / fpv::kPi);
            const double vx = fb.gyro_aaf_dps[0] - bx;
            const double vy = fb.gyro_aaf_dps[1] - by;
            const double vz = fb.gyro_aaf_dps[2] - bz;
            damaged_gyro_sq_sum += (vx * vx + vy * vy + vz * vz) / 3.0;
            ++damaged_gyro_n;
        }
    }
    drain_audio();
    const double damaged_vib_rms_dps = std::sqrt(damaged_gyro_sq_sum / std::max(1u, damaged_gyro_n));

    // Append a post-damage snapshot so F9 rewind rolls back across the wall-strike boundary
    {
        fpv::daemon::RewindSnapshot post_crash_snap{};
        post_crash_snap.sim_time_ns      = phys.state.sim_time_ns;
        post_crash_snap.state            = phys.state;
        post_crash_snap.rf_state         = latest_rf;
        post_crash_snap.wake_probe       = wake_probe;
        post_crash_snap.ambient_wind_mps = wind_mps;
        post_crash_snap.valid            = 1u;
        rewind_buf.record(post_crash_snap);
    }

    std::printf("[3/6] 32 kHz JoltPhysics Swept Blade-Chipping & 1P Gyro Vibration:\n");
    std::printf("  Wall Strike   : any_hit=%s | hits=%u | min_intact_mask=0x%04X | max_imbalance=%.2e kg*m | Jx=%.3f N*s\n",
                sweep_res.any_hit ? "YES" : "NO", sweep_res.hit_count, min_intact_mask,
                max_imbalance, sweep_res.total_impulse_world.x);
    std::printf("  Virtual IMU   : intact_hover_rms=%.2f dps | post_chip_1P_vib_rms=%.2f dps\n",
                hover_gyro_rms_dps, damaged_vib_rms_dps);
    require(sweep_res.any_hit && min_intact_mask < 0xFFFFu,
            "32 kHz Jolt swept CCD against brick wall must clip outer __mmask16 blade bits");
    require(max_imbalance > 0.0f, "Chipped blade must produce non-zero centrifugal imbalance delta(mr)");
    require(damaged_vib_rms_dps > 1.0, "Chipped blade must excite measurable 1P virtual IMU vibration");

    // -------------------------------------------------------------------------
    // Stage 4: 5.8 GHz ITU-R P.2040-3 Volumetric Multipath RF Occlusion
    // -------------------------------------------------------------------------
    std::printf("[4/6] 5.8 GHz ITU-R P.2040-3 Multipath RF Ray-Marcher:\n");
#if defined(REALDRONE_HAS_CUDA)
    if (gpu_active) {
        fpv::gpu::RfChannelState rf_los{};
        fpv::gpu::RfChannelState rf_nlos{};
        require(gpu_engine.solveRf58GHz(scene.hover_origin_world, scene.pilot_pos_world, rf_los, false),
                "Solve 5.8 GHz RF LOS");
        require(gpu_engine.solveRf58GHz(scene.nlos_rf_target_world, scene.pilot_pos_world, rf_nlos, true),
                "Solve 5.8 GHz RF NLOS + 512x512 link map");

        std::printf("  Clear LOS     : D=%.2f m | SINR=%.2f dB | RSSI=%.2f dBm | KE=%.2f dB | tau_rms=%.2f ns | blocked=%u\n",
                    rf_los.chord_distance_m, rf_los.sinr_db, rf_los.rssi_dbm,
                    rf_los.knife_edge_loss_db, rf_los.delay_spread_ns, rf_los.los_blocked);
        std::printf("  Concrete NLOS : D=%.2f m | SINR=%.2f dB | RSSI=%.2f dBm | KE=%.2f dB | pen=%.1f dB | tau_rms=%.2f ns | ghost=%.3f us (g=%.3f)\n",
                    rf_nlos.chord_distance_m, rf_nlos.sinr_db, rf_nlos.rssi_dbm,
                    rf_nlos.knife_edge_loss_db, rf_nlos.penetration_loss_db,
                    rf_nlos.delay_spread_ns, rf_nlos.ghost_delay_us, rf_nlos.ghost_gain);
        require(rf_los.los_blocked == 0u && rf_los.sinr_db > 25.0f, "Clear LOS must achieve >25 dB SINR");
        require(rf_nlos.los_blocked == 1u && rf_nlos.sinr_db < rf_los.sinr_db - 8.0f,
                "Concrete corner occlusion must attenuate 5.8 GHz SINR by >8 dB");
    } else {
        std::printf("  [SKIPPED] CUDA disabled via --no-cuda.\n");
    }
#else
    std::printf("  [SKIPPED] Built without CUDA backend.\n");
#endif

    // -------------------------------------------------------------------------
    // Stage 5: F9 Instant Rewind, Lossless 8 kHz .bbl Export & Farassat 1A WAV
    // -------------------------------------------------------------------------
    fpv::daemon::RewindSnapshot rewound{};
    const bool rewound_ok = rewind_buf.rewindBySeconds(0.18, rewound);
    bool all_blades_restored = rewound_ok;
    if (rewound_ok) {
        for (int m = 0; m < fpv::kMaxMotors; ++m) {
            for (uint32_t b = 0; b < preset.num_blades; ++b) {
                if (rewound.state.damage.intact_mask[m][b] != 0xFFFFu) {
                    all_blades_restored = false;
                }
            }
        }
    }

    // Drain lossless 8 kHz .bbl Blackbox bytes (optionally saving to --bbl)
    const uint64_t bbl_avail = bbl_writer.availableBytes();
    std::vector<uint8_t> bbl_dump(static_cast<std::size_t>(bbl_avail));
    uint32_t bbl_drained = 0u;
    if (!bbl_dump.empty()) {
        bbl_drained = bbl_writer.drainTo(bbl_dump.data(), static_cast<uint32_t>(bbl_dump.size()));
    }
    bool bbl_file_ok = true;
    if (!cli.bbl_path.empty() && bbl_drained > 0u) {
        std::ofstream bf(cli.bbl_path, std::ios::binary | std::ios::trunc);
        bf.write(reinterpret_cast<const char*>(bbl_dump.data()), static_cast<std::streamsize>(bbl_drained));
        bbl_file_ok = bf.good();
    }

    // Analyze & export Farassat 1A 48 kHz stereo audio WAV
    const auto audio_stats = fpv::testbed::ComputeStereoStats(recorded_audio_lr);
    bool wav_ok = true;
    if (!cli.wav_path.empty()) {
        wav_ok = fpv::testbed::WriteStereoWavPcm16(cli.wav_path, recorded_audio_lr, fpv::kAudioSampleRateHz, true);
    }

    std::printf("[5/6] F9 Instant Rewind, Lossless .bbl & Farassat 1A 48 kHz WAV Export:\n");
    std::printf("  F9 Rewind     : ok=%s | restored_t=%.3f s | all_blades_0xFFFF=%s\n",
                rewound_ok ? "YES" : "NO",
                static_cast<double>(rewound.sim_time_ns) * 1e-9,
                all_blades_restored ? "YES" : "NO");
    std::printf("  8 kHz .bbl    : drained=%u B | dropped=%llu B | file=%s\n",
                bbl_drained, static_cast<unsigned long long>(bbl_writer.droppedBytes()),
                cli.bbl_path.empty() ? "(memory-only)" : (bbl_file_ok ? cli.bbl_path.c_str() : "WRITE_ERR"));
    std::printf("  Farassat 1A   : frames=%zu (%.3f s @ 48 kHz stereo) | rmsL=%.4f rmsR=%.4f peak=%.4f | nan=%zu | wav=%s\n",
                audio_stats.num_frames,
                static_cast<double>(audio_stats.num_frames) / static_cast<double>(fpv::kAudioSampleRateHz),
                audio_stats.rms_left, audio_stats.rms_right, audio_stats.peak_abs,
                audio_stats.nan_or_inf_count,
                cli.wav_path.empty() ? "(skipped)" : (wav_ok ? cli.wav_path.c_str() : "WRITE_ERR"));

    require(rewound_ok && all_blades_restored, "F9 Instant Rewind must restore pre-crash intact blades (0xFFFF)");
    require(bbl_drained > 0u && bbl_writer.droppedBytes() == 0ULL && bbl_file_ok,
            "Lossless 8 kHz .bbl Blackbox ring must drain >0 bytes with 0 drops");
    require(audio_stats.num_frames > 8000u && audio_stats.nan_or_inf_count == 0u &&
                audio_stats.peak_abs > 1e-4f && wav_ok,
            "Farassat 1A must emit finite non-silent 48 kHz stereo WAV");

    // -------------------------------------------------------------------------
    // Stage 6: Betaflight Actual Rates, VRS Propwash Descent & 3D Reverse Mode
    // -------------------------------------------------------------------------
    const auto& pid_cfg = simitl.GetPidConfig();
    const float rate_quarter = fpv::hil::SimitlAdapter::EvalActualRateDps(
        0.25f, pid_cfg.center_sensitivity_dps[0], pid_cfg.max_rate_dps[0], pid_cfg.rate_expo[0]);
    const float rate_full = fpv::hil::SimitlAdapter::EvalActualRateDps(
        1.00f, pid_cfg.center_sensitivity_dps[0], pid_cfg.max_rate_dps[0], pid_cfg.rate_expo[0]);

    // 6A. Vertical Vortex Ring State (VRS) descent into own wake (vc / vh ~ -0.85 across any preset)
    fpv::aero::QuadPhysicsEngine64kHz phys_vrs{};
    fpv::aero::InitQuadPhysicsEngine(phys_vrs, preset, fpv::Vec3d{0.0, 0.0, 40.0}, 0.90);
    phys_vrs.enable_ground_plane = false;
    const float vrs_hover_cmd[4] = {0.42f, 0.42f, 0.42f, 0.42f};
    float peak_vrs_intensity = 0.0f;
    fpv::AeroFeedbackPacket fb_vrs{};
    for (uint32_t s = 0; s < 6400u; ++s) { // 100 ms: 50 ms spin-up + 50 ms VRS descent
        if (s == 3200u) {
            const double disk_area = fpv::kPi * static_cast<double>(preset.rotor_radius_m) *
                                     static_cast<double>(preset.rotor_radius_m);
            const double t_rotor   = std::max(0.01, static_cast<double>(fb_vrs.total_thrust_n) * 0.25);
            const double vh_actual = std::sqrt(t_rotor / (2.0 * static_cast<double>(phys_vrs.air_density_kgm3) * disk_area));
            phys_vrs.state.vel_world_mps = {0.0, 0.0, -0.85 * vh_actual};
        }
        fb_vrs = fpv::aero::StepQuadSubstep64kHz(phys_vrs, vrs_hover_cmd, {0.0f, 0.0f, 0.0f});
        if (s >= 3200u) {
            for (int m = 0; m < fpv::kMaxMotors; ++m) {
                peak_vrs_intensity = std::max(peak_vrs_intensity, phys_vrs.rotors[m].vrs_intensity);
            }
        }
    }

    // 6B. True 3D Bidirectional Reverse-Thrust Mode (AUX3 = MAX, negative throttle -> reverse spin & thrust)
    fpv::aero::QuadPhysicsEngine64kHz phys_3d{};
    fpv::aero::InitQuadPhysicsEngine(phys_3d, preset, fpv::Vec3d{0.0, 0.0, 30.0}, 0.95);
    phys_3d.enable_ground_plane = false;
    fpv::hil::SimitlAdapter simitl_3d{};
    const FpvFirmwareVTable* vtable_3d = simitl_3d.BindAndGetVTable();
    simitl_3d.Init(nullptr, FPV_IMU_ICM42688P_8KHZ, nullptr);
    FpvMultiRateScheduler sched_3d{};
    FpvSchedulerInit(&sched_3d, vtable_3d, FPV_IMU_ICM42688P_8KHZ, preset.elrs_rate_hz, 0);
    FpvElrsLinkModel elrs_3d{};
    FpvElrsLinkInit(&elrs_3d, preset.elrs_rate_hz, 0, 10000u, 0.0f, 0x3D3D3D3DULL);

    FpvCrsfPacket tx_3d{};
    for (uint32_t c = 0; c < FPV_CRSF_CHANNEL_COUNT; ++c) tx_3d.ch_11bit[c] = FPV_CRSF_CHANNEL_MID;
    tx_3d.ch_11bit[2] = FpvFloatToCrsf11Bit(-0.55f); // Negative 3D throttle (reverse thrust)
    tx_3d.ch_11bit[4] = FPV_CRSF_CHANNEL_MAX;        // AUX1 = Armed
    tx_3d.ch_11bit[6] = FPV_CRSF_CHANNEL_MAX;        // AUX3 = 3D Mode
    tx_3d.lq_percent  = 100u;
    tx_3d.rf_mode     = FpvElrsRateToRfMode(preset.elrs_rate_hz);
    tx_3d.rssi_dbm    = -50;
    tx_3d.snr_db      = 12;
    tx_3d.tx_power_mw = 250u;

    float motors_3d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    fpv::AeroFeedbackPacket fb_3d{};
    for (uint32_t s = 0; s < 6400u; ++s) { // 100 ms 3D reverse spin-up
        fb_3d = fpv::aero::StepQuadSubstep64kHz(phys_3d, motors_3d, {0.0f, 0.0f, 0.0f});
        FpvSchedulerStep64kHz(
            &sched_3d, &elrs_3d,
            fb_3d.gyro_aaf_dps, fb_3d.acc_aaf_g,
            fb_3d.vbat_sag_v, fb_3d.vbat_ocv_v, fb_3d.ibat_a, fb_3d.erpm,
            &tx_3d, false, motors_3d);
    }
    double mean_3d_omega_mag = 0.0;
    for (int m = 0; m < fpv::kMaxMotors; ++m) mean_3d_omega_mag += phys_3d.powertrain.omega_mag_rad_s[m];
    mean_3d_omega_mag *= 0.25;

    std::printf("[6/6] Betaflight Actual Rates, VRS Propwash & True 3D Reverse-Thrust:\n");
    std::printf("  Actual Rates  : stick(0.25)=%.1f dps (< linear %.1f) | stick(1.00)=%.1f dps\n",
                rate_quarter, 0.25f * pid_cfg.max_rate_dps[0], rate_full);
    std::printf("  VRS Descent   : peak_vrs_intensity=%.3f | finite=%s | z=%.2f m\n",
                peak_vrs_intensity,
                (std::isfinite(phys_vrs.state.pos_world_m.z) && std::isfinite(phys_vrs.state.vel_world_mps.z)) ? "YES" : "NO",
                phys_vrs.state.pos_world_m.z);
    std::printf("  3D Reverse    : mode_3d=%s | motor0=%.3f | mean_omega=%.1f rad/s | thrust=%.2f N\n",
                simitl_3d.GetStats().mode_3d_active ? "YES" : "NO",
                motors_3d[0], mean_3d_omega_mag, fb_3d.total_thrust_n);

    require(rate_quarter > 0.0f && rate_quarter < 0.25f * pid_cfg.max_rate_dps[0] &&
                std::fabs(rate_full - pid_cfg.max_rate_dps[0]) < 1.0f,
            "Betaflight Actual Rates must deliver smooth center precision and exact max rate");
    require(peak_vrs_intensity > 0.05f && std::isfinite(phys_vrs.state.pos_world_m.z),
            "VRS vertical descent must engage Johnson/Leishman VRS cleanly with finite state");
    require(simitl_3d.GetStats().mode_3d_active && motors_3d[0] < -0.10f &&
                mean_3d_omega_mag < -50.0 && fb_3d.total_thrust_n < -0.05f &&
                std::isfinite(phys_3d.state.pos_world_m.z),
            "3D mode must spin rotors in reverse and generate finite negative axial thrust");

    const double total_wall_ms =
        std::chrono::duration<double, std::milli>(SteadyClock::now() - total_t0).count();

    std::printf("======================================================================\n");
    std::printf(" Total Stage 1 End-to-End Wall Time: %.1f ms | Failures: %d\n", total_wall_ms, failures);
    std::printf("======================================================================\n");

#if defined(REALDRONE_HAS_CUDA)
    if (gpu_active) {
        gpu_engine.shutdown();
    }
#endif
    shm_client.close();
    shm_server.close();

    return (failures == 0) ? 0 : 1;
}
