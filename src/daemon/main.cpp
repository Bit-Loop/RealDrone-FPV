// SPDX-License-Identifier: GPL-3.0-or-later
// RealDrone-FPV (libfpv-hetero) — Native Linux / Win64 CCD1 Real-Time Daemon (`libfpv-hetero-server`)
//
// Orchestrates all six semantic CCD1 hardware domains dynamically discovered via L3 topology:
//   - Core 8  (SMT0) : 8 kHz x 8 = 64 kHz (or 3.2 kHz x 20) AVX-512/AVX2 BEMT + Powertrain + 6-DOF + Virtual IMU
//   - Core 9  (SMT0) : SimITL Firmware + 1 kHz USB HID EdgeTX/ELRS 11-bit CRSF Gate + 8 kHz .bbl Producer
//   - Core 10 (SMT0) : 32 kHz JoltPhysics Swept Blade-Tip & Viscoelastic Duct CCD
//   - Cores 11-13    : Async 32m World Collision Chunk & 2,048 B SdfMaterialBrick Compiler
//   - Core 14        : 64 kHz -> 48 kHz Farassat Formulation 1A Stereo Aeroacoustics DSP -> ShmAudioRing
//   - Core 15        : CUDA 13.4 8-SM Blackwell Green Context Dispatcher + Blackbox Flush + SHM Heartbeat

#include "audio_aero/farassat1a.h"
#include "audio_aero/live_audio_sink.h"
#include "collision_world/jolt_world_cache.h"
#include "collision_world/sdf_brick_compiler.h"
#include "daemon/arena.h"
#include "daemon/blackbox_rewind.h"
#include "daemon/shm_bridge.h"
#include "daemon/topology.h"
#include "firmware_hil/gamepad_input.h"
#include "firmware_hil/multirate_scheduler.h"
#include "firmware_hil/radio_hid_input.h"
#include "firmware_hil/simitl_adapter.h"
#include "libfpv_hetero/firmware_vtable.h"
#include "libfpv_hetero/gpu_types.h"
#include "libfpv_hetero/shm_protocol.h"
#include "libfpv_hetero/types.h"
#include "physics_bemt/presets_loader.h"
#include "physics_bemt/rigid_body_imu.h"

#if defined(REALDRONE_HAS_CUDA)
#include "gpu_blackwell/gpu_cfd_engine.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using SteadyClock = std::chrono::steady_clock;

std::atomic<bool> g_signal_stop{false};

void HandleTerminationSignal(int /*signum*/) noexcept {
    g_signal_stop.store(true, std::memory_order_release);
}

uint64_t MonotonicNowNs() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            SteadyClock::now().time_since_epoch())
            .count());
}

uint64_t FloorPow2U64(uint64_t v) noexcept {
    if (v == 0ULL) return 0ULL;
    uint64_t p = 1ULL;
    while ((p << 1) <= v && (p << 1) != 0ULL) {
        p <<= 1;
    }
    return p;
}

// =============================================================================
// Wait-Free 3-Slot Triple-Buffered Latest-Value Mailbox (SPSC, C++20 Race-Free)
// =============================================================================
// Maintains the invariant that {write_idx_, middle_ & 3, read_idx_} is always a
// permutation of {0, 1, 2}. Producer and consumer never access the same slot
// concurrently (100% wait-free, zero retry loops, Clang TSan clean).
template <typename T>
class alignas(64) SpscLatestBox {
public:
    static_assert(std::is_trivially_copyable_v<T>, "SpscLatestBox payload must be trivially copyable");

    void publish(const T& val) noexcept {
        slots_[write_idx_].payload = val;
        slots_[write_idx_].seq     = ++write_seq_;
        const uint32_t prev        = middle_.exchange(write_idx_ | kNewBit, std::memory_order_acq_rel);
        write_idx_                 = prev & 3u;
    }

    bool tryRead(T& out, uint64_t& last_seen_seq) noexcept {
        if ((middle_.load(std::memory_order_relaxed) & kNewBit) == 0u) {
            return false;
        }
        const uint32_t prev = middle_.exchange(read_idx_, std::memory_order_acq_rel);
        read_idx_           = prev & 3u;
        const uint64_t s    = slots_[read_idx_].seq;
        if (s == 0ULL || s == last_seen_seq) {
            return false;
        }
        out           = slots_[read_idx_].payload;
        last_seen_seq = s;
        return true;
    }

private:
    static constexpr uint32_t kNewBit = 4u;

    struct alignas(64) Slot {
        uint64_t seq{0ULL};
        T        payload{};
    };

    alignas(64) uint32_t              write_idx_{0u};
    uint64_t                          write_seq_{0ULL};
    alignas(64) std::atomic<uint32_t> middle_{2u};
    alignas(64) uint32_t              read_idx_{1u};
    alignas(64) Slot                  slots_[3]{};
};

// =============================================================================
// Lock-Free Bounded Power-of-2 SPSC FIFO Ring
// =============================================================================
template <typename T, std::size_t CapacityPow2>
class alignas(64) SpscQueue {
public:
    static_assert((CapacityPow2 & (CapacityPow2 - 1u)) == 0u && CapacityPow2 >= 2u,
                  "CapacityPow2 must be a power of 2 >= 2");
    static_assert(std::is_trivially_copyable_v<T>, "SpscQueue payload must be trivially copyable");

    bool tryPush(const T& item) noexcept {
        const uint64_t w = write_idx_.load(std::memory_order_relaxed);
        const uint64_t r = read_idx_.load(std::memory_order_acquire);
        if ((w - r) >= CapacityPow2) {
            return false;
        }
        slots_[w & (CapacityPow2 - 1u)] = item;
        write_idx_.store(w + 1ULL, std::memory_order_release);
        return true;
    }

    bool tryPop(T& out) noexcept {
        const uint64_t r = read_idx_.load(std::memory_order_relaxed);
        const uint64_t w = write_idx_.load(std::memory_order_acquire);
        if (r == w) {
            return false;
        }
        out = slots_[r & (CapacityPow2 - 1u)];
        read_idx_.store(r + 1ULL, std::memory_order_release);
        return true;
    }

private:
    alignas(64) std::atomic<uint64_t> write_idx_{0ULL};
    alignas(64) std::atomic<uint64_t> read_idx_{0ULL};
    alignas(64) T                     slots_[CapacityPow2]{};
};

// =============================================================================
// Inter-Core Message Payloads
// =============================================================================
struct alignas(64) ImuToFirmwareMsg {
    uint64_t step_64k;
    uint64_t sim_time_ns;
    uint64_t delta_us;
    uint32_t reset_epoch;
    float    gyro_aaf_dps[3];
    float    acc_aaf_g[3];
    float    vbat_sag_v;
    float    vbat_ocv_v;
    float    ibat_a;
    float    erpm[fpv::kMaxMotors];
    uint8_t  rf_lq_percent;
    int8_t   rf_rssi_dbm;
    uint8_t  force_rf_drop;
    uint8_t  pad;
};

struct alignas(64) FirmwareMotorCmdMsg {
    uint64_t fc_tick;
    float    motors[fpv::kMaxMotors];
    uint8_t  armed;
    uint8_t  failsafe;
    uint8_t  flight_mode; // 0 = ACRO, 1 = LEVEL/ANGLE, 2 = 3D, 3 = TURTLE
    uint8_t  elrs_lq;
    int8_t   elrs_rssi_dbm;
    int16_t  rc_cmd[4];
};

struct alignas(64) HostPilotInputMsg {
    uint32_t active;
    float    axes_aetr[4];
    uint32_t buttons;
};

struct alignas(64) GamepadActionMsg {
    uint32_t action_kind; // 1 = rewind_start, 2 = rewind_release, 3 = respawn, 4 = toggle_overlay
};

struct alignas(64) PoseToCcdMsg {
    uint64_t              step_64k;
    fpv::Vec3d            pos_prev_world;
    fpv::Vec3d            pos_curr_world;
    fpv::Quatd            quat_prev;
    fpv::Quatd            quat_curr;
    fpv::Vec3d            vel_world;
    fpv::Vec3d            omega_body;
    float                 omega_rad_s[fpv::kMaxMotors];
    float                 psi_prev_rad[fpv::kMaxMotors];
    float                 psi_curr_rad[fpv::kMaxMotors];
    fpv::BladeDamageState current_damage;
};

struct alignas(64) CcdContactMsg {
    uint64_t              epoch;
    fpv::BladeDamageState updated_damage;
    fpv::Vec3f            impulse_world;
    fpv::Vec3f            torque_world;
    float                 rotor_delta_omega[fpv::kMaxMotors];
    uint32_t              damage_changed;
    uint32_t              had_contact;
};

struct alignas(64) JoltGroundProbeMsg {
    uint32_t valid;
    float    ground_z_m;
};

struct alignas(64) AudioEmitMsg {
    uint64_t                 audio_epoch;
    fpv::DroneState6DOF      state;
    fpv::aero::BladeSpanSoA  rotors[fpv::kMaxMotors];
    fpv::audio::ObserverPose observer;
    uint32_t                 substeps_to_emit;
};

struct alignas(64) GpuDispatchMsg {
    uint64_t                       step_64k;
    fpv::Vec3f                     drone_pos_world;
    fpv::Vec3f                     drone_ant_dir_world;
    fpv::Vec3f                     pilot_pos_world;
    fpv::Vec3f                     ambient_wind_mps;
    fpv::gpu::RotorActuatorSplat64 splat;
    fpv::Vec3f                     probe_pos_world[fpv::kWakeProbeStations];
    uint32_t                       reset_flow_epoch;
};

float PresetCalibratedHoverDuty(const fpv::SimPresetParams& preset) noexcept {
    switch (preset.preset_class) {
        case fpv::DronePresetClass::Freestyle51In:
            return 0.2262f; // 5.1" 6S @ SoC 0.90 (measured 0.2229..0.2313)
        case fpv::DronePresetClass::Freestyle35In:
            return 0.2224f; // 3.5" 4S @ SoC 0.90 (measured 0.2192..0.2275)
        case fpv::DronePresetClass::Whoop31_40mm:
            if (preset.battery_class == fpv::BatteryPresetClass::Whoop1S_LiHV_PH20) {
                return 0.3640f; // 65mm 1S PH2.0 @ SoC 0.90
            }
            return (preset.rotor_radius_m > 0.018f) ? 0.3238f : 0.3284f; // 75mm vs 65mm BT2.0 @ SoC 0.90
        default:
            return 0.2262f;
    }
}

// =============================================================================
// CLI Configuration
// =============================================================================
struct DaemonCliConfig {
    std::string          preset_name    = "5.1in";
    std::string          shm_path       = fpv::shm::kPosixShmFilePath;
    std::string          bbl_path;
    FpvImuModel          imu_model      = FPV_IMU_ICM42688P_8KHZ;
    bool                 imu_override   = false;
    uint32_t             elrs_rate_hz   = 0u; // 0 = use preset default
    fpv::gpu::OuterGridTier outer_tier  = fpv::gpu::OuterGridTier::Balanced128;
    bool                 enable_cuda    = true;
    bool                 enable_audio   = true;
    bool                 gamepad_linear = false;
    fpv::hil::GamepadFlightMode start_mode = fpv::hil::GamepadFlightMode::Level;
    bool                 invert_roll    = false;
    bool                 invert_pitch   = false;
    bool                 invert_yaw     = false;
    uint64_t             duration_ms    = 0ULL; // 0 = run until SIGINT/SIGTERM
    bool                 print_topology = false;
    bool                 show_help      = false;
    bool                 unlink_shm_on_exit = false;
};

void PrintUsage(const char* argv0) {
    std::printf(
        "RealDrone-FPV (libfpv-hetero-server) — Native CCD1 64 kHz HIL + Blackwell LBM Daemon\n"
        "Usage: %s [options]\n"
        "  --preset <name>       Preset: 5.1in | 3.5in | whoop65_bt20 | whoop65_ph20 | whoop75_bt20\n"
        "  --imu <model>         Override IMU: icm42688p (8 kHz) | bmi270 (3.2 kHz)\n"
        "  --elrs-hz <rate>      ELRS packet rate [125..1000] Hz\n"
        "  --outer-tier <tier>   GPU outer LBM tier: balanced128 (500 Hz) | high256 (125 Hz)\n"
        "  --shm <path>          SHM path (default: %s)\n"
        "  --shm-name <name>     SHM filename under /dev/shm/<name>\n"
        "  --bbl <path>          Write lossless 8 kHz Blackbox log asynchronously to <path>\n"
        "  --no-cuda             Disable RTX 5070 8-SM Green Context CUDA backend\n"
        "  --no-audio            Disable native Linux PipeWire/PulseAudio Farassat 1A playback\n"
        "  --gamepad-linear      Use full linear throttle [0..100%%] instead of spring-center hover\n"
        "  --mode <level|acro|3d> Initial flight mode (default: level; Y/LB cycles LEVEL->ACRO->3D)\n"
        "  --invert-roll         Invert gamepad roll axis\n"
        "  --invert-pitch        Invert gamepad pitch axis\n"
        "  --invert-yaw          Invert gamepad yaw axis\n"
        "  --duration-ms <ms>    Bounded run duration in milliseconds (0 = run until signal)\n"
        "  --print-topology      Print discovered Dual-CCD L3 topology & DDR5 arena and exit\n"
        "  --help                Show this help\n",
        argv0, fpv::shm::kPosixShmFilePath);
}

bool ParseCli(int argc, char** argv, DaemonCliConfig& cfg) {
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
            cfg.show_help = true;
            return true;
        } else if (arg == "--print-topology") {
            cfg.print_topology = true;
        } else if (arg == "--no-cuda") {
            cfg.enable_cuda = false;
        } else if (arg == "--no-audio") {
            cfg.enable_audio = false;
        } else if (arg == "--gamepad-linear") {
            cfg.gamepad_linear = true;
        } else if (arg == "--angle") {
            cfg.start_mode = fpv::hil::GamepadFlightMode::Level;
        } else if (arg == "--mode") {
            const char* v = next_val("--mode");
            if (!v) return false;
            const std::string_view sv(v);
            if (sv == "level" || sv == "angle") {
                cfg.start_mode = fpv::hil::GamepadFlightMode::Level;
            } else if (sv == "acro") {
                cfg.start_mode = fpv::hil::GamepadFlightMode::Acro;
            } else if (sv == "3d" || sv == "3D") {
                cfg.start_mode = fpv::hil::GamepadFlightMode::Mode3D;
            } else {
                std::fprintf(stderr, "Unknown --mode '%s' (expected level|acro|3d)\n", v);
                return false;
            }
        } else if (arg == "--invert-roll") {
            cfg.invert_roll = true;
        } else if (arg == "--invert-pitch") {
            cfg.invert_pitch = true;
        } else if (arg == "--invert-yaw") {
            cfg.invert_yaw = true;
        } else if (arg == "--preset") {
            const char* v = next_val("--preset");
            if (!v) return false;
            cfg.preset_name = v;
        } else if (arg == "--imu") {
            const char* v = next_val("--imu");
            if (!v) return false;
            const std::string_view sv(v);
            if (sv == "icm42688p" || sv == "8k" || sv == "8khz") {
                cfg.imu_model    = FPV_IMU_ICM42688P_8KHZ;
                cfg.imu_override = true;
            } else if (sv == "bmi270" || sv == "3.2k" || sv == "3p2k") {
                cfg.imu_model    = FPV_IMU_BMI270_3P2KHZ;
                cfg.imu_override = true;
            } else {
                std::fprintf(stderr, "Unknown --imu '%s'\n", v);
                return false;
            }
        } else if (arg == "--elrs-hz") {
            const char* v = next_val("--elrs-hz");
            if (!v) return false;
            cfg.elrs_rate_hz = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (arg == "--outer-tier") {
            const char* v = next_val("--outer-tier");
            if (!v) return false;
            const std::string_view sv(v);
            if (sv == "balanced128" || sv == "128") {
                cfg.outer_tier = fpv::gpu::OuterGridTier::Balanced128;
            } else if (sv == "high256" || sv == "256") {
                cfg.outer_tier = fpv::gpu::OuterGridTier::HighDomain256;
            } else {
                std::fprintf(stderr, "Unknown --outer-tier '%s'\n", v);
                return false;
            }
        } else if (arg == "--shm") {
            const char* v = next_val("--shm");
            if (!v) return false;
            cfg.shm_path = v;
        } else if (arg == "--shm-name") {
            const char* v = next_val("--shm-name");
            if (!v) return false;
            std::string name(v);
            if (!name.empty() && name[0] == '/') name.erase(0, 1);
            cfg.shm_path           = "/dev/shm/" + name;
            cfg.unlink_shm_on_exit = true;
        } else if (arg == "--bbl") {
            const char* v = next_val("--bbl");
            if (!v) return false;
            cfg.bbl_path = v;
        } else if (arg == "--duration-ms") {
            const char* v = next_val("--duration-ms");
            if (!v) return false;
            cfg.duration_ms        = static_cast<uint64_t>(std::strtoull(v, nullptr, 10));
            cfg.unlink_shm_on_exit = (cfg.shm_path != fpv::shm::kPosixShmFilePath);
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return false;
        }
    }
    return true;
}

fpv::shm::ShmHostRenderSnapshot MakeRenderSnapshot(
    const fpv::DroneState6DOF& state,
    const fpv::SimPresetParams& preset,
    const fpv::gpu::RfChannelState& rf,
    float ground_effect_ratio,
    uint8_t elrs_lq,
    int8_t elrs_rssi,
    uint8_t rewind_active,
    uint8_t osd_enabled) noexcept
{
    fpv::shm::ShmHostRenderSnapshot snap{};
    snap.sim_time_ns            = state.sim_time_ns;
    snap.drone_pos_world_m      = state.pos_world_m;
    snap.drone_vel_world_mps    = state.vel_world_mps;
    snap.drone_orientation      = state.orientation;
    snap.drone_omega_body_rad_s = fpv::ToVec3f(state.omega_body_rad_s);

    const fpv::Vec3d cam_off_w = state.orientation.rotate(fpv::ToVec3d(preset.camera_offset_body_m));
    snap.camera_pos_world_m    = state.pos_world_m + cam_off_w;

    const double half_tilt = 0.5 * static_cast<double>(preset.camera_tilt_deg) * (fpv::kPi / 180.0);
    const fpv::Quatd q_tilt{std::cos(half_tilt), 0.0, -std::sin(half_tilt), 0.0};
    snap.camera_orientation = (state.orientation * q_tilt).normalized();
    snap.camera_fov_deg     = preset.camera_fov_deg;
    snap.camera_tilt_deg    = preset.camera_tilt_deg;

    snap.rotor_radius_m    = preset.rotor_radius_m;
    snap.hub_radius_m      = preset.hub_radius_m;
    snap.hinge_offset_m    = preset.hinge_offset_m;
    const float mid_pitch  = 0.5f * (preset.pitch_root_rad + preset.pitch_tip_rad);
    snap.mean_chord_proj_m = preset.mean_chord_m * std::cos(mid_pitch);
    snap.num_blades        = preset.num_blades;

    for (int m = 0; m < fpv::kMaxMotors; ++m) {
        snap.rotor_hub_pos_body_m[m] = preset.motor_pos_body_m[m];
        snap.rotor_omega_rad_s[m]    = state.rotors.omega_rad_s[m];
        snap.rotor_psi0_rad[m]       = state.rotors.azimuth_rad[m];
        snap.rotor_tan_cone_angle[m] = std::tan(state.rotors.mean_beta_rad[m]);
        for (int b = 0; b < fpv::kMaxBladesPerRotor; ++b) {
            snap.blade_max_radius_m[m][b] = state.damage.surviving_radius_m[m][b];
            snap.blade_intact_mask[m][b]  = state.damage.intact_mask[m][b];
        }
    }

    snap.vbat_sag_v          = state.vbat_sag_v;
    snap.vbat_ocv_v          = state.vbat_ocv_v;
    snap.ibat_a              = state.ibat_a;
    snap.mah_drawn           = state.mah_drawn;
    snap.ground_effect_ratio = ground_effect_ratio;
    snap.elrs_rssi_dbm       = elrs_rssi;
    snap.elrs_lq_percent     = elrs_lq;
    snap.armed               = static_cast<uint8_t>(state.armed ? 1u : 0u);
    snap.crashed             = static_cast<uint8_t>(state.crashed ? 1u : 0u);
    snap.rewind_active       = rewind_active;
    snap.flight_mode         = static_cast<uint8_t>(state.flight_mode);
    snap.osd_enabled         = osd_enabled;
    snap.osd_cols            = static_cast<uint8_t>(fpv::shm::kOsdMaxCols);
    snap.osd_rows            = static_cast<uint8_t>(fpv::shm::kOsdMaxRows);
    snap.rf                  = rf;
    return snap;
}

void ComputeRotorProbeWorldPositions(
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
            const fpv::Vec3d p_world = state.pos_world_m + state.orientation.rotate(p_body);
            out_pos[m * fpv::kBemtStations + i] = fpv::ToVec3f(p_world);
        }
    }
}

struct DaemonRuntimeContext {
    fpv::sys::CcdTopology            topo{};
    fpv::SimPresetParams             preset{};
    DaemonCliConfig                  cli{};

    fpv::sys::ScopedPhysicsArena     arena;
    fpv::sys::ArenaLayout            arena_layout{};
    fpv::shm::ShmBridge              shm;
    fpv::daemon::AsyncBlackboxWriter bbl_writer;
    fpv::daemon::InstantRewindBuffer rewind_buf;
    fpv::audio::LiveAudioSink        live_audio;

    std::unique_ptr<fpv::world::JoltWorldCache>   jolt_cache;
    std::unique_ptr<fpv::world::SdfBrickCompiler> sdf_compiler;

    // Inter-core lock-free channels
    SpscQueue<ImuToFirmwareMsg, 64>       imu_to_fc_queue;
    SpscLatestBox<FirmwareMotorCmdMsg>    fc_to_hil_motors;
    SpscLatestBox<HostPilotInputMsg>      host_to_fc_pilot;
    SpscQueue<GamepadActionMsg, 16>       gamepad_to_hil_actions;
    SpscLatestBox<PoseToCcdMsg>           hil_to_ccd_pose;
    SpscLatestBox<CcdContactMsg>          ccd_to_hil_contact;
    SpscLatestBox<JoltGroundProbeMsg>     ccd_to_hil_ground;
    SpscQueue<AudioEmitMsg, 128>          hil_to_audio_queue;
    SpscLatestBox<GpuDispatchMsg>         hil_to_gpu_dispatch;
    SpscLatestBox<fpv::gpu::RotorWakeProbe64> gpu_to_hil_wake;
    SpscLatestBox<fpv::gpu::RfChannelState>   gpu_to_hil_rf;

    // Atomic lifecycle & runtime counters
    std::atomic<bool>     stop{false};
    std::atomic<bool>     sim_paused{false};
    std::atomic<bool>     gpu_init_done{false};
    std::atomic<uint64_t> audio_flush_epoch{0ULL};
    std::atomic<uint64_t> hil_substeps{0ULL};
    std::atomic<uint64_t> imu_frames{0ULL};
    std::atomic<uint64_t> fc_ticks{0ULL};
    std::atomic<uint64_t> ccd_sweeps{0ULL};
    std::atomic<uint64_t> chunks_ingested{0ULL};
    std::atomic<uint64_t> terrain_chunks_ingested{0ULL};
    std::atomic<double>   lowest_streamed_z_m{1.0e9};
    std::atomic<uint64_t> sdf_evict_epoch{0ULL};
    std::atomic<uint64_t> audio_frames_emitted{0ULL};
    std::atomic<uint64_t> gpu_steps{0ULL};
    std::atomic<uint64_t> shm_snapshots_published{0ULL};
    std::atomic<int32_t>  core8_observed_cpu{-1};
    std::atomic<int32_t>  core9_observed_cpu{-1};
    std::atomic<int32_t>  core10_observed_cpu{-1};
    std::atomic<int32_t>  core14_observed_cpu{-1};
    std::atomic<int32_t>  core15_observed_cpu{-1};
};

} // namespace

int main(int argc, char** argv) {
    DaemonCliConfig cli{};
    if (!ParseCli(argc, argv, cli)) {
        PrintUsage(argv[0]);
        return 1;
    }
    if (cli.show_help) {
        PrintUsage(argv[0]);
        return 0;
    }

    std::signal(SIGINT, HandleTerminationSignal);
    std::signal(SIGTERM, HandleTerminationSignal);

    auto ctx = std::make_unique<DaemonRuntimeContext>();
    ctx->cli = cli;

    // 1. Dynamic Dual-CCD L3 Topology Discovery (NEVER hardcodes logical CPU integers)
    ctx->topo = fpv::sys::DiscoverDualCcdTopology();
    std::printf("[libfpv-hetero-server] %s\n", fpv::sys::FormatTopologySummary(ctx->topo).c_str());

    // 2. Scalable Non-Pageable DDR5 Arena (8 GiB on >=64 GiB hosts; 3-tier fallback)
    fpv::sys::ArenaConfig arena_cfg{};
    arena_cfg.prefault_full_arena = false;
    if (!ctx->arena.allocate(arena_cfg)) {
        std::fprintf(stderr, "[libfpv-hetero-server] FATAL: failed to allocate scalable physics arena.\n");
        return 2;
    }
    ctx->arena_layout = ctx->arena.layout();
    std::printf("[libfpv-hetero-server] %s\n", fpv::sys::FormatArenaSummary(ctx->arena.get()).c_str());

    if (cli.print_topology) {
        return 0;
    }

    // 3. Load Canonical Quadcopter Preset & IMU/ELRS Overrides
    if (!fpv::aero::LoadNamedPreset(cli.preset_name, ctx->preset)) {
        std::fprintf(stderr, "[libfpv-hetero-server] Unknown preset '%s', falling back to 5.1in.\n",
                     cli.preset_name.c_str());
        ctx->preset = fpv::MakePreset51InchFreestyle();
    }
    if (cli.imu_override) {
        ctx->preset.imu_model = static_cast<uint32_t>(cli.imu_model);
    }
    if (cli.elrs_rate_hz >= 50u && cli.elrs_rate_hz <= 1000u) {
        ctx->preset.elrs_rate_hz = cli.elrs_rate_hz;
    }

    // 4. Bind Lock-Free 8 kHz Blackbox Ring & F9 Instant Rewind Ring inside DDR5 Arena
    const uint64_t bbl_pow2 = FloorPow2U64(ctx->arena_layout.blackbox_ring.size_bytes);
    if (ctx->arena_layout.blackbox_ring.ptr && bbl_pow2 >= 65536ULL) {
        ctx->bbl_writer.initExternal(ctx->arena_layout.blackbox_ring.ptr, bbl_pow2);
    } else {
        ctx->bbl_writer.initOwned(4ULL * 1024ULL * 1024ULL);
    }
    if (!cli.bbl_path.empty()) {
        if (!ctx->bbl_writer.startAsyncFileWriter(cli.bbl_path, 5u)) {
            std::fprintf(stderr, "[libfpv-hetero-server] WARNING: could not open Blackbox output '%s'\n",
                         cli.bbl_path.c_str());
        }
    }

    if (ctx->arena_layout.rewind_ring.ptr &&
        ctx->arena_layout.rewind_ring.size_bytes >= sizeof(fpv::daemon::RewindSnapshot) * 64u) {
        // Bound active rewind ring to 64 MiB (~8,000 snapshots @ 200 Hz = 40 s history) so init is instantaneous
        const std::size_t rewind_bytes =
            std::min<std::size_t>(ctx->arena_layout.rewind_ring.size_bytes, 64ULL << 20);
        ctx->rewind_buf.initExternal(ctx->arena_layout.rewind_ring.ptr, rewind_bytes, 200u);
    } else {
        ctx->rewind_buf.initOwned(2048u, 200u);
    }

    // 5. Open Lock-Free Zero-Copy Shared Memory Bridge (/dev/shm <-> Wine Z:\dev\shm)
    if (!ctx->shm.openServer(cli.shm_path, cli.unlink_shm_on_exit)) {
        std::fprintf(stderr, "[libfpv-hetero-server] FATAL: failed to open SHM server at '%s'\n",
                     cli.shm_path.c_str());
        return 3;
    }
    std::printf("[libfpv-hetero-server] SHM active at '%s' (preset=%s, simd=%s, audio_simd=%s)\n",
                ctx->shm.mappedPath().c_str(),
                ctx->preset.name,
                fpv::aero::GetActiveSimdBackendName(),
                fpv::audio::GetFarassatSimdBackendName());

    // 5b. Start non-blocking Linux PipeWire/PulseAudio playback sink for live sessions (muted until F7)
    ctx->sim_paused.store(cli.duration_ms == 0ULL, std::memory_order_release);
    if (cli.enable_audio && cli.duration_ms == 0ULL && ctx->shm.region()) {
        ctx->live_audio.SetMuted(true);
        fpv::audio::LiveAudioConfig acfg{};
        acfg.sample_rate_hz = ctx->shm.region()->audio_ring.sample_rate_hz ? ctx->shm.region()->audio_ring.sample_rate_hz : 48000u;
        if (ctx->live_audio.Start(&ctx->shm.region()->audio_ring, acfg)) {
            std::printf("[libfpv-hetero-server] Live Audio: %s\n", ctx->live_audio.BackendName().c_str());
        } else {
            std::printf("[libfpv-hetero-server] Live Audio: skipped (%s)\n", ctx->live_audio.BackendName().c_str());
        }
    }

    // 6. Initialize JoltPhysics 4 GiB LRU Cache (Core 10) & Async SdfMaterialBrick Compiler (Cores 11-13)
    const uint64_t jolt_budget = std::max<uint64_t>(
        256ULL << 20, ctx->arena_layout.jolt_sdf_lru.size_bytes);
    ctx->jolt_cache = std::make_unique<fpv::world::JoltWorldCache>(jolt_budget);

    fpv::world::SdfCompilerConfig sdf_cfg{};
    sdf_cfg.voxel_size_m   = 0.125f;
    sdf_cfg.worker_threads = 3u;
    ctx->sdf_compiler      = std::make_unique<fpv::world::SdfBrickCompiler>(sdf_cfg);

    // Seed an initial ground plane chunk so standalone hover always has solid ground
    {
        fpv::world::ChunkGeometryDesc ground_chunk{};
        ground_chunk.chunk_coord = {0, 0, 0};
        ground_chunk.version     = 1ULL;
        fpv::world::WorldBox ground_box{};
        ground_box.center       = {0.0f, 0.0f, -0.5f};
        ground_box.half_extents = {16.0f, 16.0f, 0.5f};
        ground_box.itu_mat_id   = static_cast<uint8_t>(fpv::gpu::ItuMaterialId::MediumDryGround);
        ground_chunk.boxes.push_back(ground_box);
        ctx->jolt_cache->InsertOrUpdateChunk(ground_chunk);
        ctx->sdf_compiler->SubmitChunkAsync(std::move(ground_chunk));
        ctx->sdf_compiler->WaitAllIdle();
    }

    // -------------------------------------------------------------------------
    // Thread: Core 9 (SMT0) — SimITL Firmware + 1 kHz HID + ExpressLRS Gate
    // -------------------------------------------------------------------------
    std::thread core9_thread([&]() {
        fpv::sys::RealtimeThreadGuard rt_guard;
        fpv::sys::PinRealtimeThreadToCcd1Role(fpv::sys::Ccd1Role::FirmwareElrsCore9, ctx->topo, &rt_guard);
        ctx->core9_observed_cpu.store(fpv::sys::GetCurrentLogicalCpu(), std::memory_order_relaxed);

        fpv::hil::SimitlAdapter simitl{};
        (void)simitl.BindAndGetVTable();
        const FpvImuModel imu_model =
            (ctx->preset.imu_model == 1u) ? FPV_IMU_BMI270_3P2KHZ : FPV_IMU_ICM42688P_8KHZ;
        simitl.Init(nullptr, imu_model, ctx->bbl_writer.ring());

        FpvElrsLinkModel elrs_link{};
        FpvElrsLinkInit(&elrs_link, ctx->preset.elrs_rate_hz, 0, 12000u, 0.0f, 0xE125500ULL);

        fpv::hil::RadioHidInput hid_radio{};
        bool hid_open = hid_radio.Open();
        if (hid_open) {
            std::printf("[libfpv-hetero-server] Core 9 RC Input: EdgeTX/ELRS USB HID '%s'\n",
                        hid_radio.DeviceInfo().product_name.c_str());
        }

        const float hover_duty_0_1 = PresetCalibratedHoverDuty(ctx->preset);
        const float hover_crsf_norm =
            fpv::hil::ComputeGamepadHoverNorm(hover_duty_0_1, simitl.GetPidConfig().motor_idle_0_1);

        fpv::hil::GamepadConfig gp_cfg{};
        gp_cfg.throttle_mode = ctx->cli.gamepad_linear
                                   ? fpv::hil::GamepadThrottleMode::LinearFull
                                   : fpv::hil::GamepadThrottleMode::CenterHover;
        gp_cfg.hover_norm    = hover_crsf_norm;
        gp_cfg.start_armed   = true;
        gp_cfg.start_mode    = ctx->cli.start_mode;
        gp_cfg.invert_roll   = ctx->cli.invert_roll;
        gp_cfg.invert_pitch  = ctx->cli.invert_pitch;
        gp_cfg.invert_yaw    = ctx->cli.invert_yaw;
        fpv::hil::GamepadInput gamepad(gp_cfg);
        bool gp_open = !hid_open && gamepad.Open();
        if (gp_open) {
            std::printf(
                "[libfpv-hetero-server] Core 9 RC Input: Gamepad '%s' (%s) | Mode 2 (%s, %s) — "
                "A/Start:Arm Y/LB:LEVEL/ACRO/3D B:Rewind X:Respawn\n",
                gamepad.DeviceName().c_str(),
                gamepad.DevicePath().c_str(),
                ctx->cli.gamepad_linear ? "Linear" : "CenterHover",
                fpv::hil::GamepadFlightModeName(gamepad.FlightMode()));
        } else if (!hid_open && ctx->cli.duration_ms == 0ULL) {
            std::printf(
                "[libfpv-hetero-server] Core 9 RC Input: waiting for EdgeTX HID / Gamepad hot-plug "
                "(RDR2 keyboard fallback active: W/S=Thr A/D=Yaw Arrows=Pitch/Roll Space=Arm Tab=LEVEL/ACRO/3D)\n");
        }

        // Default armed neutral hover command when no external controller or keyboard is active
        FpvCrsfPacket tx_pkt{};
        for (uint32_t c = 0; c < FPV_CRSF_CHANNEL_COUNT; ++c) {
            tx_pkt.ch_11bit[c] = FPV_CRSF_CHANNEL_MID;
        }
        tx_pkt.ch_11bit[2] = FpvFloatToCrsf11Bit(hover_crsf_norm);
        tx_pkt.ch_11bit[4] = FPV_CRSF_CHANNEL_MAX;         // AUX1 = Armed
        tx_pkt.ch_11bit[5] = (ctx->cli.start_mode == fpv::hil::GamepadFlightMode::Level)
                                 ? FPV_CRSF_CHANNEL_MAX : FPV_CRSF_CHANNEL_MIN;
        tx_pkt.ch_11bit[6] = (ctx->cli.start_mode == fpv::hil::GamepadFlightMode::Mode3D)
                                 ? FPV_CRSF_CHANNEL_MAX : FPV_CRSF_CHANNEL_MIN;
        tx_pkt.lq_percent  = 100u;
        tx_pkt.rf_mode     = FpvElrsRateToRfMode(ctx->preset.elrs_rate_hz);
        tx_pkt.rssi_dbm    = -52;
        tx_pkt.snr_db      = 11;
        tx_pkt.tx_power_mw = 100u;

        HostPilotInputMsg host_pilot{};
        uint64_t          last_host_pilot_seq = 0ULL;
        uint64_t next_hid_poll_ns = MonotonicNowNs();
        uint64_t next_hotplug_ns  = next_hid_poll_ns + 500000000ULL;
        uint64_t next_elrs_ns     = 1000000000ULL / std::max(1u, ctx->preset.elrs_rate_hz);
        uint64_t last_sim_time_ns = 0ULL;
        uint32_t last_reset_epoch = 0u;
        uint32_t empty_polls      = 0u;
        float    motors[4]        = {0.0f, 0.0f, 0.0f, 0.0f};
        uint64_t fc_tick_counter  = 0ULL;

        while (!ctx->stop.load(std::memory_order_acquire)) {
            const uint64_t now_ns = MonotonicNowNs();

            // Periodic non-blocking hot-plug scan (every 500 ms when no EdgeTX HID is attached)
            if (!hid_open && now_ns >= next_hotplug_ns) {
                next_hotplug_ns = now_ns + 500000000ULL;
                if (hid_radio.Open()) {
                    hid_open = true;
                    if (gp_open) {
                        gamepad.Close();
                        gp_open = false;
                    }
                    std::printf("[libfpv-hetero-server] Hot-plug: EdgeTX/ELRS USB HID '%s' active!\n",
                                hid_radio.DeviceInfo().product_name.c_str());
                } else if (!gp_open && gamepad.Open()) {
                    gp_open = true;
                    std::printf(
                        "[libfpv-hetero-server] Hot-plug: Gamepad '%s' (%s) active! [%s] "
                        "(A/Start:Arm Y/LB:LEVEL/ACRO/3D B:Rewind X:Respawn)\n",
                        gamepad.DeviceName().c_str(), gamepad.DevicePath().c_str(),
                        fpv::hil::GamepadFlightModeName(gamepad.FlightMode()));
                }
            }

            if (now_ns >= next_hid_poll_ns) {
                next_hid_poll_ns = now_ns + 1000000ULL; // 1 kHz input poll
                ctx->host_to_fc_pilot.tryRead(host_pilot, last_host_pilot_seq);

                const uint8_t lq_now = FpvElrsGetLinkQualityPercent(&elrs_link);
                const uint8_t rf_mod = FpvElrsRateToRfMode(ctx->preset.elrs_rate_hz);

                if (hid_open) {
                    hid_radio.PollOnce();
                    hid_radio.FillCrsfPacket(&tx_pkt, lq_now, rf_mod, tx_pkt.rssi_dbm, tx_pkt.snr_db, tx_pkt.tx_power_mw);
                } else if (gp_open) {
                    fpv::hil::GamepadPilotActions gact{};
                    if (gamepad.PollOnce(&gact)) {
                        gamepad.FillCrsfPacket(&tx_pkt, lq_now, rf_mod, tx_pkt.rssi_dbm, tx_pkt.snr_db, tx_pkt.tx_power_mw);
                        if (gact.arm_toggled) {
                            std::printf("[libfpv-hetero-server] Gamepad -> %s\n",
                                        gamepad.IsArmed() ? "ARMED" : "DISARMED");
                        }
                        if (gact.mode_changed) {
                            std::printf("[libfpv-hetero-server] Gamepad -> Flight Mode: %s\n",
                                        fpv::hil::GamepadFlightModeName(gact.active_mode));
                        }
                        if (gact.rewind_edge_down) ctx->gamepad_to_hil_actions.tryPush(GamepadActionMsg{1u});
                        if (gact.rewind_edge_up)   ctx->gamepad_to_hil_actions.tryPush(GamepadActionMsg{2u});
                        if (gact.respawn_pressed)  ctx->gamepad_to_hil_actions.tryPush(GamepadActionMsg{3u});
                        if (gact.overlay_pressed)  ctx->gamepad_to_hil_actions.tryPush(GamepadActionMsg{4u});
                    } else {
                        gp_open = false;
                        std::printf("[libfpv-hetero-server] Gamepad disconnected — waiting for reconnect / keyboard\n");
                    }
                } else if (host_pilot.active != 0u) {
                    for (uint32_t c = 0; c < FPV_CRSF_CHANNEL_COUNT; ++c) {
                        tx_pkt.ch_11bit[c] = FPV_CRSF_CHANNEL_MID;
                    }
                    for (int a = 0; a < 4; ++a) {
                        tx_pkt.ch_11bit[a] = fpv::hil::NormalizedToCrsf11Bit(host_pilot.axes_aetr[a]);
                    }
                    tx_pkt.ch_11bit[4] = (host_pilot.buttons & fpv::shm::kPilotBtnArmed)
                                             ? FPV_CRSF_CHANNEL_MAX
                                             : FPV_CRSF_CHANNEL_MIN;
                    tx_pkt.ch_11bit[5] = (host_pilot.buttons & fpv::shm::kPilotBtnAngleMode)
                                             ? FPV_CRSF_CHANNEL_MAX
                                             : FPV_CRSF_CHANNEL_MIN;
                    tx_pkt.ch_11bit[6] = (host_pilot.buttons & fpv::shm::kPilotBtn3DMode)
                                             ? FPV_CRSF_CHANNEL_MAX
                                             : FPV_CRSF_CHANNEL_MIN;
                    tx_pkt.ch_11bit[7] = (host_pilot.buttons & fpv::shm::kPilotBtnTurtle)
                                             ? FPV_CRSF_CHANNEL_MAX
                                             : FPV_CRSF_CHANNEL_MIN;
                }
            }

            ImuToFirmwareMsg msg{};
            if (!ctx->imu_to_fc_queue.tryPop(msg)) {
                ++empty_polls;
                if (ctx->sim_paused.load(std::memory_order_relaxed) || empty_polls >= 32u) {
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                } else {
                    std::this_thread::yield();
                }
                continue;
            }
            empty_polls = 0u;

            // Resync asynchronous ExpressLRS arrival clock immediately on Launch/Respawn/Rewind
            // so backward sim_time_ns jumps NEVER stall CRSF updates waiting for an old timestamp!
            const uint64_t base_period_ns = 1000000000ULL / std::max(1u, ctx->preset.elrs_rate_hz);
            if (msg.reset_epoch != last_reset_epoch ||
                msg.sim_time_ns < last_sim_time_ns ||
                next_elrs_ns > msg.sim_time_ns + base_period_ns * 4ULL ||
                msg.sim_time_ns > next_elrs_ns + base_period_ns * 4ULL) {
                last_reset_epoch = msg.reset_epoch;
                next_elrs_ns     = msg.sim_time_ns;
            }
            last_sim_time_ns = msg.sim_time_ns;

            // Asynchronous ExpressLRS CRSF arrival gating on exact simulation clock
            if (msg.sim_time_ns >= next_elrs_ns) {
                const int32_t  jitter_ns      = FpvElrsSampleJitterDeltaNs(&elrs_link);
                const bool     survived       = FpvElrsSamplePacketSurvival(&elrs_link, msg.force_rf_drop != 0u);
                tx_pkt.lq_percent             = FpvElrsGetLinkQualityPercent(&elrs_link);
                tx_pkt.rssi_dbm               = msg.rf_rssi_dbm;
                simitl.DeliverCrsfFrame(&tx_pkt, !survived);
                int64_t step_ns = static_cast<int64_t>(base_period_ns) + static_cast<int64_t>(jitter_ns);
                if (step_ns < 100000LL) step_ns = 100000LL;
                next_elrs_ns += static_cast<uint64_t>(step_ns);
            }

            simitl.AdvanceClockUs(msg.delta_us);
            simitl.InjectImuSample(msg.gyro_aaf_dps, msg.acc_aaf_g,
                                   msg.vbat_sag_v, msg.vbat_ocv_v, msg.ibat_a, msg.erpm);
            simitl.RunSchedulerTick(motors);
            ++fc_tick_counter;
            ctx->fc_ticks.fetch_add(1ULL, std::memory_order_relaxed);

            const auto& st = simitl.GetStats();
            FirmwareMotorCmdMsg out_cmd{};
            out_cmd.fc_tick       = fc_tick_counter;
            for (int m = 0; m < fpv::kMaxMotors; ++m) out_cmd.motors[m] = motors[m];
            out_cmd.armed         = st.armed ? 1u : 0u;
            out_cmd.failsafe      = st.failsafe_active ? 1u : 0u;
            out_cmd.flight_mode   = st.turtle_mode_active ? 3u
                                    : (st.mode_3d_active ? 2u
                                       : (st.angle_mode_active ? 1u : 0u));
            out_cmd.elrs_lq       = tx_pkt.lq_percent;
            out_cmd.elrs_rssi_dbm = tx_pkt.rssi_dbm;
            for (int c = 0; c < 4; ++c) {
                out_cmd.rc_cmd[c] = static_cast<int16_t>(static_cast<int32_t>(tx_pkt.ch_11bit[c]) - 992);
            }
            ctx->fc_to_hil_motors.publish(out_cmd);
        }

        if (gp_open) gamepad.Close();
        if (hid_open) hid_radio.Close();
        simitl.Shutdown();
    });

    // -------------------------------------------------------------------------
    // Thread: Core 10 (SMT0) — 32 kHz JoltPhysics Swept Blade-Tip & Duct CCD
    // -------------------------------------------------------------------------
    std::thread core10_thread([&]() {
        fpv::sys::RealtimeThreadGuard rt_guard;
        fpv::sys::PinRealtimeThreadToCcd1Role(fpv::sys::Ccd1Role::JoltSweptCcdCore10, ctx->topo, &rt_guard);
        ctx->core10_observed_cpu.store(fpv::sys::GetCurrentLogicalCpu(), std::memory_order_relaxed);

        fpv::world::RotorSweepInput rotor_in{};
        fpv::world::JoltWorldCache::PopulateRotorInputFromPreset(ctx->preset, rotor_in);
        fpv::world::WhoopDuctSweepInput duct_in{};
        fpv::world::JoltWorldCache::PopulateDuctInputFromPreset(ctx->preset, duct_in);

        uint64_t last_pose_seq = 0ULL;
        uint64_t contact_epoch = 0ULL;

        while (!ctx->stop.load(std::memory_order_acquire)) {
            PoseToCcdMsg pose{};
            if (!ctx->hil_to_ccd_pose.tryRead(pose, last_pose_seq)) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
                continue;
            }

            rotor_in.pos_prev_world = pose.pos_prev_world;
            rotor_in.pos_curr_world = pose.pos_curr_world;
            rotor_in.quat_prev      = pose.quat_prev;
            rotor_in.quat_curr      = pose.quat_curr;
            rotor_in.vel_world      = pose.vel_world;
            rotor_in.omega_body     = pose.omega_body;
            for (int m = 0; m < fpv::kMaxMotors; ++m) {
                rotor_in.omega_rad_s[m]  = pose.omega_rad_s[m];
                rotor_in.psi_prev_rad[m] = pose.psi_prev_rad[m];
                rotor_in.psi_curr_rad[m] = pose.psi_curr_rad[m];
            }

            fpv::BladeDamageState dmg = pose.current_damage;
            const auto r_res          = ctx->jolt_cache->SweepRotors32kHz(rotor_in, dmg);
            ctx->ccd_sweeps.fetch_add(1ULL, std::memory_order_relaxed);

            CcdContactMsg c_msg{};
            c_msg.updated_damage = dmg;
            c_msg.impulse_world  = r_res.total_impulse_world;
            c_msg.torque_world   = r_res.total_torque_world;
            for (int m = 0; m < fpv::kMaxMotors; ++m) {
                c_msg.rotor_delta_omega[m] = r_res.rotor_delta_omega[m];
            }
            c_msg.damage_changed = (dmg.damage_epoch != pose.current_damage.damage_epoch) ? 1u : 0u;
            c_msg.had_contact    = r_res.any_hit ? 1u : 0u;

            if (ctx->preset.has_duct != 0u) {
                duct_in.pos_prev_world = pose.pos_prev_world;
                duct_in.pos_curr_world = pose.pos_curr_world;
                duct_in.quat_prev      = pose.quat_prev;
                duct_in.quat_curr      = pose.quat_curr;
                duct_in.vel_world      = pose.vel_world;
                duct_in.omega_body     = pose.omega_body;
                const auto d_res       = ctx->jolt_cache->SweepWhoopDucts32kHz(duct_in);
                if (d_res.any_contact) {
                    c_msg.had_contact   = 1u;
                    c_msg.impulse_world += d_res.total_impulse_world;
                    c_msg.torque_world  += d_res.total_torque_world;
                }
            }

            if (c_msg.had_contact || c_msg.damage_changed) {
                auto sanitize_vec3 = [](fpv::Vec3f& v) noexcept {
                    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
                        v = {0.0f, 0.0f, 0.0f};
                    }
                };
                sanitize_vec3(c_msg.impulse_world);
                sanitize_vec3(c_msg.torque_world);
                for (int m = 0; m < fpv::kMaxMotors; ++m) {
                    if (!std::isfinite(c_msg.rotor_delta_omega[m])) {
                        c_msg.rotor_delta_omega[m] = 0.0f;
                    }
                }
                c_msg.epoch = ++contact_epoch;
                ctx->ccd_to_hil_contact.publish(c_msg);
            }

            // Downward Jolt terrain probe directly under quad so Core 8 tracks real ground elevation
            // accurately across canyons/hills for crash auto-cut and Farassat 1A ground reflections
            const auto g_hit = ctx->jolt_cache->QueryTerrainHeight(
                static_cast<float>(pose.pos_curr_world.x),
                static_cast<float>(pose.pos_curr_world.y),
                static_cast<float>(pose.pos_curr_world.z) + 0.15f,
                30.0f);
            JoltGroundProbeMsg g_msg{};
            if (g_hit.hit && std::isfinite(g_hit.height_z_m) &&
                static_cast<double>(g_hit.height_z_m) <= pose.pos_curr_world.z + 0.05) {
                g_msg.valid      = 1u;
                g_msg.ground_z_m = g_hit.height_z_m;
            }
            ctx->ccd_to_hil_ground.publish(g_msg);
        }
    });

    // -------------------------------------------------------------------------
    // Thread: Cores 11-13 — SHM 32m Collision Chunk Ingest -> Jolt & SDF Compiler
    // -------------------------------------------------------------------------
    std::thread cores11_13_thread([&]() {
        fpv::sys::PinRealtimeThreadToCcd1Role(fpv::sys::Ccd1Role::MeshSdfWorkerPool, ctx->topo, nullptr);
        fpv::shm::ShmCollisionChunkMsg chunk_msg{};

        while (!ctx->stop.load(std::memory_order_acquire)) {
            if (ctx->shm.popCollisionChunk(chunk_msg)) {
                ctx->jolt_cache->IngestShmChunk(chunk_msg);
                if ((chunk_msg.flags & fpv::shm::kChunkFlagEvict) != 0u) {
                    ctx->sdf_compiler->EvictChunkBricks(chunk_msg.chunk_coord_32m);
                    ctx->sdf_evict_epoch.fetch_add(1ULL, std::memory_order_release);
                } else {
                    const uint32_t n_tris = std::min(chunk_msg.num_triangles, fpv::shm::kMaxChunkTriangles);
                    const uint32_t n_box  = std::min(chunk_msg.num_boxes, fpv::shm::kMaxChunkBoxes);
                    if (n_tris > 0u || n_box > 0u) {
                        double chunk_min_z = 1.0e9;
                        for (uint32_t ti = 0u; ti < n_tris; ++ti) {
                            const auto& tri = chunk_msg.triangles[ti];
                            if (std::isfinite(tri.v0.z)) chunk_min_z = std::min(chunk_min_z, static_cast<double>(tri.v0.z));
                            if (std::isfinite(tri.v1.z)) chunk_min_z = std::min(chunk_min_z, static_cast<double>(tri.v1.z));
                            if (std::isfinite(tri.v2.z)) chunk_min_z = std::min(chunk_min_z, static_cast<double>(tri.v2.z));
                        }
                        for (uint32_t bi = 0u; bi < n_box; ++bi) {
                            const auto& bx = chunk_msg.boxes[bi];
                            const double bz = static_cast<double>(bx.center_world_m.z) -
                                              std::fabs(static_cast<double>(bx.half_extents_m.z));
                            if (std::isfinite(bz)) chunk_min_z = std::min(chunk_min_z, bz);
                        }
                        if (chunk_min_z < 1.0e8) {
                            double prev = ctx->lowest_streamed_z_m.load(std::memory_order_relaxed);
                            while (chunk_min_z < prev &&
                                   !ctx->lowest_streamed_z_m.compare_exchange_weak(
                                       prev, chunk_min_z, std::memory_order_release, std::memory_order_relaxed)) {}
                        }
                        ctx->terrain_chunks_ingested.fetch_add(1ULL, std::memory_order_release);
                    }
                    ctx->sdf_compiler->SubmitShmChunkAsync(chunk_msg);
                }
                ctx->chunks_ingested.fetch_add(1ULL, std::memory_order_relaxed);
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(500));
            }
        }
    });

    // -------------------------------------------------------------------------
    // Thread: Core 14 — 64 kHz -> 48 kHz Farassat 1A Stereo Aeroacoustics DSP
    // -------------------------------------------------------------------------
    std::thread core14_thread([&]() {
        fpv::sys::RealtimeThreadGuard rt_guard;
        fpv::sys::PinRealtimeThreadToCcd1Role(fpv::sys::Ccd1Role::FarassatAudioCore14, ctx->topo, &rt_guard);
        ctx->core14_observed_cpu.store(fpv::sys::GetCurrentLogicalCpu(), std::memory_order_relaxed);

        auto synth = std::make_unique<fpv::audio::Farassat1ASynthesizer>();
        fpv::audio::InitFarassat1A(*synth);

        auto emit_msg = std::make_unique<AudioEmitMsg>();
        std::vector<float> silence_lr(512u * 2u, 0.0f);
        uint64_t local_audio_epoch = 0ULL;
        bool     has_prefetched    = false;

        while (!ctx->stop.load(std::memory_order_acquire)) {
            const uint64_t target_ep = ctx->audio_flush_epoch.load(std::memory_order_acquire);
            if (target_ep != local_audio_epoch) {
                has_prefetched = false;
                while (ctx->hil_to_audio_queue.tryPop(*emit_msg)) {
                    if (emit_msg->audio_epoch >= target_ep) {
                        has_prefetched = true;
                        break;
                    }
                }
                // Reset Farassat 1A ring & dipole history cleanly so teleport/unpause never emits
                // a dF/dt impulse pop or stale pre-pause audio blip
                fpv::audio::InitFarassat1A(*synth);
                if (auto* shm_region = ctx->shm.region()) {
                    (void)fpv::shm::ShmAudioWrite(shm_region->audio_ring, silence_lr.data(), 512u);
                }
                local_audio_epoch = target_ep;
            }

            if (!has_prefetched) {
                if (!ctx->hil_to_audio_queue.tryPop(*emit_msg)) {
                    std::this_thread::sleep_for(std::chrono::microseconds(100));
                    continue;
                }
            } else {
                has_prefetched = false;
            }
            if (emit_msg->audio_epoch < local_audio_epoch) {
                continue;
            }
            const uint32_t reps = std::clamp(emit_msg->substeps_to_emit, 1u, 20u);
            // Smoothly interpolate rotor azimuth across all 64 kHz sub-steps inside this IMU frame!
            // Without per-substep phase advancement, Farassat 1A's 64 kHz finite-difference dF/dt
            // sees an 8x step followed by 7 zeros -> harsh 8 kHz impulse static.
            fpv::DroneState6DOF sub_state = emit_msg->state;
            const double end_psi[fpv::kMaxMotors] = {
                emit_msg->state.rotors.azimuth_rad[0],
                emit_msg->state.rotors.azimuth_rad[1],
                emit_msg->state.rotors.azimuth_rad[2],
                emit_msg->state.rotors.azimuth_rad[3]
            };
            const fpv::Vec3d end_pos = emit_msg->state.pos_world_m;
            const fpv::Vec3d vel_w   = emit_msg->state.vel_world_mps;
            for (uint32_t r = 0; r < reps; ++r) {
                const double back_steps = static_cast<double>(reps - 1u - r);
                const double back_dt    = back_steps * fpv::kMasterPhysicsDt;
                sub_state.pos_world_m   = end_pos - vel_w * back_dt;
                for (int m = 0; m < fpv::kMaxMotors; ++m) {
                    double psi = std::fmod(end_psi[m] - static_cast<double>(emit_msg->state.rotors.omega_rad_s[m]) * back_dt,
                                           fpv::kTwoPi);
                    if (psi < 0.0) psi += fpv::kTwoPi;
                    sub_state.rotors.azimuth_rad[m] = static_cast<float>(psi);
                }
                fpv::audio::StepFarassat1A_64kHz(
                    *synth, sub_state, ctx->preset, emit_msg->rotors, emit_msg->observer);
            }
            if (auto* shm_region = ctx->shm.region()) {
                const std::size_t drained =
                    fpv::audio::FarassatDrainToShmRing(*synth, shm_region->audio_ring, 1024u);
                if (drained > 0u) {
                    ctx->audio_frames_emitted.fetch_add(drained, std::memory_order_relaxed);
                }
            }
        }
    });

    // -------------------------------------------------------------------------
    // Thread: Core 15 — RTX 5070 8-SM Green Context CUDA Graph Dispatcher & Heartbeat
    // -------------------------------------------------------------------------
    std::thread core15_thread([&]() {
        fpv::sys::RealtimeThreadGuard rt_guard;
        fpv::sys::PinRealtimeThreadToCcd1Role(fpv::sys::Ccd1Role::GpuDispatcherCore15, ctx->topo, &rt_guard);
        ctx->core15_observed_cpu.store(fpv::sys::GetCurrentLogicalCpu(), std::memory_order_relaxed);

#if defined(REALDRONE_HAS_CUDA)
        fpv::gpu::GpuCfdEngine gpu_engine{};
        bool                   gpu_ready = false;
        if (ctx->cli.enable_cuda) {
            fpv::gpu::GpuCfdConfig gcfg{};
            gcfg.outer_tier        = ctx->cli.outer_tier;
            gcfg.initial_drone_pos = {0.0f, 0.0f, 1.5f};
            gcfg.initial_pilot_pos = {0.0f, -6.0f, 1.65f};
            gcfg.brick_voxel_size_m = ctx->sdf_compiler->VoxelSize();
            gcfg.enable_outer_grid = true;
            gcfg.enable_rf_solver  = true;

            if (gpu_engine.initialize(gcfg)) {
                gpu_ready = true;
                const auto hw = gpu_engine.hardwareInfo();
                std::printf(
                    "[libfpv-hetero-server] Core 15 GPU: %s (sm_%d%d), TotalSMs=%u, GreenCtx=%s(%u SMs, Host=%u SMs), "
                    "L2Pin=%s(%.1f MiB), StaticVRAM=%.1f MiB\n",
                    hw.device_name, hw.compute_major, hw.compute_minor, hw.total_device_sms,
                    hw.owns_green_ctx ? "YES" : "FALLBACK", hw.green_ctx_sms, hw.host_game_sms_remaining,
                    hw.l2_pinning_active ? "YES" : "NO",
                    static_cast<double>(hw.l2_persisting_set_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(hw.static_vram_arena_bytes) / (1024.0 * 1024.0));
            } else {
                std::fprintf(stderr, "[libfpv-hetero-server] Core 15 GPU init skipped: %s\n",
                             gpu_engine.lastError().c_str());
            }
        }
        std::vector<fpv::gpu::SdfMaterialBrick> dirty_batch(256u);
#endif
        ctx->gpu_init_done.store(true, std::memory_order_release);

        uint64_t last_dispatch_seq = 0ULL;
        uint32_t last_reset_epoch  = 0u;
        uint64_t last_evict_epoch  = 0ULL;
        bool     initial_brick_sync = true;
        uint64_t next_hb_ns        = MonotonicNowNs();

        while (!ctx->stop.load(std::memory_order_acquire)) {
            const uint64_t now_ns = MonotonicNowNs();
            if (now_ns >= next_hb_ns) {
                ctx->shm.updateDaemonHeartbeat(now_ns);
                next_hb_ns = now_ns + 5000000ULL; // 200 Hz daemon heartbeat
            }

            GpuDispatchMsg dmsg{};
            if (!ctx->hil_to_gpu_dispatch.tryRead(dmsg, last_dispatch_seq)) {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
                continue;
            }

#if defined(REALDRONE_HAS_CUDA)
            if (gpu_ready) {
                if (dmsg.reset_flow_epoch != last_reset_epoch) {
                    last_reset_epoch = dmsg.reset_flow_epoch;
                    gpu_engine.resetFlowField(dmsg.drone_pos_world, dmsg.ambient_wind_mps);
                }

                // Drain all dirty notifications & check eviction epoch; because stepInner4kHz
                // flips the double-buffered GPU bank and indexes ONLY the uploaded slice as the
                // complete active atlas, publish the full Morton-sorted active snapshot whenever
                // chunks are added, updated, or evicted.
                bool need_brick_sync = initial_brick_sync;
                initial_brick_sync   = false;
                while (ctx->sdf_compiler->DrainDirtyBricksForDma(
                           dirty_batch.data(), static_cast<uint32_t>(dirty_batch.size())) > 0u) {
                    need_brick_sync = true;
                }
                const uint64_t cur_evict_epoch = ctx->sdf_evict_epoch.load(std::memory_order_acquire);
                if (cur_evict_epoch != last_evict_epoch) {
                    last_evict_epoch = cur_evict_epoch;
                    need_brick_sync  = true;
                }

                fpv::world::MortonBrickHashTable active_atlas;
                const fpv::gpu::SdfMaterialBrick* upload_ptr   = nullptr;
                uint32_t                          upload_count = 0u;
                if (need_brick_sync) {
                    active_atlas = ctx->sdf_compiler->BuildHashTableSnapshot();
                    if (active_atlas.BrickCount() > 0u) {
                        upload_ptr   = active_atlas.Bricks().data();
                        upload_count = static_cast<uint32_t>(
                            std::min<std::size_t>(active_atlas.BrickCount(), fpv::gpu::kSdfBricksPerBank));
                    } else {
                        // All chunks evicted -> explicitly clear the active GPU brick bank
                        gpu_engine.uploadSdfBricks(nullptr, 0u, false);
                    }
                }

                gpu_engine.setAntennaDirections(dmsg.drone_ant_dir_world, fpv::Vec3f{0.0f, 0.0f, 1.0f});

                fpv::gpu::RotorWakeProbe64 probe_out{};
                fpv::gpu::RfChannelState   rf_out{};
                if (gpu_engine.stepInner4kHz(
                        dmsg.drone_pos_world,
                        dmsg.pilot_pos_world,
                        dmsg.ambient_wind_mps,
                        &dmsg.splat,
                        dmsg.probe_pos_world,
                        &probe_out,
                        &rf_out,
                        upload_ptr,
                        upload_count,
                        true))
                {
                    ctx->gpu_to_hil_wake.publish(probe_out);
                    if (rf_out.active_rays > 0u) {
                        ctx->gpu_to_hil_rf.publish(rf_out);
                    }
                    ctx->gpu_steps.fetch_add(1ULL, std::memory_order_relaxed);
                }
            }
#else
            (void)last_reset_epoch;
            (void)last_evict_epoch;
            (void)initial_brick_sync;
#endif
        }

#if defined(REALDRONE_HAS_CUDA)
        if (gpu_ready) {
            gpu_engine.shutdown();
        }
#endif
    });

    // Wait until Core 15 finishes GPU Green Context init before launching Core 8 realtime flight loop
    while (!ctx->gpu_init_done.load(std::memory_order_acquire) &&
           !ctx->stop.load(std::memory_order_acquire)) {
        if (g_signal_stop.load(std::memory_order_acquire)) {
            ctx->stop.store(true, std::memory_order_release);
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    // -------------------------------------------------------------------------
    // Thread: Core 8 (SMT0) — Master 8 kHz x 8 = 64 kHz HIL Loop
    // -------------------------------------------------------------------------
    std::thread core8_thread([&]() {
        fpv::sys::RealtimeThreadGuard rt_guard;
        fpv::sys::PinRealtimeThreadToCcd1Role(fpv::sys::Ccd1Role::MasterHilCore8, ctx->topo, &rt_guard);
        ctx->core8_observed_cpu.store(fpv::sys::GetCurrentLogicalCpu(), std::memory_order_relaxed);

        fpv::aero::QuadPhysicsEngine64kHz phys{};
        fpv::aero::InitQuadPhysicsEngine(phys, ctx->preset, fpv::Vec3d{0.0, 0.0, 1.5}, 1.0);
        phys.enable_ground_plane = true;
        phys.ground_z_m          = 0.0;
        phys.state.armed         = 1u;

        const uint32_t substeps_per_frame =
            (ctx->preset.imu_model == 1u) ? 20u : 8u;
        const uint64_t frame_period_ns = static_cast<uint64_t>(substeps_per_frame) * fpv::kMasterPhysicsStepNs;

        fpv::Vec3f pilot_pos_world{0.0f, -6.0f, 1.65f};
        fpv::Vec3f ambient_wind_mps{0.0f, 0.0f, 0.0f};
        // In live interactive mode (--duration-ms == 0), stay quietly paused & muted until
        // the host game sends LaunchDrone (F7) so props don't spin up before the game loads!
        bool       paused           = (ctx->cli.duration_ms == 0ULL);
        ctx->sim_paused.store(paused, std::memory_order_release);
        uint8_t    osd_enabled      = 1u;
        uint8_t    rewind_active    = 0u;
        uint32_t   link_mode        = 0u;
        uint32_t   reset_flow_epoch = 0u;
        uint32_t   sim_reset_epoch  = 0u;
        uint64_t   active_audio_epoch = ctx->audio_flush_epoch.load(std::memory_order_acquire);
        uint64_t   terrain_chunks_at_launch = 0ULL;
        double     launch_z_m       = 1.5;

        FirmwareMotorCmdMsg latest_cmd{};
        for (int m = 0; m < fpv::kMaxMotors; ++m) latest_cmd.motors[m] = 0.25f;
        latest_cmd.elrs_lq       = 100u;
        latest_cmd.elrs_rssi_dbm = -52;
        uint64_t last_cmd_seq    = 0ULL;

        CcdContactMsg      latest_contact{};
        uint64_t           last_contact_seq = 0ULL;
        JoltGroundProbeMsg latest_jolt_ground{};
        bool               has_jolt_ground = false;
        uint64_t           last_ground_seq = 0ULL;

        fpv::gpu::RotorWakeProbe64 latest_wake{};
        bool                       has_wake = false;
        uint64_t                   last_wake_seq = 0ULL;

        fpv::gpu::RfChannelState latest_rf{};
        latest_rf.sinr_db          = 38.0f;
        latest_rf.rssi_dbm         = -52.0f;
        latest_rf.link_quality_0_1 = 1.0f;
        latest_rf.active_rays      = fpv::gpu::kRfRayCount;
        uint64_t last_rf_seq       = 0ULL;

        auto audio_msg_buf = std::make_unique<AudioEmitMsg>();
        uint64_t frame_counter        = 0ULL;
        uint64_t crash_tumble_ns      = 0ULL;
        uint64_t jolt_contact_hold_ns = 0ULL;
        float    osd_ibat_lpf_a       = static_cast<float>(phys.battery.quiescent_load_a);

        auto flush_audio = [&]() noexcept {
            active_audio_epoch = ctx->audio_flush_epoch.fetch_add(1ULL, std::memory_order_acq_rel) + 1ULL;
        };

        auto reset_flight_state = [&](const fpv::Vec3d& spawn_pos,
                                      const fpv::Quatd& spawn_orient,
                                      bool clear_rewind) noexcept {
            const float saved_rho = phys.air_density_kgm3;
            fpv::aero::InitQuadPhysicsEngine(phys, ctx->preset, spawn_pos, 1.0);
            if (saved_rho > 0.2f && saved_rho < 3.0f) {
                phys.air_density_kgm3 = saved_rho;
            }
            phys.state.orientation = (spawn_orient.normSq() > 0.01)
                                         ? spawn_orient.normalized()
                                         : fpv::Quatd::Identity();
            phys.enable_ground_plane = true;
            launch_z_m               = spawn_pos.z;
            phys.ground_z_m          = launch_z_m - 1.30;
            terrain_chunks_at_launch = ctx->terrain_chunks_ingested.load(std::memory_order_acquire);
            ctx->lowest_streamed_z_m.store(1.0e9, std::memory_order_release);
            phys.state.armed         = 1u;
            phys.state.crashed       = 0u;
            phys.state.flight_mode   = latest_cmd.flight_mode;
            crash_tumble_ns          = 0ULL;
            jolt_contact_hold_ns     = 0ULL;
            osd_ibat_lpf_a           = static_cast<float>(phys.battery.quiescent_load_a);
            rewind_active            = 0u;
            has_wake                 = false;
            has_jolt_ground          = false;
            latest_jolt_ground       = {};
            if (clear_rewind) {
                ctx->rewind_buf.clear();
            }
            ++reset_flow_epoch;
            ++sim_reset_epoch;
            flush_audio();
        };

        auto apply_rewind = [&](double seconds_back) noexcept {
            fpv::daemon::RewindSnapshot rewound{};
            if (!ctx->rewind_buf.rewindBySeconds(seconds_back, rewound)) {
                return;
            }
            phys.state                = rewound.state;
            // Critical: resync reported_imu_time_us so StepQuadImuFrame never underflows delta_us!
            phys.reported_imu_time_us = phys.state.sim_time_ns / 1000ULL;

            // Resync powertrain (SoC, mAh, polarization RC, shaft speeds) from rewound telemetry
            const double cap_mah          = std::max(1.0, phys.battery.capacity_ah * 1000.0);
            phys.powertrain.mah_drawn     = std::max(0.0, static_cast<double>(rewound.state.mah_drawn));
            phys.powertrain.soc_0_1       = std::clamp(1.0 - phys.powertrain.mah_drawn / cap_mah, 0.0, 1.0);
            phys.powertrain.v_p1_v        = 0.0;
            phys.powertrain.v_p2_v        = 0.0;
            phys.powertrain.v_ocv_pack_v  = static_cast<double>(rewound.state.vbat_ocv_v);
            phys.powertrain.v_bus_v       = static_cast<double>(rewound.state.vbat_sag_v);
            phys.powertrain.i_pack_a      = static_cast<double>(rewound.state.ibat_a);
            for (int m = 0; m < fpv::kMaxMotors; ++m) {
                const double s_dir = static_cast<double>(phys.powertrain.spin_dir[m]);
                phys.powertrain.omega_mag_rad_s[m]  = s_dir * static_cast<double>(rewound.state.rotors.omega_rad_s[m]);
                phys.powertrain.omega_dot_rad_s2[m] = 0.0;
                phys.powertrain.phase_current_a[m]  = 0.0;
                phys.powertrain.bus_current_a[m]    = 0.0;
                fpv::aero::SyncDamageFromState(phys.rotors[m], m, phys.state.damage);
                fpv::aero::ExportDamageMassProps(phys.rotors[m], m, phys.state.damage);
            }
            phys.last_damage_epoch = phys.state.damage.damage_epoch;
            fpv::aero::InitVirtualImu(phys.imu, fpv::aero::MakeImuConfigFromPreset(ctx->preset));

            latest_wake          = rewound.wake_probe;
            latest_rf            = rewound.rf_state;
            latest_rf.link_mode  = link_mode;
            phys.state.crashed   = 0u;
            crash_tumble_ns      = 0ULL;
            jolt_contact_hold_ns = 0ULL;
            osd_ibat_lpf_a       = std::max(static_cast<float>(phys.battery.quiescent_load_a), rewound.state.ibat_a);
            rewind_active        = 1u;
            ++reset_flow_epoch;
            ++sim_reset_epoch;
            flush_audio();
        };

        const auto run_start_tp = SteadyClock::now();
        auto       next_tick_tp = run_start_tp;

        while (!ctx->stop.load(std::memory_order_acquire)) {
            if (ctx->cli.duration_ms > 0ULL) {
                const auto elapsed_ms = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        SteadyClock::now() - run_start_tp).count());
                if (elapsed_ms >= ctx->cli.duration_ms) {
                    ctx->stop.store(true, std::memory_order_release);
                    break;
                }
            }

            // 1. Poll host environment & hotkeys from SHM
            fpv::shm::ShmHostEnvInput env{};
            if (ctx->shm.readLatestHostEnv(env)) {
                pilot_pos_world  = fpv::ToVec3f(env.pilot_pos_world_m);
                ambient_wind_mps = env.ambient_wind_world_mps;
                if (env.air_density_kgm3 > 0.2f && env.air_density_kgm3 < 3.0f) {
                    phys.air_density_kgm3 = env.air_density_kgm3;
                }
                HostPilotInputMsg hp{};
                hp.active  = env.pilot_input_active;
                hp.buttons = env.pilot_buttons;
                for (int a = 0; a < 4; ++a) hp.axes_aetr[a] = env.pilot_axes_aetr[a];
                ctx->host_to_fc_pilot.publish(hp);
            }

            // 1b. Drain gamepad quick-action buttons (B=Rewind, X=Respawn, RB=ToggleOverlay)
            GamepadActionMsg gact{};
            while (ctx->gamepad_to_hil_actions.tryPop(gact)) {
                if (gact.action_kind == 1u) {
                    apply_rewind(3.0);
                } else if (gact.action_kind == 2u) {
                    rewind_active = 0u;
                } else if (gact.action_kind == 3u) {
                    reset_flight_state(
                        fpv::ToVec3d(pilot_pos_world) + fpv::Vec3d{0.0, 0.0, 1.25},
                        fpv::Quatd::Identity(),
                        true);
                } else if (gact.action_kind == 4u) {
                    osd_enabled = osd_enabled ? 0u : 1u;
                }
            }

            fpv::shm::ShmCommandEvent cmd_evt{};
            while (ctx->shm.popCommand(cmd_evt)) {
                switch (cmd_evt.type) {
                    case fpv::shm::ShmCommandType::LaunchDrone:
                        reset_flight_state(cmd_evt.pos_world_m, cmd_evt.orientation, true);
                        paused = false;
                        ctx->sim_paused.store(false, std::memory_order_release);
                        break;
                    case fpv::shm::ShmCommandType::ToggleOverlay:
                        // Support both RDR2 4-state OverlayMode (0=Analog,1=HDZero,2=Clean,3=Disabled)
                        // and legacy pure toggle (param_u32 == 0) cleanly
                        if (cmd_evt.param_u32 == 3u) {
                            osd_enabled = 0u;
                        } else if (cmd_evt.param_u32 == 1u || cmd_evt.param_u32 == 2u) {
                            osd_enabled = 1u;
                        } else {
                            osd_enabled = osd_enabled ? 0u : 1u;
                        }
                        break;
                    case fpv::shm::ShmCommandType::RewindTrigger: {
                        const double secs = (cmd_evt.param_f32 > 0.0f) ? static_cast<double>(cmd_evt.param_f32) : 2.0;
                        apply_rewind(secs);
                        break;
                    }
                    case fpv::shm::ShmCommandType::RewindRelease:
                        rewind_active = 0u;
                        break;
                    case fpv::shm::ShmCommandType::RespawnAtHome: {
                        const fpv::Vec3d spawn_p =
                            (cmd_evt.pos_world_m.lengthSq() > 1e-3)
                                ? cmd_evt.pos_world_m
                                : (fpv::ToVec3d(pilot_pos_world) + fpv::Vec3d{0.0, 0.0, 1.25});
                        reset_flight_state(spawn_p, cmd_evt.orientation, true);
                        paused = false;
                        ctx->sim_paused.store(false, std::memory_order_release);
                        break;
                    }
                    case fpv::shm::ShmCommandType::RecallToPilot:
                        phys.state.armed     = 0u;
                        paused               = true;
                        ctx->sim_paused.store(true, std::memory_order_release);
                        rewind_active        = 0u;
                        crash_tumble_ns      = 0ULL;
                        jolt_contact_hold_ns = 0ULL;
                        ctx->live_audio.SetMuted(true);
                        flush_audio();
                        break;
                    case fpv::shm::ShmCommandType::RepairProps:
                        phys.state.damage.resetIntact(ctx->preset.rotor_radius_m);
                        phys.state.damage.damage_epoch++;
                        for (int m = 0; m < fpv::kMaxMotors; ++m) {
                            fpv::aero::SyncDamageFromState(phys.rotors[m], m, phys.state.damage);
                            fpv::aero::ExportDamageMassProps(phys.rotors[m], m, phys.state.damage);
                        }
                        phys.last_damage_epoch = phys.state.damage.damage_epoch;
                        break;
                    case fpv::shm::ShmCommandType::SetLinkMode:
                        link_mode           = cmd_evt.param_u32;
                        latest_rf.link_mode = link_mode;
                        break;
                    case fpv::shm::ShmCommandType::SetPaused: {
                        const bool next_paused = (cmd_evt.param_u32 != 0u);
                        if (next_paused != paused) {
                            paused = next_paused;
                            ctx->sim_paused.store(paused, std::memory_order_release);
                            if (paused) {
                                ctx->live_audio.SetMuted(true);
                            }
                            flush_audio();
                        }
                        break;
                    }
                    default:
                        break;
                }
            }

            if (paused) {
                ctx->live_audio.SetMuted(true);
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                next_tick_tp = SteadyClock::now();
                continue;
            }

            const double frame_dt_d = static_cast<double>(frame_period_ns) * 1e-9;

            // 1c. Dynamic RDR2 terrain height handling:
            // Once RDR2 streams local terrain chunks (>= 4), gracefully lower the analytical
            // safety floor below launch elevation (launch_z - 250 m or lowest streamed triangle - 50 m)
            // so diving down canyons/cliffs below Arthur never strikes an invisible flat launch plane,
            // while Jolt CCD & downward terrain probes provide real terrain ground contact!
            if (ctx->ccd_to_hil_ground.tryRead(latest_jolt_ground, last_ground_seq)) {
                has_jolt_ground = (latest_jolt_ground.valid != 0u);
            }
            const uint64_t total_terrain_chunks = ctx->terrain_chunks_ingested.load(std::memory_order_acquire);
            const uint64_t chunks_since_launch  = (total_terrain_chunks >= terrain_chunks_at_launch)
                                                      ? (total_terrain_chunks - terrain_chunks_at_launch)
                                                      : 0ULL;
            if (chunks_since_launch >= 4ULL) {
                double target_floor_z = launch_z_m - 250.0;
                const double min_streamed = ctx->lowest_streamed_z_m.load(std::memory_order_acquire);
                if (min_streamed < 1.0e8) {
                    target_floor_z = std::min(target_floor_z, min_streamed - 50.0);
                }
                if (phys.ground_z_m > target_floor_z) {
                    phys.ground_z_m = std::max(target_floor_z, phys.ground_z_m - 80.0 * frame_dt_d);
                }
            }

            // 2. Pull latest motor commands (Core 9), contact impulse/damage (Core 10), wake/RF (Core 15)
            if (ctx->fc_to_hil_motors.tryRead(latest_cmd, last_cmd_seq)) {
                phys.state.flight_mode = latest_cmd.flight_mode;
                // Switching to 3D mode or cycling disarm->arm clears an inverted crash-cut cleanly
                if (latest_cmd.flight_mode == 2u || latest_cmd.armed == 0u) {
                    phys.state.crashed = 0u;
                    crash_tumble_ns    = 0ULL;
                }
                phys.state.armed = (phys.state.crashed != 0u) ? 0u : latest_cmd.armed;
            }

            fpv::Vec3d ext_force_world{0.0, 0.0, 0.0};
            fpv::Vec3d ext_torque_body{0.0, 0.0, 0.0};
            if (ctx->ccd_to_hil_contact.tryRead(latest_contact, last_contact_seq)) {
                if (latest_contact.damage_changed) {
                    phys.state.damage = latest_contact.updated_damage;
                    for (int m = 0; m < fpv::kMaxMotors; ++m) {
                        fpv::aero::SyncDamageFromState(phys.rotors[m], m, phys.state.damage);
                        fpv::aero::ExportDamageMassProps(phys.rotors[m], m, phys.state.damage);
                    }
                    phys.last_damage_epoch = phys.state.damage.damage_epoch;
                }
                if (latest_contact.had_contact) {
                    jolt_contact_hold_ns = 150000000ULL; // 150 ms hold for continuous Jolt tumble detection
                    const double inv_frame_dt = 1.0e9 / static_cast<double>(frame_period_ns);
                    const fpv::Vec3d f_w = fpv::ToVec3d(latest_contact.impulse_world) * inv_frame_dt;
                    const fpv::Vec3d t_b = phys.state.orientation.rotateInverse(
                        fpv::ToVec3d(latest_contact.torque_world) * inv_frame_dt);
                    if (std::isfinite(f_w.x) && std::isfinite(f_w.y) && std::isfinite(f_w.z)) {
                        ext_force_world = f_w;
                    }
                    if (std::isfinite(t_b.x) && std::isfinite(t_b.y) && std::isfinite(t_b.z)) {
                        ext_torque_body = t_b;
                    }
                    for (int m = 0; m < fpv::kMaxMotors; ++m) {
                        const double d_om = static_cast<double>(latest_contact.rotor_delta_omega[m]);
                        if (std::isfinite(d_om) && d_om != 0.0) {
                            const double s_dir   = static_cast<double>(phys.powertrain.spin_dir[m]);
                            const double old_mag = phys.powertrain.omega_mag_rad_s[m];
                            const double d_mag   = s_dir * d_om;
                            if (old_mag > 0.0) {
                                phys.powertrain.omega_mag_rad_s[m] = std::max(0.0, old_mag + d_mag);
                            } else if (old_mag < 0.0) {
                                phys.powertrain.omega_mag_rad_s[m] = std::min(0.0, old_mag + d_mag);
                            }
                        }
                    }
                }
            } else if (jolt_contact_hold_ns > 0ULL) {
                jolt_contact_hold_ns = (jolt_contact_hold_ns > frame_period_ns)
                                           ? (jolt_contact_hold_ns - frame_period_ns)
                                           : 0ULL;
            }

            // Betaflight-style inverted / ground-tumble crash auto-cut (disabled in 3D mode!)
            // Works accurately against both the analytical safety floor and streamed Jolt RDR2 terrain!
            if (phys.state.armed != 0u && phys.state.flight_mode != 2u) {
                const fpv::Vec3d up_w = phys.state.orientation.rotate(fpv::Vec3d{0.0, 0.0, 1.0});
                const bool on_analytical_ground =
                    phys.enable_ground_plane && (phys.state.pos_world_m.z <= phys.ground_z_m + 0.15);
                const bool on_jolt_ground =
                    (jolt_contact_hold_ns > 0ULL) ||
                    (has_jolt_ground &&
                     phys.state.pos_world_m.z <= static_cast<double>(latest_jolt_ground.ground_z_m) + 0.22);
                const bool on_ground = on_analytical_ground || on_jolt_ground;
                const bool inverted  = (up_w.z < -0.25);
                const bool stalled   = (phys.state.vel_world_mps.length() < 0.85) &&
                                       (phys.state.omega_body_rad_s.length() > 2.5);
                if (on_ground && (inverted || stalled)) {
                    crash_tumble_ns += frame_period_ns;
                    if (crash_tumble_ns >= 600000000ULL) { // 0.6 s sustained ground flip/tumble
                        phys.state.crashed = 1u;
                        phys.state.armed   = 0u;
                        std::printf("[libfpv-hetero-server] Crash auto-cut triggered (press X/R to respawn or A to re-arm)\n");
                    }
                } else {
                    crash_tumble_ns = 0ULL;
                }
            } else {
                crash_tumble_ns = 0ULL;
            }

            float motor_cmds_effective[fpv::kMaxMotors]{};
            if (phys.state.armed != 0u && phys.state.crashed == 0u) {
                for (int m = 0; m < fpv::kMaxMotors; ++m) motor_cmds_effective[m] = latest_cmd.motors[m];
            }
            ctx->live_audio.SetMuted(phys.state.armed == 0u || phys.state.crashed != 0u);
            if (ctx->gpu_to_hil_wake.tryRead(latest_wake, last_wake_seq)) {
                has_wake = true;
            }
            if (ctx->gpu_to_hil_rf.tryRead(latest_rf, last_rf_seq)) {
                latest_rf.link_mode = link_mode;
            }

            // Capture previous pose/azimuth for 32 kHz swept blade-tip CCD
            const fpv::Vec3d pos_prev  = phys.state.pos_world_m;
            const fpv::Quatd quat_prev = phys.state.orientation;
            float psi_prev[fpv::kMaxMotors]{};
            for (int m = 0; m < fpv::kMaxMotors; ++m) psi_prev[m] = phys.state.rotors.azimuth_rad[m];

            // 3. Execute D back-to-back 64 kHz AVX-512/AVX2 sub-steps (8 for 8 kHz, 20 for 3.2 kHz)
            uint64_t                       delta_us = 0ULL;
            fpv::gpu::RotorActuatorSplat64 splat{};
            const fpv::AeroFeedbackPacket  fb = fpv::aero::StepQuadImuFrame(
                phys,
                motor_cmds_effective,
                ambient_wind_mps,
                delta_us,
                has_wake ? &latest_wake : nullptr,
                &ext_force_world,
                &ext_torque_body,
                &splat);

            // Realistic 10 Hz Betaflight ESC/INA219 current sensor LPF so OSD amps don't flicker on 125us braking spikes
            {
                const float frame_dt_s = static_cast<float>(frame_dt_d);
                const float alpha_i    = frame_dt_s / (0.10f + frame_dt_s);
                osd_ibat_lpf_a        += alpha_i * (std::max(0.0f, fb.ibat_a) - osd_ibat_lpf_a);
            }

            ++frame_counter;
            ctx->hil_substeps.fetch_add(substeps_per_frame, std::memory_order_relaxed);
            ctx->imu_frames.fetch_add(1ULL, std::memory_order_relaxed);

            // 4. Push Virtual IMU frame -> Core 9 (SimITL)
            ImuToFirmwareMsg imu_msg{};
            imu_msg.step_64k      = fb.step_64k;
            imu_msg.sim_time_ns   = fb.sim_time_ns;
            imu_msg.delta_us      = delta_us;
            imu_msg.reset_epoch   = sim_reset_epoch;
            for (int a = 0; a < 3; ++a) {
                imu_msg.gyro_aaf_dps[a] = fb.gyro_aaf_dps[a];
                imu_msg.acc_aaf_g[a]    = fb.acc_aaf_g[a];
            }
            imu_msg.vbat_sag_v    = fb.vbat_sag_v;
            imu_msg.vbat_ocv_v    = fb.vbat_ocv_v;
            imu_msg.ibat_a        = fb.ibat_a;
            for (int m = 0; m < fpv::kMaxMotors; ++m) imu_msg.erpm[m] = fb.erpm[m];
            imu_msg.rf_lq_percent = static_cast<uint8_t>(std::clamp(latest_rf.link_quality_0_1 * 100.0f, 0.0f, 100.0f));
            imu_msg.rf_rssi_dbm   = static_cast<int8_t>(std::clamp(latest_rf.rssi_dbm, -120.0f, -20.0f));
            imu_msg.force_rf_drop = (latest_rf.sinr_db < -8.0f) ? 1u : 0u;
            ctx->imu_to_fc_queue.tryPush(imu_msg);

            // 5. Publish pose sweep -> Core 10 (Jolt CCD)
            PoseToCcdMsg p_msg{};
            p_msg.step_64k       = phys.state.step_64k;
            p_msg.pos_prev_world = pos_prev;
            p_msg.pos_curr_world = phys.state.pos_world_m;
            p_msg.quat_prev      = quat_prev;
            p_msg.quat_curr      = phys.state.orientation;
            p_msg.vel_world      = phys.state.vel_world_mps;
            p_msg.omega_body     = phys.state.omega_body_rad_s;
            for (int m = 0; m < fpv::kMaxMotors; ++m) {
                p_msg.omega_rad_s[m]  = phys.state.rotors.omega_rad_s[m];
                p_msg.psi_prev_rad[m] = psi_prev[m];
                p_msg.psi_curr_rad[m] = phys.state.rotors.azimuth_rad[m];
            }
            p_msg.current_damage = phys.state.damage;
            ctx->hil_to_ccd_pose.publish(p_msg);

            // 6. Push blade dipole state -> Core 14 (Farassat 1A stereo synthesis, onboard FPV mic perspective)
            audio_msg_buf->audio_epoch = active_audio_epoch;
            audio_msg_buf->state       = phys.state;
            // Onboard FPV camera mic moves with the airframe (zero frame-to-mic Doppler warble,
            // full blade-tip rotational Mach & ground-reflection comb filtering preserved!)
            audio_msg_buf->state.vel_world_mps = {0.0, 0.0, 0.0};
            for (int m = 0; m < fpv::kMaxMotors; ++m) audio_msg_buf->rotors[m] = phys.rotors[m];
            {
                const fpv::Vec3d cam_fwd = phys.state.orientation.rotate(fpv::Vec3d{1.0, 0.0, 0.0});
                const fpv::Vec3d cam_rgt = phys.state.orientation.rotate(fpv::Vec3d{0.0, -1.0, 0.0});
                const double acoustic_ground_z =
                    has_jolt_ground
                        ? std::min(static_cast<double>(latest_jolt_ground.ground_z_m),
                                   phys.state.pos_world_m.z - 0.05)
                        : phys.ground_z_m;
                audio_msg_buf->observer.pos_world_m     = phys.state.pos_world_m - cam_fwd * 0.65;
                audio_msg_buf->observer.right_dir_world = cam_rgt;
                audio_msg_buf->observer.ground_z_m      = acoustic_ground_z;
            }
            audio_msg_buf->substeps_to_emit = substeps_per_frame;
            ctx->hil_to_audio_queue.tryPush(*audio_msg_buf);

            // 7. Dispatch GPU wake splat & 64-station probe -> Core 15 (every 2 frames @ 8 kHz = 4 kHz)
            if ((frame_counter & 1ULL) == 0ULL) {
                GpuDispatchMsg gmsg{};
                gmsg.step_64k            = phys.state.step_64k;
                gmsg.drone_pos_world     = fpv::ToVec3f(phys.state.pos_world_m);
                gmsg.drone_ant_dir_world = fpv::ToVec3f(phys.state.orientation.rotate(fpv::Vec3d{0.0, 0.0, 1.0}));
                gmsg.pilot_pos_world     = pilot_pos_world;
                gmsg.ambient_wind_mps    = ambient_wind_mps;
                gmsg.splat               = splat;
                gmsg.reset_flow_epoch    = reset_flow_epoch;
                ComputeRotorProbeWorldPositions(phys.state, ctx->preset, phys.rotors, gmsg.probe_pos_world);
                ctx->hil_to_gpu_dispatch.publish(gmsg);
            }

            // 8. Record F9 Instant Rewind snapshot (200 Hz throttled inside DDR5 arena)
            fpv::daemon::RewindSnapshot rsnap{};
            rsnap.sim_time_ns      = phys.state.sim_time_ns;
            rsnap.state            = phys.state;
            rsnap.rf_state         = latest_rf;
            rsnap.wake_probe       = latest_wake;
            rsnap.ambient_wind_mps = ambient_wind_mps;
            rsnap.valid            = 1u;
            ctx->rewind_buf.recordIfDue(rsnap);

            // 9. Publish 1,000 Hz zero-copy SHM render snapshot (Core 9 is sole SPSC producer of .bbl ring)
            if ((frame_counter & 7ULL) == 0ULL) {
                auto snap = MakeRenderSnapshot(
                    phys.state, ctx->preset, latest_rf, fb.ground_effect_ratio,
                    latest_cmd.elrs_lq, latest_cmd.elrs_rssi_dbm, rewind_active, osd_enabled);
                snap.ibat_a = osd_ibat_lpf_a;
                ctx->shm.publishRenderSnapshot(snap);
                ctx->shm_snapshots_published.fetch_add(1ULL, std::memory_order_relaxed);
            }

            // 10. Real-time pacing at virtual IMU frame period (125 us or 312.5 us)
            next_tick_tp += std::chrono::nanoseconds(frame_period_ns);
            const auto now_tp = SteadyClock::now();
            if (next_tick_tp > now_tp) {
                const auto rem_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(next_tick_tp - now_tp).count();
                if (rem_ns > 80000) {
                    std::this_thread::sleep_for(std::chrono::nanoseconds(rem_ns - 40000));
                }
                while (SteadyClock::now() < next_tick_tp && !ctx->stop.load(std::memory_order_relaxed)) {
                    // Tight register-resident spin for final ~40 us to avoid OS wakeup jitter
                }
            } else if ((now_tp - next_tick_tp) > std::chrono::milliseconds(5)) {
                next_tick_tp = now_tp; // Resync on OS pause
            }
        }
    });

    // Main thread waits cleanly for SIGINT/SIGTERM or bounded --duration-ms completion
    while (!ctx->stop.load(std::memory_order_acquire)) {
        if (g_signal_stop.load(std::memory_order_acquire)) {
            ctx->stop.store(true, std::memory_order_release);
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    core8_thread.join();
    core9_thread.join();
    core10_thread.join();
    cores11_13_thread.join();
    core14_thread.join();
    core15_thread.join();

    ctx->live_audio.Stop();
    ctx->sdf_compiler->WaitAllIdle();
    ctx->bbl_writer.stopAsyncFileWriter();
    ctx->shm.close();

    std::printf(
        "[libfpv-hetero-server] Clean shutdown:\n"
        "  Pinned CPUs   : Core8=%d Core9=%d Core10=%d Core14=%d Core15=%d\n"
        "  HIL / FC / CCD: 64kHz_substeps=%llu imu_frames=%llu fc_ticks=%llu jolt_sweeps=%llu\n"
        "  GPU / Audio   : gpu_lbm_steps=%llu audio_48k_frames=%llu shm_snaps=%llu chunks=%llu\n"
        "  Rewind / BBL  : rewind_snaps=%zu bbl_avail=%lluB bbl_flushed=%lluB bbl_dropped=%lluB\n",
        ctx->core8_observed_cpu.load(),
        ctx->core9_observed_cpu.load(),
        ctx->core10_observed_cpu.load(),
        ctx->core14_observed_cpu.load(),
        ctx->core15_observed_cpu.load(),
        static_cast<unsigned long long>(ctx->hil_substeps.load()),
        static_cast<unsigned long long>(ctx->imu_frames.load()),
        static_cast<unsigned long long>(ctx->fc_ticks.load()),
        static_cast<unsigned long long>(ctx->ccd_sweeps.load()),
        static_cast<unsigned long long>(ctx->gpu_steps.load()),
        static_cast<unsigned long long>(ctx->audio_frames_emitted.load()),
        static_cast<unsigned long long>(ctx->shm_snapshots_published.load()),
        static_cast<unsigned long long>(ctx->chunks_ingested.load()),
        ctx->rewind_buf.count(),
        static_cast<unsigned long long>(ctx->bbl_writer.availableBytes()),
        static_cast<unsigned long long>(ctx->bbl_writer.totalBytesFlushed()),
        static_cast<unsigned long long>(ctx->bbl_writer.droppedBytes()));

    return 0;
}
