// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// RealDrone-FPV (libfpv-hetero) — RDR2 Dual-Focus World Streamer & Capsule Fan Geometry Sampler
//
// Responsibilities:
//   1. Keeps Arthur/John (PLAYER_PED_ID) frozen & invincible at home launch coordinates so distant
//      LOD terrain step-downs never drop or injure the pilot.
//   2. Streams RAGE world sectors around the active FPV quad via SET_FOCUS_POS_AND_VEL
//      (0x25F6EF88664540E2) + SET_HD_AREA (0xB88B905AFA35CB4D).
//   3. Guarantees idempotent CLEAR_HD_AREA + CLEAR_FOCUS (0x86CCAF7CE493EFBE) + SET_FOCUS_ENTITY
//      (0x955AEDD58F4BD309) + ped unfreeze on recall (F), flight end, destructor, AND DLL_PROCESS_DETACH.
//   4. Sweeps a velocity-aligned lookahead START_SHAPE_TEST_CAPSULE (0x28579D1B8F8AAC80) fan and
//      reads RAGE weather/wind into CCD1's SPSC collision & environment rings.

#pragma once

#include "libfpv_hetero/gpu_types.h"
#include "libfpv_hetero/shm_protocol.h"
#include "rdr2_natives.h"
#include "wine_shm_client.h"

#include <cstdint>
#include <vector>

namespace fpv::rdr2 {

enum class StreamerState : uint8_t {
    Inactive    = 0,
    ActiveFpv   = 1,
    ActiveChase = 2,
    Recalling   = 3
};

enum class ProbeRole : uint8_t {
    CenterVelocity = 0,
    InnerCone      = 1,
    LateralSweep   = 2,
    GroundEffect   = 3
};

struct StreamerConfig {
    float    hd_area_radius_m     = 45.0f;
    float    focus_lookahead_s    = 0.35f;
    float    capsule_radius_m     = 0.18f;
    float    min_probe_range_m    = 6.0f;
    float    max_probe_range_m    = 36.0f;
    float    probe_lookahead_s    = 0.75f;
    float    ground_probe_range_m = 14.0f;
    float    hit_patch_half_m     = 0.35f;
    uint32_t max_probes_per_tick  = 8u;
    float    fpv_near_clip_m      = 0.12f; // Prevents distant RAGE terrain Z-fighting; Vulkan overlay renders props at 0.005 m independently
    float    default_fov_deg      = 120.0f;
    float    cmos_readout_time_s  = 0.0083f; // ~8.3 ms typical FPV rolling shutter
    float    cmos_exposure_time_s = 0.0010f; // 1/1000 s electronic shutter
    int32_t  shapetest_flags      = shapetest_flags::kDefaultStaticEnv;
};

struct CapsuleProbeRay {
    fpv::Vec3f start_world_m{};
    fpv::Vec3f end_world_m{};
    float      radius_m = 0.18f;
    ProbeRole  role     = ProbeRole::CenterVelocity;
};

struct WeatherEnvSample {
    float      wind_speed_mps = 0.0f;
    fpv::Vec3f wind_dir{};
    fpv::Vec3f wind_world_mps{};
    float      rain_level_0_1 = 0.0f;
    float      snow_level_0_1 = 0.0f;
    uint32_t   prev_weather_hash = 0u;
    uint32_t   next_weather_hash = 0u;
    float      air_density_kgm3  = fpv::kAirDensitySeaLevel;
    float      air_temp_c        = 18.0f;
};

struct HostKeyboardPilotState {
    bool     active        = false;
    float    axes_aetr[4]{0.0f, 0.0f, -0.24f, 0.0f}; // Roll, Pitch, Throttle, Yaw in [-1..+1]
    uint32_t buttons       = fpv::shm::kPilotBtnArmed;
};

struct StreamerStats {
    uint64_t focus_updates     = 0ULL;
    uint64_t clear_focus_calls = 0ULL;
    uint64_t probes_dispatched = 0ULL;
    uint64_t hits_collected    = 0ULL;
    uint64_t chunks_pushed     = 0ULL;
    uint64_t env_updates       = 0ULL;
};

// Pure-math velocity-aligned capsule sweep fan generator (center + 4 cone + 2 lateral + 1 ground probe).
std::vector<CapsuleProbeRay> BuildVelocityFanProbes(
    const fpv::Vec3d& drone_pos_world_m,
    const fpv::Vec3d& drone_vel_world_mps,
    const fpv::Quatd& drone_orientation,
    const StreamerConfig& cfg = {});

// Builds 2 oriented tangent triangles forming a local surface collision patch around a shape-test hit.
void BuildHitPatchTriangles(
    const fpv::Vec3f& hit_pos,
    const fpv::Vec3f& surface_normal,
    float half_extent_m,
    fpv::gpu::ItuMaterialId mat_id,
    fpv::shm::ShmCollisionTriangle& out_tri0,
    fpv::shm::ShmCollisionTriangle& out_tri1) noexcept;

// Computes 32m world collision chunk coordinate: floor(pos / 32.0).
fpv::Vec3i WorldToChunkCoord32m(const fpv::Vec3f& world_pos_m) noexcept;

// Converts a body/camera quaternion into RAGE SET_CAM_ROT Euler angles (pitch, roll, yaw in degrees, order 2).
fpv::Vec3f QuatToRageCamEulerDeg(const fpv::Quatd& q) noexcept;

class Rdr2WorldStreamer {
public:
    explicit Rdr2WorldStreamer(IRageNativeBackend* backend, StreamerConfig cfg = {}) noexcept;
    ~Rdr2WorldStreamer();

    Rdr2WorldStreamer(const Rdr2WorldStreamer&) = delete;
    Rdr2WorldStreamer& operator=(const Rdr2WorldStreamer&) = delete;

    // Anchors Arthur/John at home, enables freeze+invincibility, creates FPV/chase camera, sets focus.
    bool BeginFlight(bool chase_mode = false);

    // Switches between FPV and chase camera while flight is active.
    void SetChaseMode(bool chase_mode) noexcept;

    // Updates SET_FOCUS_POS_AND_VEL, SET_HD_AREA, camera pose, capsule fan sweep, and weather/wind SHM.
    void TickStreaming(
        const fpv::shm::ShmHostRenderSnapshot& snap,
        WineShmClient* shm,
        uint64_t host_time_ns,
        uint32_t viewport_width,
        uint32_t viewport_height,
        const HostKeyboardPilotState* pilot_kbd = nullptr);

    // Normal recall (F key): transitions through Recalling and unconditionally restores focus & pilot.
    void EndFlight();

    // Guaranteed idempotent emergency cleanup (safe to invoke from DLL_PROCESS_DETACH or destructor).
    void ForceEmergencyCleanup() noexcept;

    // Reads current RAGE weather/wind telemetry via native backend.
    WeatherEnvSample SampleWeatherAndWind() const;

    StreamerState       State() const noexcept { return state_; }
    bool                IsActive() const noexcept { return state_ == StreamerState::ActiveFpv || state_ == StreamerState::ActiveChase; }
    bool                IsFocusOverridden() const noexcept { return focus_overridden_; }
    bool                IsPedAnchored() const noexcept { return ped_anchored_; }
    fpv::Vec3d          HomePosWorld() const noexcept { return home_pos_world_; }
    float               HomeHeadingDeg() const noexcept { return home_heading_deg_; }
    const StreamerStats& Stats() const noexcept { return stats_; }

private:
    struct PendingProbe {
        RageHandle handle    = 0;
        ProbeRole  role      = ProbeRole::CenterVelocity;
        uint8_t    age_ticks = 0u;
    };

    void PollAndFlushPendingProbes(const WeatherEnvSample& weather, WineShmClient* shm);
    void DispatchLookaheadProbes(const fpv::shm::ShmHostRenderSnapshot& snap);

    IRageNativeBackend*       backend_          = nullptr;
    StreamerConfig            cfg_{};
    StreamerState             state_            = StreamerState::Inactive;
    RagePed                   player_ped_       = 0;
    RageCam                   script_cam_       = 0;
    fpv::Vec3d                home_pos_world_{};
    float                     home_heading_deg_ = 0.0f;
    bool                      focus_overridden_ = false;
    bool                      ped_anchored_     = false;
    uint64_t                  chunk_version_    = 0ULL;
    std::vector<PendingProbe> pending_probes_;
    StreamerStats             stats_{};
};

} // namespace fpv::rdr2
