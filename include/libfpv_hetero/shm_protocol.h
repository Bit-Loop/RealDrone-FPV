// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// Cache-line-aligned (alignas(64)) lock-free SPSC shared-memory protocol for
// zero-copy IPC between native Linux CCD1 libfpv-hetero-server (/dev/shm/realdrone_fpv_shm)
// and Wine Win64 (Z:\dev\shm\realdrone_fpv_shm) or native Win32 Named File Mapping.
#pragma once

#include "libfpv_hetero/gpu_types.h"
#include "libfpv_hetero/types.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <type_traits>

namespace fpv::shm {

// =============================================================================
// Shared Memory Paths, Magic & Protocol Version
// =============================================================================
inline constexpr const char*    kPosixShmFilePath     = "/dev/shm/realdrone_fpv_shm";
inline constexpr const char*    kPosixShmName         = "/realdrone_fpv_shm";
inline constexpr const wchar_t* kWineShmFilePathW     = L"Z:\\dev\\shm\\realdrone_fpv_shm";
inline constexpr const wchar_t* kWin32NamedMappingW   = L"Local\\RealDroneFPV_SHM_v1";

inline constexpr uint64_t       kShmMagic             = 0x524446505653484DULL; // "RDFPVSHM"
inline constexpr uint32_t       kShmProtocolVersion   = 1u;

inline constexpr uint32_t       kSnapshotRingSlots    = 8u;     // Power-of-2 wait-free latest-snapshot ring
inline constexpr uint32_t       kSnapshotRingMask     = kSnapshotRingSlots - 1u;
inline constexpr uint32_t       kCommandRingCapacity  = 64u;    // Power-of-2 host -> daemon event ring
inline constexpr uint32_t       kCommandRingMask      = kCommandRingCapacity - 1u;
inline constexpr uint32_t       kCollisionRingSlots   = 64u;    // Power-of-2 32m world collision chunk ring
inline constexpr uint32_t       kCollisionRingMask    = kCollisionRingSlots - 1u;
inline constexpr uint32_t       kMaxChunkTriangles    = 512u;
inline constexpr uint32_t       kMaxChunkBoxes        = 64u;
inline constexpr uint32_t       kShmAudioFrames       = kAudioRingFrames; // 65,536 stereo frames @ 48 kHz
inline constexpr uint32_t       kShmAudioFrameMask    = kShmAudioFrames - 1u;
inline constexpr uint32_t       kOsdMaxCols           = 54u;
inline constexpr uint32_t       kOsdMaxRows           = 20u;
inline constexpr uint32_t       kOsdMaxCells          = kOsdMaxCols * kOsdMaxRows;

static_assert(std::atomic<uint64_t>::is_always_lock_free, "64-bit atomics must be lock-free");
static_assert(std::atomic<uint32_t>::is_always_lock_free, "32-bit atomics must be lock-free");
static_assert(sizeof(std::atomic<uint64_t>) == 8, "atomic<uint64_t> must be 8 bytes across ABI");
static_assert(sizeof(std::atomic<uint32_t>) == 4, "atomic<uint32_t> must be 4 bytes across ABI");

enum class ShmHostEngine : uint32_t {
    StandaloneTestbed = 0,
    Rdr2Vulkan        = 1,
    Rdr2Dx12          = 2,
    Cp2077Dx12        = 3
};

// =============================================================================
// 1. Shared Region Header & Liveness Handshake
// =============================================================================
struct alignas(64) ShmHeader {
    uint64_t              magic;
    uint32_t              version;
    uint32_t              total_size_bytes;
    uint32_t              daemon_pid;
    uint32_t              host_pid;
    uint32_t              host_engine;       // static_cast<uint32_t>(ShmHostEngine)
    uint32_t              reserved0;
    alignas(64) std::atomic<uint32_t> daemon_ready;      // 1 once daemon initialized SHM
    alignas(64) std::atomic<uint32_t> host_connected;    // 1 while host engine shim attached
    alignas(64) std::atomic<uint64_t> daemon_heartbeat_ns;
    alignas(64) std::atomic<uint64_t> host_heartbeat_ns;
};

// =============================================================================
// 2. Daemon -> Host Render Snapshot (Pose, Rotor-Cone, 5.8 GHz RF, MAX7456/HD OSD)
// =============================================================================
struct alignas(64) ShmHostRenderSnapshot {
    uint64_t seq;
    uint64_t sim_time_ns;

    // 6-DOF drone & FPV camera world poses
    Vec3d    drone_pos_world_m;
    Vec3d    drone_vel_world_mps;
    Quatd    drone_orientation;
    Vec3f    drone_omega_body_rad_s;
    Vec3d    camera_pos_world_m;
    Quatd    camera_orientation;
    float    camera_fov_deg;
    float    camera_tilt_deg;

    // Two-stage CMOS rolling-shutter rotor cone parameters (Workstream 6.2 RotorPassCB)
    Vec3f    rotor_hub_pos_body_m[kMaxMotors];
    float    rotor_radius_m;
    float    hub_radius_m;
    float    hinge_offset_m;
    float    mean_chord_proj_m;
    uint32_t num_blades;
    float    rotor_omega_rad_s[kMaxMotors];                       // Signed shaft speed (+CCW, -CW)
    float    rotor_psi0_rad[kMaxMotors];                          // Blade-0 azimuth at snapshot time [rad]
    float    rotor_tan_cone_angle[kMaxMotors];                    // tan(mean_beta)
    float    blade_max_radius_m[kMaxMotors][kMaxBladesPerRotor];  // Surviving radius from __mmask16 damage
    uint16_t blade_intact_mask[kMaxMotors][kMaxBladesPerRotor];

    // Battery & flight status telemetry
    float    vbat_sag_v;
    float    vbat_ocv_v;
    float    ibat_a;
    float    mah_drawn;
    float    ground_effect_ratio;
    int8_t   elrs_rssi_dbm;
    uint8_t  elrs_lq_percent;
    uint8_t  armed;
    uint8_t  crashed;
    uint8_t  rewind_active;
    uint8_t  flight_mode;     // 0=Acro, 1=Angle, 2=Horizon, 3=Turtle
    uint8_t  osd_enabled;
    uint8_t  osd_cols;
    uint8_t  osd_rows;
    uint8_t  pad_status[3];

    // 5.8 GHz ITU-R P.2040-3 multipath RF channel state (feeds PS_FpvRfLinkPostProcess)
    gpu::RfChannelState rf;

    // MAX7456 / HD OSD character grid (row-major osd_rows x osd_cols)
    uint16_t osd_chars[kOsdMaxCells];
};

static_assert(std::is_trivially_copyable_v<ShmHostRenderSnapshot> &&
              std::is_standard_layout_v<ShmHostRenderSnapshot>);

struct alignas(64) ShmRenderSlot {
    uint64_t                          slot_tag; // Prevents offset-0 atomic/struct aliasing on GCC 16
    alignas(64) std::atomic<uint64_t> seq_begin;
    ShmHostRenderSnapshot             payload;
    alignas(64) std::atomic<uint64_t> seq_end;
};

struct alignas(64) ShmRenderSnapshotRing {
    uint32_t                          capacity;
    uint32_t                          reserved;
    alignas(64) std::atomic<uint64_t> write_seq;
    ShmRenderSlot                     slots[kSnapshotRingSlots];
};

// =============================================================================
// 3. Host -> Daemon World/Environment/Wind State (Latest-Snapshot Ring)
// =============================================================================
inline constexpr uint32_t kPilotBtnArmed     = 1u << 0; // Pilot arm request (AUX1)
inline constexpr uint32_t kPilotBtnAngleMode = 1u << 1; // Self-leveling LEVEL/ANGLE mode (AUX2)
inline constexpr uint32_t kPilotBtnTurtle    = 1u << 2; // Crash-flip / Turtle mode (AUX4)
inline constexpr uint32_t kPilotBtn3DMode    = 1u << 3; // Bidirectional 3D inverted thrust mode (AUX3)

struct alignas(64) ShmHostEnvInput {
    uint64_t seq;
    uint64_t host_time_ns;
    Vec3d    pilot_pos_world_m;      // Anchored pilot position (Arthur/John or V)
    Vec3f    pilot_forward_world;    // Pilot view/antenna orientation
    Vec3f    ambient_wind_world_mps; // RAGE / REDengine weather wind vector [m/s]
    float    air_density_kgm3;       // Local air density (default 1.225)
    float    air_temp_c;             // Local air temperature [deg C]
    float    rain_intensity_0_1;
    float    host_frame_dt_s;
    float    cmos_readout_time_s;    // Rolling shutter readout time T_read [s]
    float    cmos_exposure_time_s;   // Electronic shutter exposure T_exp [s]
    uint32_t viewport_width;
    uint32_t viewport_height;
    uint32_t host_paused;
    uint32_t host_focus_on_drone;    // 1 when SET_FOCUS_POS_AND_VEL tracks drone
    uint32_t active_host_engine;     // ShmHostEngine
    uint32_t pilot_input_active;     // 1 when host keyboard/fallback pilot axes are active
    float    pilot_axes_aetr[4];     // Normalized AETR [-1..+1]: Roll, Pitch, Throttle, Yaw
    uint32_t pilot_buttons;          // Bitmask of kPilotBtn* flags
    uint32_t reserved;
};

static_assert(std::is_trivially_copyable_v<ShmHostEnvInput> &&
              std::is_standard_layout_v<ShmHostEnvInput>);

struct alignas(64) ShmEnvSlot {
    uint64_t                          slot_tag;
    alignas(64) std::atomic<uint64_t> seq_begin;
    ShmHostEnvInput                   payload;
    alignas(64) std::atomic<uint64_t> seq_end;
};

struct alignas(64) ShmHostEnvRing {
    uint32_t                          capacity;
    uint32_t                          reserved;
    alignas(64) std::atomic<uint64_t> write_seq;
    ShmEnvSlot                        slots[kSnapshotRingSlots];
};

// =============================================================================
// 4. Host -> Daemon Control & Hotkey Command SPSC Ring (Incl. F9 Instant Rewind)
// =============================================================================
enum class ShmCommandType : uint32_t {
    None            = 0,
    LaunchDrone     = 1,  // F7: Spawn/launch FPV quad from pilot anchor
    ToggleOverlay   = 2,  // F8: Toggle OSD & RF link compositor
    RewindTrigger   = 3,  // F9 pressed/held: rewind simulation by param_f32 seconds
    RewindRelease   = 4,  // F9 released: resume live simulation from rewound snapshot
    RespawnAtHome   = 5,  // R: Reset drone at launch anchor with repaired props
    RecallToPilot   = 6,  // F: Recall drone & restore host camera/focus (CLEAR_FOCUS)
    RepairProps     = 7,  // Restore intact_mask = 0xFFFF on all blades
    SelectPreset    = 8,  // param_u32 = DronePresetClass index
    SetLinkMode     = 9,  // param_u32: 0 = Analog NTSC/PAL, 1 = HDZero 36-slice
    SetPaused       = 10, // param_u32: 0 = running, 1 = paused
    SetTimeScale    = 11  // param_f32: simulation speed multiplier
};

struct alignas(64) ShmCommandEvent {
    uint64_t       seq;
    uint64_t       timestamp_ns;
    ShmCommandType type;
    uint32_t       param_u32;
    float          param_f32;
    uint32_t       reserved;
    Vec3d          pos_world_m;
    Quatd          orientation;
};

static_assert(std::is_trivially_copyable_v<ShmCommandEvent> &&
              std::is_standard_layout_v<ShmCommandEvent>);

struct alignas(64) ShmCommandRing {
    uint32_t                          capacity;
    uint32_t                          reserved;
    alignas(64) std::atomic<uint64_t> write_idx; // Producer: Host CCD0
    alignas(64) std::atomic<uint64_t> read_idx;  // Consumer: Daemon CCD1
    alignas(64) std::atomic<uint64_t> dropped;
    ShmCommandEvent                   slots[kCommandRingCapacity];
};

// =============================================================================
// 5. Host -> Daemon 32m World Collision Chunk SPSC Ring
// =============================================================================
inline constexpr uint32_t kChunkFlagReplace      = 1u << 0; // Replace entire 32m chunk
inline constexpr uint32_t kChunkFlagAppend       = 1u << 1; // Append primitives to chunk
inline constexpr uint32_t kChunkFlagEvict        = 1u << 2; // Evict chunk from LRU cache
inline constexpr uint32_t kChunkFlagLookaheadHit = 1u << 3; // RDR2 START_SHAPE_TEST_CAPSULE proxy patches

struct ShmCollisionTriangle {
    Vec3f    v0;
    Vec3f    v1;
    Vec3f    v2;
    uint8_t  itu_mat_id;    // gpu::ItuMaterialId (1..8)
    uint8_t  surface_flags;
    uint16_t reserved;
};
static_assert(sizeof(ShmCollisionTriangle) == 40, "ShmCollisionTriangle must be 40 bytes");

struct ShmCollisionBox {
    Vec3f    center_world_m;
    Vec3f    half_extents_m;
    float    rot_quat_xyzw[4]; // Unit quaternion (x, y, z, w)
    uint8_t  itu_mat_id;       // gpu::ItuMaterialId (1..8)
    uint8_t  surface_flags;
    uint16_t reserved;
};
static_assert(sizeof(ShmCollisionBox) == 44, "ShmCollisionBox must be 44 bytes");

struct alignas(64) ShmCollisionChunkMsg {
    Vec3i                chunk_coord_32m; // floor(world_pos / 32.0)
    uint32_t             flags;
    uint64_t             chunk_version;
    uint32_t             num_triangles;   // 0..kMaxChunkTriangles
    uint32_t             num_boxes;       // 0..kMaxChunkBoxes
    ShmCollisionTriangle triangles[kMaxChunkTriangles];
    ShmCollisionBox      boxes[kMaxChunkBoxes];
};

static_assert(std::is_trivially_copyable_v<ShmCollisionChunkMsg> &&
              std::is_standard_layout_v<ShmCollisionChunkMsg>);

struct alignas(64) ShmCollisionChunkRing {
    uint32_t                          capacity;
    uint32_t                          reserved;
    alignas(64) std::atomic<uint64_t> write_idx; // Producer: Host CCD0 extractor
    alignas(64) std::atomic<uint64_t> read_idx;  // Consumer: Daemon CCD1 Cores 11-13
    alignas(64) std::atomic<uint64_t> dropped;
    ShmCollisionChunkMsg              slots[kCollisionRingSlots];
};

// =============================================================================
// 6. Daemon -> Host 48 kHz Stereo Farassat 1A Audio SPSC Ring
// =============================================================================
struct alignas(64) ShmAudioRing {
    uint32_t                          capacity_frames;
    uint32_t                          sample_rate_hz;
    alignas(64) std::atomic<uint64_t> write_frame;    // Producer: Daemon CCD1 Core 14
    alignas(64) std::atomic<uint64_t> read_frame;     // Consumer: Host CCD0 audio drain
    alignas(64) std::atomic<uint64_t> overrun_frames;
    alignas(64) float                 interleaved_lr[kShmAudioFrames * 2u]; // [L0, R0, L1, R1, ...]
};

// =============================================================================
// Top-Level Shared Memory Layout (Zero-Copy Linux /dev/shm <-> Wine / Win32)
// =============================================================================
struct alignas(64) ShmSharedRegion {
    ShmHeader             header;
    ShmRenderSnapshotRing render_ring;    // Daemon -> Host (8 kHz -> 60-240 Hz)
    ShmHostEnvRing        env_ring;       // Host -> Daemon (weather/wind/pilot anchor)
    ShmCommandRing        cmd_ring;       // Host -> Daemon (F7/F8/F9 rewind/R/F)
    ShmCollisionChunkRing collision_ring; // Host -> Daemon (32m world geometry chunks)
    ShmAudioRing          audio_ring;     // Daemon -> Host (48 kHz stereo Farassat 1A)
};

static_assert(alignof(ShmSharedRegion) == 64, "ShmSharedRegion must be 64-byte aligned");

// =============================================================================
// Lock-Free SPSC Helper Functions (Acquire / Release Memory Ordering)
// =============================================================================
inline void ShmInitializeRegion(ShmSharedRegion& shm, uint32_t daemon_pid) noexcept {
    std::memset(static_cast<void*>(&shm), 0, sizeof(shm));
    // Explicitly start lifetime of every atomic member inside the mapped SHM region
    new (&shm.header.daemon_ready) std::atomic<uint32_t>(0u);
    new (&shm.header.host_connected) std::atomic<uint32_t>(0u);
    new (&shm.header.daemon_heartbeat_ns) std::atomic<uint64_t>(0ULL);
    new (&shm.header.host_heartbeat_ns) std::atomic<uint64_t>(0ULL);

    new (&shm.render_ring.write_seq) std::atomic<uint64_t>(0ULL);
    for (uint32_t i = 0; i < kSnapshotRingSlots; ++i) {
        new (&shm.render_ring.slots[i].seq_begin) std::atomic<uint64_t>(0ULL);
        new (&shm.render_ring.slots[i].seq_end) std::atomic<uint64_t>(0ULL);
    }

    new (&shm.env_ring.write_seq) std::atomic<uint64_t>(0ULL);
    for (uint32_t i = 0; i < kSnapshotRingSlots; ++i) {
        new (&shm.env_ring.slots[i].seq_begin) std::atomic<uint64_t>(0ULL);
        new (&shm.env_ring.slots[i].seq_end) std::atomic<uint64_t>(0ULL);
    }

    new (&shm.cmd_ring.write_idx) std::atomic<uint64_t>(0ULL);
    new (&shm.cmd_ring.read_idx) std::atomic<uint64_t>(0ULL);
    new (&shm.cmd_ring.dropped) std::atomic<uint64_t>(0ULL);

    new (&shm.collision_ring.write_idx) std::atomic<uint64_t>(0ULL);
    new (&shm.collision_ring.read_idx) std::atomic<uint64_t>(0ULL);
    new (&shm.collision_ring.dropped) std::atomic<uint64_t>(0ULL);

    new (&shm.audio_ring.write_frame) std::atomic<uint64_t>(0ULL);
    new (&shm.audio_ring.read_frame) std::atomic<uint64_t>(0ULL);
    new (&shm.audio_ring.overrun_frames) std::atomic<uint64_t>(0ULL);

    shm.render_ring.capacity       = kSnapshotRingSlots;
    shm.env_ring.capacity          = kSnapshotRingSlots;
    shm.cmd_ring.capacity          = kCommandRingCapacity;
    shm.collision_ring.capacity    = kCollisionRingSlots;
    shm.audio_ring.capacity_frames = kShmAudioFrames;
    shm.audio_ring.sample_rate_hz  = kAudioSampleRateHz;

    shm.header.magic               = kShmMagic;
    shm.header.version          = kShmProtocolVersion;
    shm.header.total_size_bytes = static_cast<uint32_t>(sizeof(ShmSharedRegion));
    shm.header.daemon_pid       = daemon_pid;
    shm.header.daemon_ready.store(1u, std::memory_order_release);
}

inline bool ShmValidateHeader(const ShmSharedRegion& shm) noexcept {
    return shm.header.magic == kShmMagic &&
           shm.header.version == kShmProtocolVersion &&
           shm.header.total_size_bytes == static_cast<uint32_t>(sizeof(ShmSharedRegion)) &&
           shm.header.daemon_ready.load(std::memory_order_acquire) == 1u;
}

// Wait-free latest-snapshot publish (Daemon -> Host)
inline uint64_t ShmPublishRenderSnapshot(ShmRenderSnapshotRing& ring, const ShmHostRenderSnapshot& snap) noexcept {
    const uint64_t next_seq = ring.write_seq.load(std::memory_order_relaxed) + 1ULL;
    ShmRenderSlot& slot     = ring.slots[next_seq & kSnapshotRingMask];
    slot.seq_begin.store(next_seq, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    slot.payload     = snap;
    slot.payload.seq = next_seq;
    slot.seq_end.store(next_seq, std::memory_order_release);
    ring.write_seq.store(next_seq, std::memory_order_release);
    return next_seq;
}

// Lock-free tear-free latest-snapshot read (Host <- Daemon)
inline bool ShmReadLatestRenderSnapshot(const ShmRenderSnapshotRing& ring, ShmHostRenderSnapshot& out) noexcept {
    for (int attempt = 0; attempt < 4; ++attempt) {
        const uint64_t target = ring.write_seq.load(std::memory_order_acquire);
        if (target == 0ULL) return false;
        const ShmRenderSlot& slot = ring.slots[target & kSnapshotRingMask];
        const uint64_t s_end = slot.seq_end.load(std::memory_order_acquire);
        if (s_end != target) continue;
        ShmHostRenderSnapshot copy = slot.payload;
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint64_t s_begin = slot.seq_begin.load(std::memory_order_relaxed);
        if (s_begin == target) {
            out = copy;
            return true;
        }
    }
    return false;
}

// Wait-free latest-env publish (Host -> Daemon)
inline uint64_t ShmPublishHostEnv(ShmHostEnvRing& ring, const ShmHostEnvInput& env) noexcept {
    const uint64_t next_seq = ring.write_seq.load(std::memory_order_relaxed) + 1ULL;
    ShmEnvSlot& slot        = ring.slots[next_seq & kSnapshotRingMask];
    slot.seq_begin.store(next_seq, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    slot.payload     = env;
    slot.payload.seq = next_seq;
    slot.seq_end.store(next_seq, std::memory_order_release);
    ring.write_seq.store(next_seq, std::memory_order_release);
    return next_seq;
}

// Lock-free tear-free latest-env read (Daemon <- Host)
inline bool ShmReadLatestHostEnv(const ShmHostEnvRing& ring, ShmHostEnvInput& out) noexcept {
    for (int attempt = 0; attempt < 4; ++attempt) {
        const uint64_t target = ring.write_seq.load(std::memory_order_acquire);
        if (target == 0ULL) return false;
        const ShmEnvSlot& slot = ring.slots[target & kSnapshotRingMask];
        const uint64_t s_end = slot.seq_end.load(std::memory_order_acquire);
        if (s_end != target) continue;
        ShmHostEnvInput copy = slot.payload;
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint64_t s_begin = slot.seq_begin.load(std::memory_order_relaxed);
        if (s_begin == target) {
            out = copy;
            return true;
        }
    }
    return false;
}

// Lock-free SPSC Command Push (Host -> Daemon)
inline bool ShmPushCommand(ShmCommandRing& ring, const ShmCommandEvent& cmd) noexcept {
    const uint64_t w = ring.write_idx.load(std::memory_order_relaxed);
    const uint64_t r = ring.read_idx.load(std::memory_order_acquire);
    if ((w - r) >= kCommandRingCapacity) {
        ring.dropped.fetch_add(1ULL, std::memory_order_relaxed);
        return false;
    }
    ShmCommandEvent& dst = ring.slots[w & kCommandRingMask];
    dst     = cmd;
    dst.seq = w + 1ULL;
    ring.write_idx.store(w + 1ULL, std::memory_order_release);
    return true;
}

// Lock-free SPSC Command Pop (Daemon <- Host)
inline bool ShmPopCommand(ShmCommandRing& ring, ShmCommandEvent& out) noexcept {
    const uint64_t r = ring.read_idx.load(std::memory_order_relaxed);
    const uint64_t w = ring.write_idx.load(std::memory_order_acquire);
    if (r == w) return false;
    out = ring.slots[r & kCommandRingMask];
    ring.read_idx.store(r + 1ULL, std::memory_order_release);
    return true;
}

// Lock-free SPSC 32m Collision Chunk Push (Host -> Daemon)
inline bool ShmPushCollisionChunk(ShmCollisionChunkRing& ring, const ShmCollisionChunkMsg& msg) noexcept {
    const uint64_t w = ring.write_idx.load(std::memory_order_relaxed);
    const uint64_t r = ring.read_idx.load(std::memory_order_acquire);
    if ((w - r) >= kCollisionRingSlots) {
        ring.dropped.fetch_add(1ULL, std::memory_order_relaxed);
        return false;
    }
    ring.slots[w & kCollisionRingMask] = msg;
    ring.write_idx.store(w + 1ULL, std::memory_order_release);
    return true;
}

// Lock-free SPSC 32m Collision Chunk Pop (Daemon <- Host)
inline bool ShmPopCollisionChunk(ShmCollisionChunkRing& ring, ShmCollisionChunkMsg& out) noexcept {
    const uint64_t r = ring.read_idx.load(std::memory_order_relaxed);
    const uint64_t w = ring.write_idx.load(std::memory_order_acquire);
    if (r == w) return false;
    out = ring.slots[r & kCollisionRingMask];
    ring.read_idx.store(r + 1ULL, std::memory_order_release);
    return true;
}

// Lock-free SPSC 48 kHz Stereo Audio Write (Daemon Core 14 -> Host)
inline uint32_t ShmAudioWrite(ShmAudioRing& ring, const float* interleaved_lr, uint32_t frame_count) noexcept {
    if (!interleaved_lr || frame_count == 0u) return 0u;
    const uint64_t w    = ring.write_frame.load(std::memory_order_relaxed);
    const uint64_t r    = ring.read_frame.load(std::memory_order_acquire);
    const uint64_t used = (w >= r) ? (w - r) : 0ULL;
    const uint64_t free_frames = (used < kShmAudioFrames) ? (kShmAudioFrames - used) : 0ULL;

    const uint32_t to_write = (frame_count <= free_frames) ? frame_count : static_cast<uint32_t>(free_frames);
    if (to_write < frame_count) {
        ring.overrun_frames.fetch_add(static_cast<uint64_t>(frame_count - to_write), std::memory_order_relaxed);
    }
    if (to_write == 0u) return 0u;

    const uint64_t off   = w & kShmAudioFrameMask;
    const uint64_t first = kShmAudioFrames - off;
    if (to_write <= first) {
        std::memcpy(&ring.interleaved_lr[off * 2u], interleaved_lr, static_cast<size_t>(to_write) * 2u * sizeof(float));
    } else {
        std::memcpy(&ring.interleaved_lr[off * 2u], interleaved_lr, static_cast<size_t>(first) * 2u * sizeof(float));
        std::memcpy(&ring.interleaved_lr[0], interleaved_lr + first * 2u,
                    static_cast<size_t>(to_write - first) * 2u * sizeof(float));
    }

    ring.write_frame.store(w + to_write, std::memory_order_release);
    return to_write;
}

// Lock-free SPSC 48 kHz Stereo Audio Read (Host <- Daemon Core 14)
inline uint32_t ShmAudioRead(ShmAudioRing& ring, float* out_interleaved_lr, uint32_t max_frames) noexcept {
    if (!out_interleaved_lr || max_frames == 0u) return 0u;
    const uint64_t r     = ring.read_frame.load(std::memory_order_relaxed);
    const uint64_t w     = ring.write_frame.load(std::memory_order_acquire);
    const uint64_t avail = (w >= r) ? (w - r) : 0ULL;
    if (avail == 0ULL) return 0u;

    const uint32_t to_read = (avail < max_frames) ? static_cast<uint32_t>(avail) : max_frames;
    const uint64_t off     = r & kShmAudioFrameMask;
    const uint64_t first   = kShmAudioFrames - off;
    if (to_read <= first) {
        std::memcpy(out_interleaved_lr, &ring.interleaved_lr[off * 2u],
                    static_cast<size_t>(to_read) * 2u * sizeof(float));
    } else {
        std::memcpy(out_interleaved_lr, &ring.interleaved_lr[off * 2u],
                    static_cast<size_t>(first) * 2u * sizeof(float));
        std::memcpy(out_interleaved_lr + first * 2u, &ring.interleaved_lr[0],
                    static_cast<size_t>(to_read - first) * 2u * sizeof(float));
    }

    ring.read_frame.store(r + to_read, std::memory_order_release);
    return to_read;
}

} // namespace fpv::shm
