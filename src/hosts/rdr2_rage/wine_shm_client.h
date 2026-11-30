// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// RealDrone-FPV (libfpv-hetero) — Zero-Copy Wine <-> Linux SPSC Shared-Memory Client
//
// Maps the canonical fpv::shm::ShmSharedRegion across the process/OS boundary:
//   - Wine Win64 (Primary Stage 2): opens Z:\dev\shm\realdrone_fpv_shm via CreateFileW +
//     CreateFileMappingW + MapViewOfFile -> direct zero-copy DDR5 physical pages shared with
//     native Linux CCD1 libfpv-hetero-server (/dev/shm/realdrone_fpv_shm).
//   - Native Win32 fallback: opens Local\RealDroneFPV_SHM_v1 via OpenFileMappingW.
//   - Portable Linux POSIX path: opens /dev/shm/realdrone_fpv_shm (or test path) via open + mmap.

#pragma once

#include "libfpv_hetero/shm_protocol.h"

#include <atomic>
#include <cstdint>
#include <string>

namespace fpv::rdr2 {

enum class ShmBackendKind : uint8_t {
    None              = 0,
    WineDevShmFile    = 1, // Win32 CreateFileW("Z:\\dev\\shm\\realdrone_fpv_shm") + CreateFileMappingW
    Win32NamedMapping = 2, // Win32 OpenFileMappingW("Local\\RealDroneFPV_SHM_v1")
    PosixMmapFile     = 3  // Native Linux POSIX open + mmap(MAP_SHARED)
};

struct ShmClientOptions {
    std::string               posix_path         = fpv::shm::kPosixShmFilePath;
    std::wstring              wine_file_path     = fpv::shm::kWineShmFilePathW;
    std::wstring              win32_mapping_name = fpv::shm::kWin32NamedMappingW;
    fpv::shm::ShmHostEngine   host_engine        = fpv::shm::ShmHostEngine::Rdr2Vulkan;
};

class WineShmClient {
public:
    WineShmClient() = default;
    ~WineShmClient();

    WineShmClient(const WineShmClient&) = delete;
    WineShmClient& operator=(const WineShmClient&) = delete;

    // Connects to an already-initialized daemon SHM region and validates header magic/version/size.
    bool Connect(const ShmClientOptions& opts = {}) noexcept;
    void Disconnect() noexcept;

    bool           IsConnected() const noexcept { return region_ != nullptr; }
    ShmBackendKind Backend() const noexcept { return backend_; }
    const fpv::shm::ShmSharedRegion* RawRegion() const noexcept { return region_; }

    // Lock-free tear-free read of latest 6-DOF pose, rotor cone, RF state & OSD snapshot from CCD1 daemon.
    bool ReadLatestRenderSnapshot(fpv::shm::ShmHostRenderSnapshot& out) const noexcept;

    // Wait-free publish of host weather/wind/pilot anchor/CMOS viewport parameters to CCD1 daemon.
    uint64_t PublishHostEnv(const fpv::shm::ShmHostEnvInput& env) noexcept;

    // Lock-free SPSC hotkey / control command push (F7 launch, F8 overlay, F9 rewind, R respawn, F recall).
    bool PushCommand(
        fpv::shm::ShmCommandType type,
        uint32_t param_u32 = 0u,
        float param_f32 = 0.0f,
        const fpv::Vec3d& pos_world_m = {},
        const fpv::Quatd& orientation = fpv::Quatd::Identity(),
        uint64_t timestamp_ns = 0ULL) noexcept;

    // Lock-free SPSC 32m world collision chunk push (from RDR2 capsule fan or CP2077 PhysX extractor).
    bool PushCollisionChunk(const fpv::shm::ShmCollisionChunkMsg& msg) noexcept;

    // Lock-free SPSC 48 kHz stereo Farassat 1A audio drain.
    uint32_t DrainAudioStereo(float* out_interleaved_lr, uint32_t max_frames) noexcept;

    // Liveness heartbeat & hot-swap daemon-restart tracking helpers.
    void     UpdateHostHeartbeat(uint64_t now_ns) noexcept;
    bool     IsDaemonAlive(uint64_t now_ns, uint64_t timeout_ns) const noexcept;
    bool     ConsumeDaemonRestartFlag() noexcept;
    uint32_t DaemonRestartCount() const noexcept { return daemon_restart_count_.load(std::memory_order_acquire); }
    uint64_t LastRenderSeq() const noexcept { return last_render_seq_.load(std::memory_order_acquire); }

    // Monotonic host timestamp in nanoseconds.
    static uint64_t MonotonicNowNs() noexcept;

private:
    fpv::shm::ShmSharedRegion* region_      = nullptr;
    ShmBackendKind             backend_     = ShmBackendKind::None;
    fpv::shm::ShmHostEngine    host_engine_ = fpv::shm::ShmHostEngine::Rdr2Vulkan;

    mutable std::atomic<uint32_t> observed_daemon_pid_{0u};
    mutable std::atomic<uint64_t> last_render_seq_{0ULL};
    mutable std::atomic<uint32_t> daemon_restart_count_{0u};
    mutable std::atomic<bool>     restart_pending_{false};
    mutable std::atomic<uint64_t> last_hb_value_{0ULL};
    mutable std::atomic<uint64_t> last_hb_local_ns_{0ULL};

#if defined(_WIN32)
    void* file_handle_    = nullptr; // HANDLE
    void* mapping_handle_ = nullptr; // HANDLE
#else
    int   fd_             = -1;
#endif
};

#if !defined(_WIN32)
// Portable POSIX test-harness server creating & unlinking a real /dev/shm file for unit tests.
class PosixShmTestHost {
public:
    PosixShmTestHost() = default;
    ~PosixShmTestHost();

    PosixShmTestHost(const PosixShmTestHost&) = delete;
    PosixShmTestHost& operator=(const PosixShmTestHost&) = delete;

    bool Create(const std::string& path, uint32_t daemon_pid = 0u) noexcept;
    void Destroy() noexcept;

    fpv::shm::ShmSharedRegion* Region() noexcept { return region_; }
    const std::string& Path() const noexcept { return path_; }

private:
    std::string                path_;
    int                        fd_     = -1;
    fpv::shm::ShmSharedRegion* region_ = nullptr;
};
#endif

} // namespace fpv::rdr2
