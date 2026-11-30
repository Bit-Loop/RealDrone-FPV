// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// Cross-platform zero-copy SPSC shared-memory bridge:
//   - Linux native: /dev/shm/realdrone_fpv_shm (POSIX open/ftruncate/mmap MAP_SHARED)
//   - Wine Win64:   Z:\dev\shm\realdrone_fpv_shm (CreateFileW + CreateFileMappingW + MapViewOfFile)
//   - Native Win32: Local\RealDroneFPV_SHM_v1 (Named File Mapping fallback)
#pragma once

#include "libfpv_hetero/shm_protocol.h"

#include <cstdint>
#include <string>

namespace fpv::shm {

class ShmBridge {
public:
    ShmBridge() = default;
    ~ShmBridge();

    ShmBridge(const ShmBridge&) = delete;
    ShmBridge& operator=(const ShmBridge&) = delete;
    ShmBridge(ShmBridge&& other) noexcept;
    ShmBridge& operator=(ShmBridge&& other) noexcept;

    // Server (CCD1 libfpv-hetero-server): creates/truncates/maps and initializes ShmSharedRegion.
    // Pass custom posix_or_file_path for isolated tests; defaults to /dev/shm/realdrone_fpv_shm.
    bool openServer(const std::string& path = kPosixShmFilePath, bool unlink_on_close = false);

    // Client (CCD0 Host Game shim / testbed): opens and validates existing ShmSharedRegion.
    bool openClient(const std::string& path = kPosixShmFilePath,
                    ShmHostEngine engine    = ShmHostEngine::StandaloneTestbed);

    void close() noexcept;

    bool isOpen() const noexcept { return region_ != nullptr; }
    bool isServer() const noexcept { return is_server_; }
    bool usesNamedMapping() const noexcept { return uses_named_mapping_; }
    const std::string& mappedPath() const noexcept { return path_; }

    ShmSharedRegion*       region() noexcept { return region_; }
    const ShmSharedRegion* region() const noexcept { return region_; }

    // Typed lock-free channel helpers
    uint64_t publishRenderSnapshot(const ShmHostRenderSnapshot& snap) noexcept;
    bool     readLatestRenderSnapshot(ShmHostRenderSnapshot& out) const noexcept;

    uint64_t publishHostEnv(const ShmHostEnvInput& env) noexcept;
    bool     readLatestHostEnv(ShmHostEnvInput& out) const noexcept;

    bool     pushCommand(const ShmCommandEvent& cmd) noexcept;
    bool     popCommand(ShmCommandEvent& out) noexcept;

    bool     pushCollisionChunk(const ShmCollisionChunkMsg& msg) noexcept;
    bool     popCollisionChunk(ShmCollisionChunkMsg& out) noexcept;

    uint32_t writeAudioFrames(const float* interleaved_lr, uint32_t frame_count) noexcept;
    uint32_t readAudioFrames(float* out_interleaved_lr, uint32_t max_frames) noexcept;

    void     updateDaemonHeartbeat(uint64_t now_ns) noexcept;
    void     updateHostHeartbeat(uint64_t now_ns) noexcept;

private:
    ShmSharedRegion* region_             = nullptr;
    std::string      path_;
    bool             is_server_          = false;
    bool             unlink_on_close_    = false;
    bool             uses_named_mapping_ = false;
#if defined(_WIN32)
    void*            file_handle_        = nullptr;
    void*            mapping_handle_     = nullptr;
#else
    int              fd_                 = -1;
#endif
};

} // namespace fpv::shm
