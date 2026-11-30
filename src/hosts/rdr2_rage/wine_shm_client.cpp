// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// RealDrone-FPV (libfpv-hetero) — Zero-Copy Wine <-> Linux SPSC Shared-Memory Client Implementation

#include "wine_shm_client.h"

#include <chrono>
#include <cstdlib>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#else
    #include <fcntl.h>
    #include <sys/mman.h>
    #include <sys/stat.h>
    #include <unistd.h>
#endif

namespace fpv::rdr2 {

namespace {

inline uint32_t CurrentProcessIdU32() noexcept {
#if defined(_WIN32)
    return static_cast<uint32_t>(GetCurrentProcessId());
#else
    return static_cast<uint32_t>(::getpid());
#endif
}

} // namespace

uint64_t WineShmClient::MonotonicNowNs() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

WineShmClient::~WineShmClient() {
    Disconnect();
}

bool WineShmClient::Connect(const ShmClientOptions& opts) noexcept {
    Disconnect();

#if defined(_WIN32)
    // Allow overriding Z:\dev\shm\realdrone_fpv_shm via REALDRONE_SHM_PATH environment variable
    std::wstring wine_path = opts.wine_file_path;
    wchar_t env_buf[512]{};
    const DWORD env_len = GetEnvironmentVariableW(L"REALDRONE_SHM_PATH", env_buf, 512);
    if (env_len > 0 && env_len < 512) {
        wine_path.assign(env_buf, env_len);
    }

    // 1. Primary path: Zero-copy Wine <-> Linux /dev/shm file mapping (Z:\dev\shm\realdrone_fpv_shm)
    HANDLE hFile = CreateFileW(
        wine_path.c_str(),
        GENERIC_READ | GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);

    if (hFile != INVALID_HANDLE_VALUE) {
        LARGE_INTEGER file_size{};
        if (GetFileSizeEx(hFile, &file_size) &&
            static_cast<uint64_t>(file_size.QuadPart) >= sizeof(fpv::shm::ShmSharedRegion)) {
            HANDLE hMap = CreateFileMappingW(hFile, nullptr, PAGE_READWRITE, 0, 0, nullptr);
            if (hMap != nullptr) {
                void* view = MapViewOfFile(hMap, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(fpv::shm::ShmSharedRegion));
                if (view != nullptr) {
                    file_handle_    = hFile;
                    mapping_handle_ = hMap;
                    region_         = static_cast<fpv::shm::ShmSharedRegion*>(view);
                    backend_        = ShmBackendKind::WineDevShmFile;
                } else {
                    CloseHandle(hMap);
                    CloseHandle(hFile);
                }
            } else {
                CloseHandle(hFile);
            }
        } else {
            CloseHandle(hFile);
        }
    }

    // 2. Fallback path: Native Win32 Named File Mapping (Windows 11 split-process)
    if (!region_ && !opts.win32_mapping_name.empty()) {
        HANDLE hMap = OpenFileMappingW(FILE_MAP_ALL_ACCESS, FALSE, opts.win32_mapping_name.c_str());
        if (hMap != nullptr) {
            void* view = MapViewOfFile(hMap, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(fpv::shm::ShmSharedRegion));
            if (view != nullptr) {
                mapping_handle_ = hMap;
                region_         = static_cast<fpv::shm::ShmSharedRegion*>(view);
                backend_        = ShmBackendKind::Win32NamedMapping;
            } else {
                CloseHandle(hMap);
            }
        }
    }

    if (!region_) {
        return false;
    }
#else
    const int fd = ::open(opts.posix_path.c_str(), O_RDWR);
    if (fd < 0) {
        return false;
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0 ||
        static_cast<size_t>(st.st_size) < sizeof(fpv::shm::ShmSharedRegion)) {
        ::close(fd);
        return false;
    }

    void* view = ::mmap(
        nullptr, sizeof(fpv::shm::ShmSharedRegion), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (view == MAP_FAILED) {
        ::close(fd);
        return false;
    }

    fd_      = fd;
    region_  = static_cast<fpv::shm::ShmSharedRegion*>(view);
    backend_ = ShmBackendKind::PosixMmapFile;
#endif

    if (!fpv::shm::ShmValidateHeader(*region_)) {
        Disconnect();
        return false;
    }

    host_engine_ = opts.host_engine;
    observed_daemon_pid_.store(region_->header.daemon_pid, std::memory_order_release);
    last_render_seq_.store(0ULL, std::memory_order_release);
    restart_pending_.store(false, std::memory_order_release);
    last_hb_value_.store(region_->header.daemon_heartbeat_ns.load(std::memory_order_acquire),
                         std::memory_order_release);
    last_hb_local_ns_.store(MonotonicNowNs(), std::memory_order_release);

    region_->header.host_pid    = CurrentProcessIdU32();
    region_->header.host_engine = static_cast<uint32_t>(opts.host_engine);
    region_->header.host_heartbeat_ns.store(MonotonicNowNs(), std::memory_order_release);
    region_->header.host_connected.store(1u, std::memory_order_release);
    return true;
}

void WineShmClient::Disconnect() noexcept {
    if (region_) {
        region_->header.host_connected.store(0u, std::memory_order_release);
    }

#if defined(_WIN32)
    if (region_) {
        UnmapViewOfFile(region_);
        region_ = nullptr;
    }
    if (mapping_handle_) {
        CloseHandle(static_cast<HANDLE>(mapping_handle_));
        mapping_handle_ = nullptr;
    }
    if (file_handle_) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#else
    if (region_) {
        ::munmap(region_, sizeof(fpv::shm::ShmSharedRegion));
        region_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    backend_ = ShmBackendKind::None;
    observed_daemon_pid_.store(0u, std::memory_order_release);
    last_render_seq_.store(0ULL, std::memory_order_release);
    restart_pending_.store(false, std::memory_order_release);
    last_hb_value_.store(0ULL, std::memory_order_release);
    last_hb_local_ns_.store(0ULL, std::memory_order_release);
}

bool WineShmClient::ReadLatestRenderSnapshot(fpv::shm::ShmHostRenderSnapshot& out) const noexcept {
    if (!region_) return false;
    // Reject reads while daemon is shut down or mid-ShmInitializeRegion() (daemon_ready == 0)
    if (!fpv::shm::ShmValidateHeader(*region_)) {
        return false;
    }

    // Hot-swap resilience on same /dev/shm inode: detect daemon restart via either daemon_pid
    // change OR render_ring.write_seq resetting below our last observed sequence number.
    const uint32_t cur_pid   = region_->header.daemon_pid;
    const uint32_t prev_pid  = observed_daemon_pid_.load(std::memory_order_acquire);
    const uint64_t cur_wseq  = region_->render_ring.write_seq.load(std::memory_order_acquire);
    const uint64_t prev_seq  = last_render_seq_.load(std::memory_order_acquire);

    const bool pid_changed = (cur_pid != 0u && prev_pid != 0u && cur_pid != prev_pid);
    const bool seq_reset   = (prev_seq > 0ULL && cur_wseq < prev_seq);

    if (pid_changed || seq_reset) {
        observed_daemon_pid_.store(cur_pid, std::memory_order_release);
        last_render_seq_.store(0ULL, std::memory_order_release);
        daemon_restart_count_.fetch_add(1u, std::memory_order_acq_rel);
        restart_pending_.store(true, std::memory_order_release);
        last_hb_value_.store(region_->header.daemon_heartbeat_ns.load(std::memory_order_acquire),
                             std::memory_order_release);
        last_hb_local_ns_.store(MonotonicNowNs(), std::memory_order_release);

        // ShmInitializeRegion zeroes host_connected/host_pid/host_engine — re-assert our attachment!
        region_->header.host_pid    = CurrentProcessIdU32();
        region_->header.host_engine = static_cast<uint32_t>(host_engine_);
        region_->header.host_heartbeat_ns.store(MonotonicNowNs(), std::memory_order_release);
        region_->header.host_connected.store(1u, std::memory_order_release);
    } else if (cur_pid != 0u && prev_pid == 0u) {
        observed_daemon_pid_.store(cur_pid, std::memory_order_release);
    }

    if (!fpv::shm::ShmReadLatestRenderSnapshot(region_->render_ring, out)) {
        return false;
    }

    last_render_seq_.store(out.seq, std::memory_order_release);
    return true;
}

uint64_t WineShmClient::PublishHostEnv(const fpv::shm::ShmHostEnvInput& env) noexcept {
    if (!region_ || !fpv::shm::ShmValidateHeader(*region_)) return 0ULL;
    return fpv::shm::ShmPublishHostEnv(region_->env_ring, env);
}

bool WineShmClient::PushCommand(
    fpv::shm::ShmCommandType type,
    uint32_t param_u32,
    float param_f32,
    const fpv::Vec3d& pos_world_m,
    const fpv::Quatd& orientation,
    uint64_t timestamp_ns) noexcept
{
    if (!region_ || !fpv::shm::ShmValidateHeader(*region_)) return false;
    fpv::shm::ShmCommandEvent ev{};
    ev.timestamp_ns = (timestamp_ns != 0ULL) ? timestamp_ns : MonotonicNowNs();
    ev.type         = type;
    ev.param_u32    = param_u32;
    ev.param_f32    = param_f32;
    ev.pos_world_m  = pos_world_m;
    ev.orientation  = orientation;
    return fpv::shm::ShmPushCommand(region_->cmd_ring, ev);
}

bool WineShmClient::PushCollisionChunk(const fpv::shm::ShmCollisionChunkMsg& msg) noexcept {
    if (!region_ || !fpv::shm::ShmValidateHeader(*region_)) return false;
    return fpv::shm::ShmPushCollisionChunk(region_->collision_ring, msg);
}

uint32_t WineShmClient::DrainAudioStereo(float* out_interleaved_lr, uint32_t max_frames) noexcept {
    if (!region_ || !fpv::shm::ShmValidateHeader(*region_)) return 0u;
    return fpv::shm::ShmAudioRead(region_->audio_ring, out_interleaved_lr, max_frames);
}

void WineShmClient::UpdateHostHeartbeat(uint64_t now_ns) noexcept {
    if (!region_ || !fpv::shm::ShmValidateHeader(*region_)) return;
    region_->header.host_heartbeat_ns.store(now_ns, std::memory_order_release);
    if (region_->header.host_connected.load(std::memory_order_acquire) == 0u) {
        region_->header.host_pid    = CurrentProcessIdU32();
        region_->header.host_engine = static_cast<uint32_t>(host_engine_);
        region_->header.host_connected.store(1u, std::memory_order_release);
    }
}

bool WineShmClient::ConsumeDaemonRestartFlag() noexcept {
    return restart_pending_.exchange(false, std::memory_order_acq_rel);
}

bool WineShmClient::IsDaemonAlive(uint64_t now_ns, uint64_t timeout_ns) const noexcept {
    if (!region_) return false;
    if (!fpv::shm::ShmValidateHeader(*region_)) return false;
    const uint64_t hb = region_->header.daemon_heartbeat_ns.load(std::memory_order_acquire);
    if (hb == 0ULL) return true; // Daemon initialized but hasn't ticked heartbeat yet
#if defined(_WIN32)
    // Under Wine, Win32 QPC steady_clock epoch can differ from Linux CLOCK_MONOTONIC,
    // so track daemon heartbeat progression against local host monotonic time.
    const uint64_t prev_hb = last_hb_value_.load(std::memory_order_acquire);
    if (hb != prev_hb) {
        last_hb_value_.store(hb, std::memory_order_release);
        last_hb_local_ns_.store(now_ns, std::memory_order_release);
        return true;
    }
    const uint64_t last_local = last_hb_local_ns_.load(std::memory_order_acquire);
    return (now_ns <= last_local) || ((now_ns - last_local) <= timeout_ns);
#else
    return (now_ns <= hb) || ((now_ns - hb) <= timeout_ns);
#endif
}

#if !defined(_WIN32)

PosixShmTestHost::~PosixShmTestHost() {
    Destroy();
}

bool PosixShmTestHost::Create(const std::string& path, uint32_t daemon_pid) noexcept {
    Destroy();

    const int fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0600);
    if (fd < 0) {
        return false;
    }

    if (::ftruncate(fd, static_cast<off_t>(sizeof(fpv::shm::ShmSharedRegion))) != 0) {
        ::close(fd);
        ::unlink(path.c_str());
        return false;
    }

    void* view = ::mmap(
        nullptr, sizeof(fpv::shm::ShmSharedRegion), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (view == MAP_FAILED) {
        ::close(fd);
        ::unlink(path.c_str());
        return false;
    }

    path_   = path;
    fd_     = fd;
    region_ = static_cast<fpv::shm::ShmSharedRegion*>(view);
    const uint32_t pid = (daemon_pid != 0u) ? daemon_pid : static_cast<uint32_t>(::getpid());
    fpv::shm::ShmInitializeRegion(*region_, pid);
    region_->header.daemon_heartbeat_ns.store(WineShmClient::MonotonicNowNs(), std::memory_order_release);
    return true;
}

void PosixShmTestHost::Destroy() noexcept {
    if (region_) {
        ::munmap(region_, sizeof(fpv::shm::ShmSharedRegion));
        region_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    if (!path_.empty()) {
        ::unlink(path_.c_str());
        path_.clear();
    }
}

#endif // !defined(_WIN32)

} // namespace fpv::rdr2
