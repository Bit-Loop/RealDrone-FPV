// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
#include "daemon/shm_bridge.h"

#include <utility>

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

namespace fpv::shm {

namespace {

#if defined(_WIN32)
std::wstring Utf8ToWide(const std::string& utf8) {
    if (utf8.empty()) return {};
    const int needed = MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), static_cast<int>(utf8.size()), nullptr, 0);
    if (needed <= 0) return {};
    std::wstring out(static_cast<std::size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), static_cast<int>(utf8.size()), out.data(), needed);
    return out;
}

std::wstring ResolveWin32FilePath(const std::string& path) {
    if (path.empty() || path == kPosixShmFilePath) {
        return std::wstring(kWineShmFilePathW);
    }
    return Utf8ToWide(path);
}
#endif

} // namespace

ShmBridge::~ShmBridge() {
    close();
}

ShmBridge::ShmBridge(ShmBridge&& other) noexcept
    : region_(other.region_),
      path_(std::move(other.path_)),
      is_server_(other.is_server_),
      unlink_on_close_(other.unlink_on_close_),
      uses_named_mapping_(other.uses_named_mapping_),
#if defined(_WIN32)
      file_handle_(other.file_handle_),
      mapping_handle_(other.mapping_handle_)
#else
      fd_(other.fd_)
#endif
{
    other.region_             = nullptr;
    other.is_server_          = false;
    other.unlink_on_close_    = false;
    other.uses_named_mapping_ = false;
#if defined(_WIN32)
    other.file_handle_        = nullptr;
    other.mapping_handle_     = nullptr;
#else
    other.fd_                 = -1;
#endif
}

ShmBridge& ShmBridge::operator=(ShmBridge&& other) noexcept {
    if (this != &other) {
        close();
        region_                   = other.region_;
        path_                     = std::move(other.path_);
        is_server_                = other.is_server_;
        unlink_on_close_          = other.unlink_on_close_;
        uses_named_mapping_       = other.uses_named_mapping_;
        other.region_             = nullptr;
        other.is_server_          = false;
        other.unlink_on_close_    = false;
        other.uses_named_mapping_ = false;
#if defined(_WIN32)
        file_handle_              = other.file_handle_;
        mapping_handle_           = other.mapping_handle_;
        other.file_handle_        = nullptr;
        other.mapping_handle_     = nullptr;
#else
        fd_                       = other.fd_;
        other.fd_                 = -1;
#endif
    }
    return *this;
}

#if defined(_WIN32)

bool ShmBridge::openServer(const std::string& path, bool unlink_on_close) {
    close();

    constexpr uint64_t kRegionBytes = static_cast<uint64_t>(sizeof(ShmSharedRegion));
    const DWORD size_hi             = static_cast<DWORD>((kRegionBytes >> 32) & 0xFFFFFFFFULL);
    const DWORD size_lo             = static_cast<DWORD>(kRegionBytes & 0xFFFFFFFFULL);
    const std::wstring wpath        = ResolveWin32FilePath(path);

    // 1. Prefer file-backed mapping (Z:\dev\shm\realdrone_fpv_shm under Wine or explicit path)
    HANDLE hFile = CreateFileW(wpath.c_str(), GENERIC_READ | GENERIC_WRITE,
                               FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                               OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    HANDLE hMap  = nullptr;
    bool named   = false;

    if (hFile != INVALID_HANDLE_VALUE) {
        LARGE_INTEGER li{};
        li.QuadPart = static_cast<LONGLONG>(kRegionBytes);
        SetFilePointerEx(hFile, li, nullptr, FILE_BEGIN);
        SetEndOfFile(hFile);
        hMap = CreateFileMappingW(hFile, nullptr, PAGE_READWRITE, size_hi, size_lo, nullptr);
        if (!hMap) {
            CloseHandle(hFile);
            hFile = INVALID_HANDLE_VALUE;
        }
    }

    // 2. Native Windows fallback: Win32 Named File Mapping (Local\RealDroneFPV_SHM_v1)
    if (!hMap) {
        hFile = INVALID_HANDLE_VALUE;
        hMap  = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
                                   size_hi, size_lo, kWin32NamedMappingW);
        named = (hMap != nullptr);
    }

    if (!hMap) {
        return false;
    }

    void* view = MapViewOfFile(hMap, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(ShmSharedRegion));
    if (!view) {
        CloseHandle(hMap);
        if (hFile != INVALID_HANDLE_VALUE) CloseHandle(hFile);
        return false;
    }

    region_             = static_cast<ShmSharedRegion*>(view);
    path_               = path;
    is_server_          = true;
    unlink_on_close_    = unlink_on_close;
    uses_named_mapping_ = named;
    file_handle_        = (hFile != INVALID_HANDLE_VALUE) ? static_cast<void*>(hFile) : nullptr;
    mapping_handle_     = static_cast<void*>(hMap);

    ShmInitializeRegion(*region_, static_cast<uint32_t>(GetCurrentProcessId()));
    return true;
}

bool ShmBridge::openClient(const std::string& path, ShmHostEngine engine) {
    close();

    constexpr uint64_t kRegionBytes = static_cast<uint64_t>(sizeof(ShmSharedRegion));
    const DWORD size_hi             = static_cast<DWORD>((kRegionBytes >> 32) & 0xFFFFFFFFULL);
    const DWORD size_lo             = static_cast<DWORD>(kRegionBytes & 0xFFFFFFFFULL);
    const std::wstring wpath        = ResolveWin32FilePath(path);

    // 1. Try Wine / file-backed zero-copy tmpfs path first (Z:\dev\shm\realdrone_fpv_shm)
    HANDLE hFile = CreateFileW(wpath.c_str(), GENERIC_READ | GENERIC_WRITE,
                               FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    HANDLE hMap  = nullptr;
    bool named   = false;

    if (hFile != INVALID_HANDLE_VALUE) {
        LARGE_INTEGER file_size{};
        if (GetFileSizeEx(hFile, &file_size) && static_cast<uint64_t>(file_size.QuadPart) >= kRegionBytes) {
            hMap = CreateFileMappingW(hFile, nullptr, PAGE_READWRITE, size_hi, size_lo, nullptr);
        }
        if (!hMap) {
            CloseHandle(hFile);
            hFile = INVALID_HANDLE_VALUE;
        }
    }

    // 2. Native Windows fallback: OpenFileMappingW on Local\RealDroneFPV_SHM_v1
    if (!hMap) {
        hFile = INVALID_HANDLE_VALUE;
        hMap  = OpenFileMappingW(FILE_MAP_ALL_ACCESS, FALSE, kWin32NamedMappingW);
        named = (hMap != nullptr);
    }

    if (!hMap) {
        return false;
    }

    void* view = MapViewOfFile(hMap, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(ShmSharedRegion));
    if (!view) {
        CloseHandle(hMap);
        if (hFile != INVALID_HANDLE_VALUE) CloseHandle(hFile);
        return false;
    }

    auto* reg = static_cast<ShmSharedRegion*>(view);
    if (!ShmValidateHeader(*reg)) {
        UnmapViewOfFile(view);
        CloseHandle(hMap);
        if (hFile != INVALID_HANDLE_VALUE) CloseHandle(hFile);
        return false;
    }

    region_             = reg;
    path_               = path;
    is_server_          = false;
    unlink_on_close_    = false;
    uses_named_mapping_ = named;
    file_handle_        = (hFile != INVALID_HANDLE_VALUE) ? static_cast<void*>(hFile) : nullptr;
    mapping_handle_     = static_cast<void*>(hMap);

    region_->header.host_pid    = static_cast<uint32_t>(GetCurrentProcessId());
    region_->header.host_engine = static_cast<uint32_t>(engine);
    region_->header.host_connected.store(1u, std::memory_order_release);
    return true;
}

void ShmBridge::close() noexcept {
    if (region_) {
        if (is_server_) {
            region_->header.daemon_ready.store(0u, std::memory_order_release);
        } else {
            region_->header.host_connected.store(0u, std::memory_order_release);
        }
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
    if (is_server_ && unlink_on_close_ && !uses_named_mapping_ && !path_.empty()) {
        const std::wstring wpath = ResolveWin32FilePath(path_);
        DeleteFileW(wpath.c_str());
    }
    path_.clear();
    is_server_          = false;
    unlink_on_close_    = false;
    uses_named_mapping_ = false;
}

#else

bool ShmBridge::openServer(const std::string& path, bool unlink_on_close) {
    close();

    const std::string target = path.empty() ? std::string(kPosixShmFilePath) : path;
    const int fd             = ::open(target.c_str(), O_RDWR | O_CREAT, 0666);
    if (fd < 0) {
        return false;
    }

    // Ensure Wine / companion process under same user can map read-write regardless of umask
    (void)::fchmod(fd, 0666);

    if (::ftruncate(fd, static_cast<off_t>(sizeof(ShmSharedRegion))) != 0) {
        ::close(fd);
        return false;
    }

    void* mem = ::mmap(nullptr, sizeof(ShmSharedRegion), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mem == MAP_FAILED) {
        ::close(fd);
        return false;
    }

    region_             = static_cast<ShmSharedRegion*>(mem);
    path_               = target;
    is_server_          = true;
    unlink_on_close_    = unlink_on_close;
    uses_named_mapping_ = false;
    fd_                 = fd;

    ShmInitializeRegion(*region_, static_cast<uint32_t>(::getpid()));
    return true;
}

bool ShmBridge::openClient(const std::string& path, ShmHostEngine engine) {
    close();

    const std::string target = path.empty() ? std::string(kPosixShmFilePath) : path;
    const int fd             = ::open(target.c_str(), O_RDWR);
    if (fd < 0) {
        return false;
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0 || static_cast<std::size_t>(st.st_size) < sizeof(ShmSharedRegion)) {
        ::close(fd);
        return false;
    }

    void* mem = ::mmap(nullptr, sizeof(ShmSharedRegion), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mem == MAP_FAILED) {
        ::close(fd);
        return false;
    }

    auto* reg = static_cast<ShmSharedRegion*>(mem);
    if (!ShmValidateHeader(*reg)) {
        ::munmap(mem, sizeof(ShmSharedRegion));
        ::close(fd);
        return false;
    }

    region_             = reg;
    path_               = target;
    is_server_          = false;
    unlink_on_close_    = false;
    uses_named_mapping_ = false;
    fd_                 = fd;

    region_->header.host_pid    = static_cast<uint32_t>(::getpid());
    region_->header.host_engine = static_cast<uint32_t>(engine);
    region_->header.host_connected.store(1u, std::memory_order_release);
    return true;
}

void ShmBridge::close() noexcept {
    if (region_) {
        if (is_server_) {
            region_->header.daemon_ready.store(0u, std::memory_order_release);
        } else {
            region_->header.host_connected.store(0u, std::memory_order_release);
        }
        ::munmap(region_, sizeof(ShmSharedRegion));
        region_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    if (is_server_ && unlink_on_close_ && !path_.empty()) {
        ::unlink(path_.c_str());
    }
    path_.clear();
    is_server_          = false;
    unlink_on_close_    = false;
    uses_named_mapping_ = false;
}

#endif

uint64_t ShmBridge::publishRenderSnapshot(const ShmHostRenderSnapshot& snap) noexcept {
    return region_ ? ShmPublishRenderSnapshot(region_->render_ring, snap) : 0ULL;
}

bool ShmBridge::readLatestRenderSnapshot(ShmHostRenderSnapshot& out) const noexcept {
    return region_ ? ShmReadLatestRenderSnapshot(region_->render_ring, out) : false;
}

uint64_t ShmBridge::publishHostEnv(const ShmHostEnvInput& env) noexcept {
    return region_ ? ShmPublishHostEnv(region_->env_ring, env) : 0ULL;
}

bool ShmBridge::readLatestHostEnv(ShmHostEnvInput& out) const noexcept {
    return region_ ? ShmReadLatestHostEnv(region_->env_ring, out) : false;
}

bool ShmBridge::pushCommand(const ShmCommandEvent& cmd) noexcept {
    return region_ ? ShmPushCommand(region_->cmd_ring, cmd) : false;
}

bool ShmBridge::popCommand(ShmCommandEvent& out) noexcept {
    return region_ ? ShmPopCommand(region_->cmd_ring, out) : false;
}

bool ShmBridge::pushCollisionChunk(const ShmCollisionChunkMsg& msg) noexcept {
    return region_ ? ShmPushCollisionChunk(region_->collision_ring, msg) : false;
}

bool ShmBridge::popCollisionChunk(ShmCollisionChunkMsg& out) noexcept {
    return region_ ? ShmPopCollisionChunk(region_->collision_ring, out) : false;
}

uint32_t ShmBridge::writeAudioFrames(const float* interleaved_lr, uint32_t frame_count) noexcept {
    return region_ ? ShmAudioWrite(region_->audio_ring, interleaved_lr, frame_count) : 0u;
}

uint32_t ShmBridge::readAudioFrames(float* out_interleaved_lr, uint32_t max_frames) noexcept {
    return region_ ? ShmAudioRead(region_->audio_ring, out_interleaved_lr, max_frames) : 0u;
}

void ShmBridge::updateDaemonHeartbeat(uint64_t now_ns) noexcept {
    if (region_) region_->header.daemon_heartbeat_ns.store(now_ns, std::memory_order_release);
}

void ShmBridge::updateHostHeartbeat(uint64_t now_ns) noexcept {
    if (region_) region_->header.host_heartbeat_ns.store(now_ns, std::memory_order_release);
}

} // namespace fpv::shm
