// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
#include "daemon/arena.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#ifndef MAP_HUGE_SHIFT
#define MAP_HUGE_SHIFT 26
#endif
#ifndef MAP_HUGE_2MB
#define MAP_HUGE_2MB (21 << MAP_HUGE_SHIFT)
#endif
#endif

namespace fpv::sys {

namespace {

constexpr std::size_t AlignUp(std::size_t value, std::size_t align) noexcept {
    return (value + align - 1u) & ~(align - 1u);
}

constexpr std::size_t AlignDown(std::size_t value, std::size_t align) noexcept {
    return value & ~(align - 1u);
}

constexpr std::size_t FloorPow2(std::size_t value) noexcept {
    if (value == 0) return 0;
    std::size_t p = 1;
    while ((p << 1) <= value && (p << 1) > p) {
        p <<= 1;
    }
    return p;
}

void TouchPages(void* ptr, std::size_t bytes, std::size_t step_bytes) noexcept {
    if (!ptr || bytes == 0 || step_bytes == 0) return;
    auto* p = static_cast<volatile uint8_t*>(ptr);
    for (std::size_t off = 0; off < bytes; off += step_bytes) {
        p[off] = 0u;
    }
}

} // namespace

uint64_t QueryHostPhysicalRamBytes() noexcept {
#if defined(_WIN32)
    MEMORYSTATUSEX mem_stat{};
    mem_stat.dwLength = sizeof(mem_stat);
    if (GlobalMemoryStatusEx(&mem_stat)) {
        return static_cast<uint64_t>(mem_stat.ullTotalPhys);
    }
    return 16ULL << 30;
#elif defined(__linux__)
    // /proc/meminfo reports MemTotal in kB; fallback to sysconf(_SC_PHYS_PAGES)
    std::ifstream ifs("/proc/meminfo");
    if (ifs.is_open()) {
        std::string key;
        uint64_t kb = 0;
        std::string unit;
        while (ifs >> key >> kb >> unit) {
            if (key == "MemTotal:") {
                return kb * 1024ULL;
            }
        }
    }
    const long pages     = sysconf(_SC_PHYS_PAGES);
    const long page_size = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_size > 0) {
        return static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
    }
    return 16ULL << 30;
#else
    return 16ULL << 30;
#endif
}

std::size_t ComputeTargetArenaBytes(uint64_t total_phys_ram_bytes) noexcept {
    // Allow slight firmware/iGPU carveout (e.g., 64 GB DIMMs reporting ~62 GiB usable,
    // 96 GB DIMMs reporting ~91.9 GiB usable) so 64 GB & 96 GB hosts cleanly hit 8 GiB.
    constexpr uint64_t kTier64GiBThreshold = 58ULL << 30;
    constexpr uint64_t kTier32GiBThreshold = 28ULL << 30;

    if (total_phys_ram_bytes >= kTier64GiBThreshold) {
        return static_cast<std::size_t>(8ULL << 30); // 8.0 GiB on >= 64 GiB hosts
    }
    if (total_phys_ram_bytes >= kTier32GiBThreshold) {
        return static_cast<std::size_t>(2ULL << 30); // 2.0 GiB on 32 GiB hosts
    }
    return static_cast<std::size_t>(1ULL << 30);     // 1.0 GiB on <= 16 GiB hosts
}

#if defined(_WIN32)

namespace {

bool TryEnableLockMemoryPrivilege() noexcept {
    HANDLE hToken = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &hToken)) {
        return false;
    }
    TOKEN_PRIVILEGES tp{};
    tp.PrivilegeCount           = 1;
    tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
    const bool ok = LookupPrivilegeValueW(nullptr, SE_LOCK_MEMORY_NAME, &tp.Privileges[0].Luid) &&
                    AdjustTokenPrivileges(hToken, FALSE, &tp, sizeof(tp), nullptr, nullptr) &&
                    (GetLastError() == ERROR_SUCCESS);
    CloseHandle(hToken);
    return ok;
}

} // namespace

LockedArena AllocateScalablePhysicsArena(const ArenaConfig& cfg) {
    LockedArena arena{};
    arena.host_phys_ram_bytes = static_cast<std::size_t>(QueryHostPhysicalRamBytes());
    const std::size_t requested =
        (cfg.size_override_bytes > 0) ? cfg.size_override_bytes
                                      : ComputeTargetArenaBytes(arena.host_phys_ram_bytes);

    const std::size_t large_page_min = GetLargePageMinimum();
    const std::size_t align_unit     = large_page_min ? large_page_min : kLargePageSizeBytes;
    const std::size_t aligned_bytes  = AlignUp(requested, align_unit);
    const std::size_t hot_bytes      = std::min(aligned_bytes, AlignUp(cfg.hot_lock_bytes, 4096u));

    arena.size_bytes = aligned_bytes;

    // Tier 1: 2 MiB MEM_LARGE_PAGES (kernel non-pageable)
    if (cfg.try_huge_pages && large_page_min > 0 && TryEnableLockMemoryPrivilege()) {
        void* p = VirtualAlloc(nullptr, aligned_bytes, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE);
        if (p != nullptr) {
            arena.base                 = p;
            arena.raw_allocation       = p;
            arena.raw_allocation_bytes = aligned_bytes;
            arena.locked_bytes         = aligned_bytes;
            arena.tier                 = ArenaTier::LargePagesLocked;
            arena.uses_large_pages     = true;
            return arena;
        }
    }

    // Tier 2/3 base allocation: 2 MiB aligned standard pages via VirtualAlloc2
    MEM_ADDRESS_REQUIREMENTS addr_req{nullptr, nullptr, align_unit};
    MEM_EXTENDED_PARAMETER ext_param{};
    ext_param.Type    = MemExtendedParameterAddressRequirements;
    ext_param.Pointer = &addr_req;

    void* p = VirtualAlloc2(GetCurrentProcess(), nullptr, aligned_bytes,
                            MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, &ext_param, 1);
    if (!p) {
        p = VirtualAlloc(nullptr, aligned_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!p) return {};
    }

    arena.base                 = p;
    arena.raw_allocation       = p;
    arena.raw_allocation_bytes = aligned_bytes;
    arena.uses_large_pages     = false;

    TouchPages(arena.base, cfg.prefault_full_arena ? aligned_bytes : hot_bytes, 4096u);

    // Tier 2: Full VirtualLock
    SIZE_T cur_min = 0, cur_max = 0;
    DWORD cur_flags = 0;
    GetProcessWorkingSetSizeEx(GetCurrentProcess(), &cur_min, &cur_max, &cur_flags);
    const SIZE_T req_min = cur_min + aligned_bytes + (256ULL << 20);
    const SIZE_T req_max = std::max<SIZE_T>(cur_max, req_min + (512ULL << 20));
    if (SetProcessWorkingSetSizeEx(GetCurrentProcess(), req_min, req_max, QUOTA_LIMITS_HARDWS_MIN_ENABLE) &&
        VirtualLock(arena.base, aligned_bytes)) {
        arena.locked_bytes = aligned_bytes;
        arena.tier         = ArenaTier::StandardPagesFullLock;
        return arena;
    }

    // Tier 3: Hot-core 192 MiB prefix VirtualLock
    SetProcessWorkingSetSizeEx(GetCurrentProcess(), cur_min + hot_bytes + (64ULL << 20),
                               std::max<SIZE_T>(cur_max, cur_min + (512ULL << 20)), 0);
    if (VirtualLock(arena.base, hot_bytes)) {
        arena.locked_bytes = hot_bytes;
    } else {
        arena.locked_bytes = 0;
    }
    arena.tier = ArenaTier::StandardPagesHotSubLock;
    return arena;
}

void FreePhysicsArena(LockedArena& arena) noexcept {
    if (!arena.raw_allocation) return;
    if (!arena.uses_large_pages && arena.locked_bytes > 0) {
        VirtualUnlock(arena.base, arena.locked_bytes);
    }
    VirtualFree(arena.raw_allocation, 0, MEM_RELEASE);
    arena = {};
}

#elif defined(__linux__)

LockedArena AllocateScalablePhysicsArena(const ArenaConfig& cfg) {
    LockedArena arena{};
    arena.host_phys_ram_bytes = static_cast<std::size_t>(QueryHostPhysicalRamBytes());
    const std::size_t requested =
        (cfg.size_override_bytes > 0) ? cfg.size_override_bytes
                                      : ComputeTargetArenaBytes(arena.host_phys_ram_bytes);

    const long raw_page_size        = sysconf(_SC_PAGE_SIZE);
    const std::size_t page_size     = (raw_page_size > 0) ? static_cast<std::size_t>(raw_page_size) : 4096u;
    const std::size_t aligned_bytes = AlignUp(requested, kLargePageSizeBytes);
    const std::size_t hot_bytes     = std::min(aligned_bytes, AlignUp(cfg.hot_lock_bytes, page_size));
    arena.size_bytes                = aligned_bytes;

    // Tier 1: Explicit 2 MiB Linux HugePages (MAP_HUGETLB | MAP_HUGE_2MB)
    if (cfg.try_huge_pages) {
        void* hp = mmap(nullptr, aligned_bytes, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_2MB, -1, 0);
        if (hp == MAP_FAILED) {
            hp = mmap(nullptr, aligned_bytes, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
        }
        if (hp != MAP_FAILED) {
            TouchPages(hp, cfg.prefault_full_arena ? aligned_bytes : hot_bytes, kLargePageSizeBytes);
            arena.base                 = hp;
            arena.raw_allocation       = hp;
            arena.raw_allocation_bytes = aligned_bytes;
            arena.locked_bytes         = aligned_bytes; // Explicit HugeTLB pages are kernel-pinned
            arena.tier                 = ArenaTier::LargePagesLocked;
            arena.uses_large_pages     = true;
            return arena;
        }
    }

    // Tier 2/3 base allocation: 2 MiB-aligned anonymous mmap + MADV_HUGEPAGE (THP)
    const std::size_t over_bytes = aligned_bytes + kLargePageSizeBytes;
    void* raw = mmap(nullptr, over_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
        return {};
    }

    const uintptr_t raw_addr     = reinterpret_cast<uintptr_t>(raw);
    const uintptr_t aligned_addr = AlignUp(raw_addr, kLargePageSizeBytes);
    const std::size_t lead_gap   = aligned_addr - raw_addr;
    const std::size_t trail_gap  = over_bytes - lead_gap - aligned_bytes;

    // Trim unaligned head/tail guard slices so RSS & virtual space match aligned_bytes cleanly
    if (lead_gap > 0) {
        munmap(raw, lead_gap);
    }
    if (trail_gap > 0) {
        munmap(reinterpret_cast<void*>(aligned_addr + aligned_bytes), trail_gap);
    }

    void* base = reinterpret_cast<void*>(aligned_addr);
    (void)madvise(base, aligned_bytes, MADV_HUGEPAGE);

    arena.base                 = base;
    arena.raw_allocation       = base;
    arena.raw_allocation_bytes = aligned_bytes;
    arena.uses_large_pages     = false;

    // Query RLIMIT_MEMLOCK so we do not fault 8 GiB unnecessarily if mlock is capped
    struct rlimit rl{};
    uint64_t memlock_limit = 0;
    if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
        memlock_limit = (rl.rlim_cur == RLIM_INFINITY) ? UINT64_MAX : static_cast<uint64_t>(rl.rlim_cur);
    }

    // Tier 2: Full mlock of entire arena (if RLIMIT_MEMLOCK permits)
    if (memlock_limit >= static_cast<uint64_t>(aligned_bytes)) {
        TouchPages(base, cfg.prefault_full_arena ? aligned_bytes : hot_bytes, page_size);
        if (mlock(base, aligned_bytes) == 0) {
            arena.locked_bytes = aligned_bytes;
            arena.tier         = ArenaTier::StandardPagesFullLock;
            return arena;
        }
    }

    // Tier 3: Lock hot real-time prefix (target 192 MiB; gracefully clamped to RLIMIT_MEMLOCK if unconfigured)
    TouchPages(base, hot_bytes, page_size);
    std::size_t try_lock = hot_bytes;
    if (memlock_limit != UINT64_MAX && memlock_limit < static_cast<uint64_t>(try_lock)) {
        // Leave modest headroom for other process mlocks (e.g., CUDA / libgcrypt)
        try_lock = AlignDown(static_cast<std::size_t>(memlock_limit / 2ULL), page_size);
    }

    if (try_lock >= page_size && mlock(base, try_lock) == 0) {
        arena.locked_bytes = try_lock;
    } else if (try_lock > page_size) {
        // Binary-step backoff down to a lockable sub-prefix
        for (std::size_t sz = AlignDown(try_lock / 2u, page_size); sz >= page_size; sz = AlignDown(sz / 2u, page_size)) {
            if (mlock(base, sz) == 0) {
                arena.locked_bytes = sz;
                break;
            }
        }
    }

    arena.tier = ArenaTier::StandardPagesHotSubLock;
    return arena;
}

void FreePhysicsArena(LockedArena& arena) noexcept {
    if (!arena.raw_allocation || arena.raw_allocation_bytes == 0) return;
    if (!arena.uses_large_pages && arena.locked_bytes > 0) {
        munlock(arena.base, arena.locked_bytes);
    }
    munmap(arena.raw_allocation, arena.raw_allocation_bytes);
    arena = {};
}

#else

LockedArena AllocateScalablePhysicsArena(const ArenaConfig& cfg) {
    (void)cfg;
    return {};
}
void FreePhysicsArena(LockedArena& arena) noexcept { arena = {}; }

#endif

ArenaLayout SliceArenaLayout(const LockedArena& arena) noexcept {
    ArenaLayout layout{};
    if (!arena.valid()) return layout;

    auto* cursor       = static_cast<uint8_t*>(arena.base);
    std::size_t remain = arena.size_bytes;

    auto carve = [&](std::size_t bytes) -> ArenaSlice {
        const std::size_t aligned = AlignDown(std::min(bytes, remain), 4096u);
        ArenaSlice s{cursor, aligned};
        cursor += aligned;
        remain -= aligned;
        return s;
    };

    constexpr std::size_t kMiB = 1024ULL * 1024ULL;
    constexpr std::size_t kGiB = 1024ULL * kMiB;

    if (arena.size_bytes >= 8ULL * kGiB) {
        // Primary 8.0 GiB layout (SPECIFICATION.md Section 4.2), hot realtime slices placed first:
        //   512 MiB staging/LUT/IPC + 256 MiB BBL ring + 1,792 MiB F9 Rewind + 4,096 MiB Jolt/SDF LRU + 1,536 MiB headroom
        layout.staging_lut_ipc = carve(512ULL * kMiB);
        layout.blackbox_ring   = carve(256ULL * kMiB);
        layout.rewind_ring     = carve(1792ULL * kMiB);
        layout.jolt_sdf_lru    = carve(4096ULL * kMiB);
        layout.headroom        = carve(remain);
    } else if (arena.size_bytes >= 1ULL * kGiB) {
        // Scaled 1-2 GiB layout (16-32 GB host PCs)
        const std::size_t staging_sz = 128ULL * kMiB;
        const std::size_t bbl_sz     = (arena.size_bytes >= 2ULL * kGiB) ? (256ULL * kMiB) : (128ULL * kMiB);
        const std::size_t rewind_sz  = (arena.size_bytes >= 2ULL * kGiB) ? (256ULL * kMiB) : (128ULL * kMiB);
        const std::size_t lru_sz     = (arena.size_bytes >= 2ULL * kGiB) ? (1024ULL * kMiB) : (512ULL * kMiB);
        layout.staging_lut_ipc       = carve(staging_sz);
        layout.blackbox_ring         = carve(bbl_sz);
        layout.rewind_ring           = carve(rewind_sz);
        layout.jolt_sdf_lru          = carve(lru_sz);
        layout.headroom              = carve(remain);
    } else {
        // Small test override arena (< 1 GiB): proportional power-of-2 blackbox ring + clean slices
        const std::size_t staging_sz = AlignDown(arena.size_bytes / 8u, 4096u);
        const std::size_t bbl_sz     = std::max<std::size_t>(4096u, FloorPow2(arena.size_bytes / 8u));
        const std::size_t rewind_sz  = AlignDown(arena.size_bytes / 4u, 4096u);
        const std::size_t lru_sz     = AlignDown(arena.size_bytes / 3u, 4096u);
        layout.staging_lut_ipc       = carve(staging_sz);
        layout.blackbox_ring         = carve(bbl_sz);
        layout.rewind_ring           = carve(rewind_sz);
        layout.jolt_sdf_lru          = carve(lru_sz);
        layout.headroom              = carve(remain);
    }

    return layout;
}

const char* ArenaTierName(ArenaTier tier) noexcept {
    switch (tier) {
        case ArenaTier::LargePagesLocked:        return "Tier1_LargePagesLocked";
        case ArenaTier::StandardPagesFullLock:   return "Tier2_StandardPagesFullLock";
        case ArenaTier::StandardPagesHotSubLock: return "Tier3_StandardPagesHotSubLock";
        default:                                 return "Unknown";
    }
}

std::string FormatArenaSummary(const LockedArena& arena) {
    constexpr double kMiB = 1024.0 * 1024.0;
    constexpr double kGiB = 1024.0 * kMiB;
    std::ostringstream oss;
    oss << "Arena[" << ArenaTierName(arena.tier)
        << " size=" << (static_cast<double>(arena.size_bytes) / kGiB) << "GiB"
        << " locked=" << (static_cast<double>(arena.locked_bytes) / kMiB) << "MiB"
        << " hostRAM=" << (static_cast<double>(arena.host_phys_ram_bytes) / kGiB) << "GiB"
        << " hugePages=" << (arena.uses_large_pages ? "yes" : "no") << "]";
    return oss.str();
}

} // namespace fpv::sys
