// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// Scalable non-pageable DDR5 physics/world/rewind arena allocator with 3-tier fallback:
//   8 GiB on >= 64 GiB hosts | 2 GiB on 32 GiB hosts | 1 GiB on <= 16 GiB hosts
//   Tier 1: 2 MiB LargePages/HugePages -> Tier 2: Full VirtualLock/mlock -> Tier 3: 192 MiB hot-core lock.
// Zero artificial 1 GB cap.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace fpv::sys {

inline constexpr std::size_t kLargePageSizeBytes = 2ULL * 1024ULL * 1024ULL; // 2 MiB
inline constexpr std::size_t kHotCoreLockBytes   = 192ULL * 1024ULL * 1024ULL; // 192 MiB hot real-time prefix

enum class ArenaTier : uint8_t {
    LargePagesLocked        = 0, // Tier 1: MAP_HUGETLB / MEM_LARGE_PAGES (kernel-pinned 2 MiB pages)
    StandardPagesFullLock   = 1, // Tier 2: 2 MiB aligned + full mlock / VirtualLock
    StandardPagesHotSubLock = 2  // Tier 3: 2 MiB aligned + hot-core prefix locked (up to 192 MiB / rlimit)
};

struct ArenaConfig {
    std::size_t size_override_bytes = 0;     // 0 = auto-scale from host physical RAM (8 / 2 / 1 GiB)
    std::size_t hot_lock_bytes      = kHotCoreLockBytes;
    bool        prefault_full_arena = false; // If false, pre-faults hot prefix only (fast startup)
    bool        try_huge_pages      = true;
};

struct LockedArena {
    void*       base                 = nullptr; // 2 MiB aligned usable arena base
    void*       raw_allocation       = nullptr; // Internal unaligned base for munmap/VirtualFree
    std::size_t raw_allocation_bytes = 0;
    std::size_t size_bytes           = 0;       // Usable aligned arena size (e.g., 8 GiB on 96 GB host)
    std::size_t locked_bytes         = 0;       // Actual non-pageable locked bytes achieved
    std::size_t host_phys_ram_bytes  = 0;       // Detected host physical RAM
    ArenaTier   tier                 = ArenaTier::StandardPagesHotSubLock;
    bool        uses_large_pages     = false;

    bool valid() const noexcept { return base != nullptr && size_bytes > 0; }
};

struct ArenaSlice {
    uint8_t*    ptr        = nullptr;
    std::size_t size_bytes = 0;
};

// Deterministic sub-arena partitioning matching SPECIFICATION.md Section 4.2.
// Hot real-time buffers (staging/LUT/IPC + rewind/blackbox) are placed FIRST inside
// the locked low-offset prefix so Tier 3 hot-core locking protects real-time threads first.
struct ArenaLayout {
    ArenaSlice staging_lut_ipc; // Pinned PCIe 5.0 brick staging, 360-deg polar LUTs & audio/IPC rings
    ArenaSlice blackbox_ring;   // 256 MiB (or scaled pow2) lock-free FpvBlackboxRing
    ArenaSlice rewind_ring;     // Rolling F9 Instant Rewind state snapshots
    ArenaSlice jolt_sdf_lru;    // District 2km x 2km JoltPhysics BVH + SdfMaterialBrick LRU cache
    ArenaSlice headroom;        // Contiguous reserve inside the 2 MiB-aligned block
};

// Queries total physical system RAM in bytes (Linux /proc/meminfo or sysconf; Win32 GlobalMemoryStatusEx).
uint64_t QueryHostPhysicalRamBytes() noexcept;

// Pure scaling policy (zero artificial 1 GB cap):
//   >= 64 GiB RAM -> 8 GiB
//   >= 32 GiB RAM -> 2 GiB
//   <  32 GiB RAM -> 1 GiB
std::size_t ComputeTargetArenaBytes(uint64_t total_phys_ram_bytes) noexcept;

// Allocates the scalable non-pageable DDR5 arena via 3-tier fallback.
LockedArena AllocateScalablePhysicsArena(const ArenaConfig& cfg = {});

// Unlocks and releases all OS pages owned by the arena.
void FreePhysicsArena(LockedArena& arena) noexcept;

// Partitions a valid LockedArena into aligned, non-overlapping sub-arenas.
ArenaLayout SliceArenaLayout(const LockedArena& arena) noexcept;

const char* ArenaTierName(ArenaTier tier) noexcept;
std::string FormatArenaSummary(const LockedArena& arena);

// RAII convenience owner for LockedArena.
class ScopedPhysicsArena {
public:
    ScopedPhysicsArena() = default;
    explicit ScopedPhysicsArena(const ArenaConfig& cfg) : arena_(AllocateScalablePhysicsArena(cfg)) {}
    ~ScopedPhysicsArena() { FreePhysicsArena(arena_); }

    bool allocate(const ArenaConfig& cfg = {}) {
        FreePhysicsArena(arena_);
        arena_ = AllocateScalablePhysicsArena(cfg);
        return arena_.valid();
    }

    void reset() noexcept { FreePhysicsArena(arena_); }

    ScopedPhysicsArena(const ScopedPhysicsArena&) = delete;
    ScopedPhysicsArena& operator=(const ScopedPhysicsArena&) = delete;

    ScopedPhysicsArena(ScopedPhysicsArena&& o) noexcept : arena_(o.arena_) { o.arena_ = {}; }
    ScopedPhysicsArena& operator=(ScopedPhysicsArena&& o) noexcept {
        if (this != &o) {
            FreePhysicsArena(arena_);
            arena_   = o.arena_;
            o.arena_ = {};
        }
        return *this;
    }

    const LockedArena& get() const noexcept { return arena_; }
    bool valid() const noexcept { return arena_.valid(); }
    ArenaLayout layout() const noexcept { return SliceArenaLayout(arena_); }

private:
    LockedArena arena_{};
};

} // namespace fpv::sys
