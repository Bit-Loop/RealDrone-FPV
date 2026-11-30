// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
//
// RealDrone-FPV (libfpv-hetero) — Async CPU Mesh-to-SdfMaterialBrick Compiler
// (Cores 11-13), Morton Z-Order Hash Table Builder & PCIe 5.0 Dirty-Brick Ring

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "jolt_world_cache.h"
#include "libfpv_hetero/gpu_types.h"
#include "libfpv_hetero/shm_protocol.h"
#include "libfpv_hetero/types.h"

namespace fpv::world {

struct SdfCompilerConfig {
    float    voxel_size_m         = 0.125f; // 8 voxels/brick -> 1.0 m^3 per brick (or 0.05m -> 0.4 m^3)
    float    narrow_band_voxels   = 3.0f;   // Active SDF band around surfaces [voxels]
    uint32_t worker_threads       = 3u;     // CCD1 Cores 11-13 worker pool (0 = sync only)
    uint32_t staging_ring_bricks  = 4096u;  // Power-of-2 dirty-brick DMA staging capacity (4096 * 2KB = 8 MiB)
    uint32_t max_bricks_per_chunk = 8192u;  // Safety cap per single chunk compilation job
};

// Open-addressed Morton-sorted GPU/CPU SdfMaterialBrick spatial hash table.
class MortonBrickHashTable {
public:
    MortonBrickHashTable() = default;

    // Sorts bricks along 3D Morton Z-order curve and builds O(1) open-addressing hash table.
    void Build(std::vector<gpu::SdfMaterialBrick> bricks, float voxel_size_m);
    void Clear();

    uint32_t LookupBrickIndex(int32_t bx, int32_t by, int32_t bz) const noexcept;
    const gpu::SdfMaterialBrick* LookupBrick(int32_t bx, int32_t by, int32_t bz) const noexcept;

    // Exact nearest-voxel lookup & trilinearly interpolated SDF lookup in world meters.
    bool SampleVoxel(const Vec3f& world_pos,
                     float&       out_sdf_m,
                     uint8_t&     out_itu_mat_id,
                     bool&        out_solid) const noexcept;

    bool SampleTrilinearSdf(const Vec3f& world_pos,
                            float&       out_sdf_m,
                            uint8_t&     out_itu_mat_id) const noexcept;

    float    VoxelSize() const noexcept { return voxel_size_m_; }
    uint32_t HashCapacity() const noexcept { return static_cast<uint32_t>(slots_.size()); }
    size_t   BrickCount() const noexcept { return bricks_.size(); }

    const std::vector<gpu::SdfMaterialBrick>& Bricks() const noexcept { return bricks_; }
    const std::vector<gpu::SdfBrickHashSlot>& HashSlots() const noexcept { return slots_; }

private:
    float                              voxel_size_m_ = 0.125f;
    std::vector<gpu::SdfMaterialBrick> bricks_;
    std::vector<gpu::SdfBrickHashSlot> slots_;
};

// 256-byte-aligned dirty-brick staging ring feeding Core 15 PCIe 5.0 CUDA Graph DMA.
class SdfBrickStagingRing {
public:
    explicit SdfBrickStagingRing(uint32_t capacity_pow2 = 4096u);
    ~SdfBrickStagingRing();

    SdfBrickStagingRing(const SdfBrickStagingRing&)            = delete;
    SdfBrickStagingRing& operator=(const SdfBrickStagingRing&) = delete;

    // Producer (Cores 11-13 worker pool): push compiled dirty bricks into ring.
    uint32_t PushBatch(const gpu::SdfMaterialBrick* bricks, uint32_t count);

    // Consumer (Core 15 CUDA Graph dispatcher): drain up to max_count bricks into pinned staging buffer.
    uint32_t DrainBatch(gpu::SdfMaterialBrick* dst_pinned, uint32_t max_count) noexcept;

    uint32_t Available() const noexcept;
    uint32_t Capacity() const noexcept { return capacity_; }
    uint64_t DroppedBricks() const noexcept { return dropped_.load(std::memory_order_relaxed); }

private:
    uint32_t               capacity_ = 0u;
    uint32_t               mask_     = 0u;
    gpu::SdfMaterialBrick* buffer_   = nullptr; // 256-byte aligned contiguous allocation

    std::mutex                        push_mutex_;
    alignas(64) std::atomic<uint64_t> write_idx_{0ULL};
    alignas(64) std::atomic<uint64_t> read_idx_{0ULL};
    alignas(64) std::atomic<uint64_t> dropped_{0ULL};
};

struct SdfCompilerStats {
    uint64_t jobs_submitted  = 0ULL;
    uint64_t jobs_completed  = 0ULL;
    uint64_t bricks_compiled = 0ULL;
    size_t   active_bricks   = 0u;
    uint32_t staging_pending = 0u;
    uint64_t staging_dropped = 0ULL;
};

class SdfBrickCompiler {
public:
    explicit SdfBrickCompiler(const SdfCompilerConfig& cfg = SdfCompilerConfig{});
    ~SdfBrickCompiler();

    SdfBrickCompiler(const SdfBrickCompiler&)            = delete;
    SdfBrickCompiler& operator=(const SdfBrickCompiler&) = delete;

    // Synchronous deterministic compilation (also publishes bricks to atlas & staging ring).
    std::vector<gpu::SdfMaterialBrick> CompileChunkSync(const ChunkGeometryDesc& desc, bool append = false);

    // Asynchronous compilation dispatched onto Cores 11-13 worker pool.
    uint64_t SubmitChunkAsync(ChunkGeometryDesc desc, bool append = false);
    uint64_t SubmitShmChunkAsync(const fpv::shm::ShmCollisionChunkMsg& msg);

    // Wait until all queued async jobs have completed.
    void WaitAllIdle();

    // Evict all compiled SDF bricks originating from a 32m world chunk.
    void EvictChunkBricks(const Vec3i& chunk_coord);

    // Drain dirty bricks staged for PCIe 5.0 DMA upload to RTX 5070 64 MiB SDF window.
    uint32_t DrainDirtyBricksForDma(gpu::SdfMaterialBrick* dst_pinned, uint32_t max_count) noexcept;

    // Build an immutable Morton-sorted GPU/CPU hash table snapshot of all active bricks.
    MortonBrickHashTable BuildHashTableSnapshot() const;

    SdfCompilerStats GetStats() const;
    float            VoxelSize() const noexcept { return cfg_.voxel_size_m; }

    // Pure stateless mesh+box-to-bricks compiler helper (no side effects on compiler atlas).
    static std::vector<gpu::SdfMaterialBrick> CompileGeometryToBricks(const ChunkGeometryDesc& desc,
                                                                      float                    voxel_size_m,
                                                                      float                    narrow_band_voxels,
                                                                      uint32_t                 max_bricks = 8192u);

private:
    struct BrickCoordHash {
        size_t operator()(const Vec3i& c) const noexcept {
            return static_cast<size_t>(gpu::HashBrickCoord(c.x, c.y, c.z));
        }
    };

    struct CompileJob {
        uint64_t          job_id    = 0ULL;
        uint64_t          evict_gen = 0ULL;
        bool              append    = false;
        ChunkGeometryDesc desc;
    };

    struct LookaheadPatchKey {
        Vec3f   centroid{};
        Vec3f   normal{};
        uint8_t itu_mat_id = 1u;
    };

    using BrickMap = std::unordered_map<Vec3i, gpu::SdfMaterialBrick, BrickCoordHash>;

    void WorkerLoop();
    void RebuildAtlasBrickLocked(const Vec3i& bc);
    void CommitCompiledBricks(const Vec3i&                              chunk_coord,
                              const std::vector<gpu::SdfMaterialBrick>& bricks,
                              bool                                      append,
                              uint64_t                                  expected_evict_gen);

    SdfCompilerConfig   cfg_{};
    SdfBrickStagingRing staging_ring_;

    mutable std::mutex                                                 atlas_mutex_;
    BrickMap                                                           brick_atlas_;
    std::unordered_map<Vec3i, BrickMap, BrickCoordHash>                chunk_bricks_;
    std::unordered_map<Vec3i, std::vector<Vec3i>, BrickCoordHash>      brick_owners_;
    std::unordered_map<Vec3i, uint64_t, BrickCoordHash>                chunk_evict_gen_;
    std::unordered_map<Vec3i, std::deque<LookaheadPatchKey>, BrickCoordHash> chunk_lookahead_keys_;

    std::mutex                                queue_mutex_;
    std::condition_variable                   queue_cv_;
    std::condition_variable                   idle_cv_;
    std::deque<CompileJob>                    job_queue_;
    std::unordered_set<Vec3i, BrickCoordHash> in_flight_chunks_;
    std::atomic<uint64_t>                     next_job_id_{1ULL};
    uint32_t                                  in_flight_ = 0u;
    bool                                      stop_      = false;
    std::vector<std::thread>                  workers_;

    std::atomic<uint64_t> jobs_submitted_{0ULL};
    std::atomic<uint64_t> jobs_completed_{0ULL};
    std::atomic<uint64_t> bricks_compiled_{0ULL};
};

} // namespace fpv::world
