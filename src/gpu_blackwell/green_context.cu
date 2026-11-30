// SPDX-License-Identifier: GPL-3.0-or-later
// CUDA 13.4 Blackwell (sm_120) 8-SM Green Context engine, 12 MiB L2 persisting
// carveout, single static VRAM arena (172 MiB Balanced128 / 710 MiB HighDomain256),
// CUDA Graph brick-streaming DMA, and all Esoteric-Pull FP16S LBM kernels.

#include "green_context.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace fpv::gpu {

namespace {

// =============================================================================
// Device Atomic Helpers & Predicates
// =============================================================================
__device__ __forceinline__ void AtomicFloatMax(float* addr, float val) noexcept {
    int* addr_i = reinterpret_cast<int*>(addr);
    int old = *addr_i;
    while (__int_as_float(old) < val) {
        const int assumed = old;
        old = atomicCAS(addr_i, assumed, __float_as_int(val));
        if (old == assumed) break;
    }
}

__device__ __forceinline__ void AtomicFloatMin(float* addr, float val) noexcept {
    int* addr_i = reinterpret_cast<int*>(addr);
    int old = *addr_i;
    while (__int_as_float(old) > val) {
        const int assumed = old;
        old = atomicCAS(addr_i, assumed, __float_as_int(val));
        if (old == assumed) break;
    }
}

__device__ __forceinline__ void AtomicSetByteBit(uint8_t* flags, uint32_t idx, uint8_t bit_mask) noexcept {
    uint32_t* word_ptr = reinterpret_cast<uint32_t*>(flags + (idx & ~3u));
    const uint32_t shift = (idx & 3u) * 8u;
    atomicOr(word_ptr, static_cast<uint32_t>(bit_mask) << shift);
}

__device__ __forceinline__ void ClampLatWind(
    Vec3f wind_mps, float inv_clat, float max_lat_speed,
    float& ux, float& uy, float& uz) noexcept
{
    ux = isfinite(wind_mps.x) ? (wind_mps.x * inv_clat) : 0.0f;
    uy = isfinite(wind_mps.y) ? (wind_mps.y * inv_clat) : 0.0f;
    uz = isfinite(wind_mps.z) ? (wind_mps.z * inv_clat) : 0.0f;
    const float u_sq = ux * ux + uy * uy + uz * uz;
    if (u_sq > max_lat_speed * max_lat_speed) {
        const float sc = max_lat_speed * rsqrtf(u_sq);
        ux *= sc;
        uy *= sc;
        uz *= sc;
    }
}

struct InnerSolidPred {
    const uint8_t* __restrict__ flags;
    __device__ __forceinline__ bool operator()(uint32_t idx) const noexcept {
        return (flags[idx] & kCellFlagSolid) != 0u;
    }
};

struct OuterSolidPred {
    const uint32_t* __restrict__ solid_bits;
    __device__ __forceinline__ bool operator()(uint32_t idx) const noexcept {
        return ((solid_bits[idx >> 5] >> (idx & 31u)) & 1u) != 0u;
    }
};

// =============================================================================
// 1. SdfMaterialBrick GPU Morton Hash Table Kernels
// =============================================================================
__global__ void ClearBrickHashKernel(
    const SimControlBlock* __restrict__ ctrl,
    SdfBrickHashSlot*      __restrict__ hash0,
    SdfBrickHashSlot*      __restrict__ hash1,
    bool                                force_clear)
{
    if (!force_clear && ctrl->brick_upload_count == 0u) return;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= kBrickHashCapacity) return;

    const uint32_t bank = ctrl->active_brick_bank & 1u;
    SdfBrickHashSlot* table = (bank == 0u) ? hash0 : hash1;
    table[tid] = SdfBrickHashSlot{0, 0, 0, kInvalidBrickIndex};
}

__global__ void InsertBrickHashKernel(
    const SimControlBlock*  __restrict__ ctrl,
    const SdfMaterialBrick* __restrict__ bricks0,
    const SdfMaterialBrick* __restrict__ bricks1,
    SdfBrickHashSlot*       __restrict__ hash0,
    SdfBrickHashSlot*       __restrict__ hash1,
    uint32_t                             explicit_count)
{
    const uint32_t count = (explicit_count > 0u) ? explicit_count : ctrl->brick_upload_count;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count || tid >= kSdfBricksPerBank) return;

    const uint32_t bank = ctrl->active_brick_bank & 1u;
    const SdfMaterialBrick* bricks = (bank == 0u) ? bricks0 : bricks1;
    SdfBrickHashSlot*       table  = (bank == 0u) ? hash0   : hash1;

    const Vec3i c = bricks[tid].world_brick_coord;
    uint32_t slot = HashBrickCoord(c.x, c.y, c.z) & kBrickHashMask;

    for (uint32_t probe = 0u; probe < kBrickHashCapacity; ++probe) {
        const uint32_t prev = atomicCAS(&table[slot].brick_index, kInvalidBrickIndex, tid);
        if (prev == kInvalidBrickIndex) {
            table[slot].bx = c.x;
            table[slot].by = c.y;
            table[slot].bz = c.z;
            return;
        }
        slot = (slot + 1u) & kBrickHashMask;
    }
}

__global__ void ClearBrickHashBankDirectKernel(SdfBrickHashSlot* __restrict__ table) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= kBrickHashCapacity) return;
    table[tid] = SdfBrickHashSlot{0, 0, 0, kInvalidBrickIndex};
}

__global__ void InsertBrickHashBankDirectKernel(
    const SdfMaterialBrick* __restrict__ bricks,
    SdfBrickHashSlot*       __restrict__ table,
    uint32_t                             brick_count)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= brick_count || tid >= kSdfBricksPerBank) return;

    const Vec3i c = bricks[tid].world_brick_coord;
    uint32_t slot = HashBrickCoord(c.x, c.y, c.z) & kBrickHashMask;

    for (uint32_t probe = 0u; probe < kBrickHashCapacity; ++probe) {
        const uint32_t prev = atomicCAS(&table[slot].brick_index, kInvalidBrickIndex, tid);
        if (prev == kInvalidBrickIndex) {
            table[slot].bx = c.x;
            table[slot].by = c.y;
            table[slot].bz = c.z;
            return;
        }
        slot = (slot + 1u) & kBrickHashMask;
    }
}

// =============================================================================
// 2. Grid Initialization & Solid Flag Update Kernels
// =============================================================================
__global__ void InitInnerGridKernel(
    const SimControlBlock*  __restrict__ ctrl,
    const SdfMaterialBrick* __restrict__ bricks0,
    const SdfMaterialBrick* __restrict__ bricks1,
    const SdfBrickHashSlot* __restrict__ hash0,
    const SdfBrickHashSlot* __restrict__ hash1,
    __half*                 __restrict__ d_inner_ddf,
    LbmMacroFP16x4*         __restrict__ d_inner_macro,
    uint8_t*                __restrict__ d_inner_flags,
    float*                  __restrict__ d_force_x,
    float*                  __restrict__ d_force_y,
    float*                  __restrict__ d_force_z)
{
    const int lx = static_cast<int>(threadIdx.x);
    const int ly = static_cast<int>(blockIdx.x);
    const int lz = static_cast<int>(blockIdx.y);

    const int wx = ctrl->inner_origin.x + lx;
    const int wy = ctrl->inner_origin.y + ly;
    const int wz = ctrl->inner_origin.z + lz;
    const uint32_t idx = TorusIndex<kInnerGridDim>(wx, wy, wz);

    const float dx = (ctrl->dx_inner_m > 0.0f) ? ctrl->dx_inner_m : kInnerDxMeters;
    const float dt = (ctrl->dt_inner_s > 0.0f) ? ctrl->dt_inner_s : kInnerDtSeconds;
    const float inv_clat = dt / dx;

    float ux = 0.0f, uy = 0.0f, uz = 0.0f;
    ClampLatWind(ctrl->ambient_wind, inv_clat, kLbmMaxLatSpeed, ux, uy, uz);

    const uint32_t bank = ctrl->active_brick_bank & 1u;
    const SdfMaterialBrick* bricks = (bank == 0u) ? bricks0 : bricks1;
    const SdfBrickHashSlot* htab   = (bank == 0u) ? hash0   : hash1;
    const uint32_t hash_mask = (ctrl->brick_hash_capacity >= 2u) ? (ctrl->brick_hash_capacity - 1u) : 0u;

    const Vec3f p_world{
        (static_cast<float>(wx) + 0.5f) * dx,
        (static_cast<float>(wy) + 0.5f) * dx,
        (static_cast<float>(wz) + 0.5f) * dx
    };
    const SdfSampleResult smp = SampleSdfVoxel(bricks, htab, hash_mask, ctrl->brick_voxel_size_m, p_world);

    uint8_t flag = kCellFlagFluid;
    if (smp.is_solid) flag |= kCellFlagSolid;
    if (lx == 0 || lx == static_cast<int>(kInnerGridDim) - 1 ||
        ly == 0 || ly == static_cast<int>(kInnerGridDim) - 1 ||
        lz == 0 || lz == static_cast<int>(kInnerGridDim) - 1) {
        flag |= kCellFlagHalo;
    }
    d_inner_flags[idx] = flag;
    d_force_x[idx] = 0.0f;
    d_force_y[idx] = 0.0f;
    d_force_z[idx] = 0.0f;

    float feq[19];
    if (smp.is_solid) {
        ComputeEquilibriumShifted(0.0f, 0.0f, 0.0f, 0.0f, feq);
        d_inner_macro[idx] = LbmMacroFP16x4{
            FloatToFP16S(0.0f), FloatToFP16S(0.0f), FloatToFP16S(0.0f), FloatToFP16S(0.0f)
        };
    } else {
        ComputeEquilibriumShifted(0.0f, ux, uy, uz, feq);
        d_inner_macro[idx] = LbmMacroFP16x4{
            FloatToFP16S(0.0f), FloatToFP16S(ux), FloatToFP16S(uy), FloatToFP16S(uz)
        };
    }
    EsotericPullWriteCellOwnSlots<kInnerGridDim>(d_inner_ddf, idx, ctrl->timestep_parity, feq);
}

template <uint32_t N>
__global__ void InitOuterGridKernel(
    const SimControlBlock*  __restrict__ ctrl,
    const SdfMaterialBrick* __restrict__ bricks0,
    const SdfMaterialBrick* __restrict__ bricks1,
    const SdfBrickHashSlot* __restrict__ hash0,
    const SdfBrickHashSlot* __restrict__ hash1,
    __half*                 __restrict__ d_outer_ddf,
    uint32_t*               __restrict__ d_outer_solid_bits)
{
    const uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t ly = blockIdx.y;
    const uint32_t lz = blockIdx.z;
    if (lx >= N) return;

    const int wx = ctrl->outer_origin.x + static_cast<int>(lx);
    const int wy = ctrl->outer_origin.y + static_cast<int>(ly);
    const int wz = ctrl->outer_origin.z + static_cast<int>(lz);
    const uint32_t idx = TorusIndex<N>(wx, wy, wz);

    const float dx = ctrl->dx_outer_m;
    const float dt = ctrl->dt_outer_s;
    const float inv_clat = dt / dx;

    float ux = 0.0f, uy = 0.0f, uz = 0.0f;
    ClampLatWind(ctrl->ambient_wind, inv_clat, kLbmMaxLatSpeed, ux, uy, uz);

    const uint32_t bank = ctrl->active_brick_bank & 1u;
    const SdfMaterialBrick* bricks = (bank == 0u) ? bricks0 : bricks1;
    const SdfBrickHashSlot* htab   = (bank == 0u) ? hash0   : hash1;
    const uint32_t hash_mask = (ctrl->brick_hash_capacity >= 2u) ? (ctrl->brick_hash_capacity - 1u) : 0u;

    const Vec3f p_world{
        (static_cast<float>(wx) + 0.5f) * dx,
        (static_cast<float>(wy) + 0.5f) * dx,
        (static_cast<float>(wz) + 0.5f) * dx
    };
    const SdfSampleResult smp = SampleSdfVoxel(bricks, htab, hash_mask, ctrl->brick_voxel_size_m, p_world);

    // Note: toroidal X wrapping shifts bit position within a warp unless we iterate physical tx!
    // To guarantee race-free 1-bit warp ballot packing, UpdateOuterSolidBitsKernel iterates physical (tx, ty, tz).
    float feq[19];
    if (smp.is_solid) {
        ComputeEquilibriumShifted(0.0f, 0.0f, 0.0f, 0.0f, feq);
    } else {
        ComputeEquilibriumShifted(0.0f, ux, uy, uz, feq);
    }
    EsotericPullWriteCellOwnSlots<N>(d_outer_ddf, idx, ctrl->outer_timestep_parity, feq);
    (void)d_outer_solid_bits;
}

// Updates inner solid & halo flags (and initializes any cell transitioning solid -> fluid).
__global__ void UpdateInnerSolidFlagsKernel(
    const SimControlBlock*  __restrict__ ctrl,
    const SdfMaterialBrick* __restrict__ bricks0,
    const SdfMaterialBrick* __restrict__ bricks1,
    const SdfBrickHashSlot* __restrict__ hash0,
    const SdfBrickHashSlot* __restrict__ hash1,
    __half*                 __restrict__ d_inner_ddf,
    LbmMacroFP16x4*         __restrict__ d_inner_macro,
    uint8_t*                __restrict__ d_inner_flags,
    bool                                 force_update)
{
    if (!force_update && ctrl->brick_upload_count == 0u) return;

    const int lx = static_cast<int>(threadIdx.x);
    const int ly = static_cast<int>(blockIdx.x);
    const int lz = static_cast<int>(blockIdx.y);

    const int wx = ctrl->inner_origin.x + lx;
    const int wy = ctrl->inner_origin.y + ly;
    const int wz = ctrl->inner_origin.z + lz;
    const uint32_t idx = TorusIndex<kInnerGridDim>(wx, wy, wz);

    const float dx = (ctrl->dx_inner_m > 0.0f) ? ctrl->dx_inner_m : kInnerDxMeters;
    const uint32_t bank = ctrl->active_brick_bank & 1u;
    const SdfMaterialBrick* bricks = (bank == 0u) ? bricks0 : bricks1;
    const SdfBrickHashSlot* htab   = (bank == 0u) ? hash0   : hash1;
    const uint32_t hash_mask = (ctrl->brick_hash_capacity >= 2u) ? (ctrl->brick_hash_capacity - 1u) : 0u;

    const Vec3f p_world{
        (static_cast<float>(wx) + 0.5f) * dx,
        (static_cast<float>(wy) + 0.5f) * dx,
        (static_cast<float>(wz) + 0.5f) * dx
    };
    const SdfSampleResult smp = SampleSdfVoxel(bricks, htab, hash_mask, ctrl->brick_voxel_size_m, p_world);

    const uint8_t old_flag = d_inner_flags[idx];
    const bool was_solid = (old_flag & kCellFlagSolid) != 0u;

    uint8_t new_flag = (old_flag & kCellFlagActuator);
    if (smp.is_solid) new_flag |= kCellFlagSolid;
    if (lx == 0 || lx == static_cast<int>(kInnerGridDim) - 1 ||
        ly == 0 || ly == static_cast<int>(kInnerGridDim) - 1 ||
        lz == 0 || lz == static_cast<int>(kInnerGridDim) - 1) {
        new_flag |= kCellFlagHalo;
    }
    d_inner_flags[idx] = new_flag;

    if (smp.is_solid && !was_solid) {
        d_inner_macro[idx] = LbmMacroFP16x4{
            FloatToFP16S(0.0f), FloatToFP16S(0.0f), FloatToFP16S(0.0f), FloatToFP16S(0.0f)
        };
    } else if (!smp.is_solid && was_solid) {
        // Newly uncovered air cell: seed clean equilibrium to avoid stale wall DDFs
        const float dt = (ctrl->dt_inner_s > 0.0f) ? ctrl->dt_inner_s : kInnerDtSeconds;
        const float inv_clat = dt / dx;
        float ux = 0.0f, uy = 0.0f, uz = 0.0f;
        ClampLatWind(ctrl->ambient_wind, inv_clat, kLbmMaxLatSpeed, ux, uy, uz);
        float feq[19];
        ComputeEquilibriumShifted(0.0f, ux, uy, uz, feq);
        EsotericPullWriteCellOwnSlots<kInnerGridDim>(d_inner_ddf, idx, ctrl->timestep_parity, feq);
        d_inner_macro[idx] = LbmMacroFP16x4{
            FloatToFP16S(0.0f), FloatToFP16S(ux), FloatToFP16S(uy), FloatToFP16S(uz)
        };
    }
}

// Race-free warp-ballot update of outer 1-bit-per-cell solid bitmask in physical torus index order!
// Iterates physical torus coords (tx, ty, tz) so each warp of 32 consecutive tx threads maps to
// ONE exact 32-bit word in d_outer_solid_bits[idx >> 5]!
// When d_outer_ddf != nullptr, any cell transitioning solid -> fluid is seeded with clean equilibrium
// in the exact upcoming outer_timestep_parity.
template <uint32_t N>
__global__ void UpdateOuterSolidBitsKernel(
    const SimControlBlock*  __restrict__ ctrl,
    const SdfMaterialBrick* __restrict__ bricks0,
    const SdfMaterialBrick* __restrict__ bricks1,
    const SdfBrickHashSlot* __restrict__ hash0,
    const SdfBrickHashSlot* __restrict__ hash1,
    __half*                 __restrict__ d_outer_ddf,
    uint32_t*               __restrict__ d_outer_solid_bits)
{
    constexpr uint32_t kMask = N - 1u;
    const uint32_t tx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t ty = blockIdx.y;
    const uint32_t tz = blockIdx.z;
    if (tx >= N) return;

    // Recover unique world cell (wx, wy, wz) in [origin, origin + N - 1] mapping to torus (tx, ty, tz)
    const int lx = static_cast<int>((tx - static_cast<uint32_t>(ctrl->outer_origin.x)) & kMask);
    const int ly = static_cast<int>((ty - static_cast<uint32_t>(ctrl->outer_origin.y)) & kMask);
    const int lz = static_cast<int>((tz - static_cast<uint32_t>(ctrl->outer_origin.z)) & kMask);

    const int wx = ctrl->outer_origin.x + lx;
    const int wy = ctrl->outer_origin.y + ly;
    const int wz = ctrl->outer_origin.z + lz;

    const float dx = ctrl->dx_outer_m;
    const uint32_t bank = ctrl->active_brick_bank & 1u;
    const SdfMaterialBrick* bricks = (bank == 0u) ? bricks0 : bricks1;
    const SdfBrickHashSlot* htab   = (bank == 0u) ? hash0   : hash1;
    const uint32_t hash_mask = (ctrl->brick_hash_capacity >= 2u) ? (ctrl->brick_hash_capacity - 1u) : 0u;

    const Vec3f p_world{
        (static_cast<float>(wx) + 0.5f) * dx,
        (static_cast<float>(wy) + 0.5f) * dx,
        (static_cast<float>(wz) + 0.5f) * dx
    };
    const SdfSampleResult smp = SampleSdfVoxel(bricks, htab, hash_mask, ctrl->brick_voxel_size_m, p_world);

    const uint32_t idx = tx + N * (ty + N * tz);
    const uint32_t word_idx = idx >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    uint32_t old_word = 0u;
    if (d_outer_ddf) {
        if (lane == 0u) {
            old_word = d_outer_solid_bits[word_idx];
        }
        old_word = __shfl_sync(0xFFFFFFFFu, old_word, 0);
    }

    const uint32_t solid_word = __ballot_sync(0xFFFFFFFFu, smp.is_solid ? 1 : 0);
    if (lane == 0u) {
        d_outer_solid_bits[word_idx] = solid_word;
    }

    if (d_outer_ddf && ((old_word & ~solid_word) != 0u)) {
        const bool uncovered = (((old_word >> lane) & 1u) != 0u) && !smp.is_solid;
        if (uncovered) {
            const float inv_clat = ctrl->dt_outer_s / dx;
            float ux = 0.0f, uy = 0.0f, uz = 0.0f;
            ClampLatWind(ctrl->ambient_wind, inv_clat, kLbmMaxLatSpeed, ux, uy, uz);
            float feq[19];
            ComputeEquilibriumShifted(0.0f, ux, uy, uz, feq);
            EsotericPullWriteCellOwnSlots<N>(d_outer_ddf, idx, ctrl->outer_timestep_parity, feq);
        }
    }
}

// =============================================================================
// 3. Zero-Copy Sliding-Torus Newly Exposed Slab Reinitialization Kernels
// =============================================================================
__device__ __forceinline__ bool IsOnExposedSlab(int l, int delta, int dim) noexcept {
    if (delta > 0) return l >= (dim - delta);
    if (delta < 0) return l < (-delta);
    return false;
}

__global__ void ReinitInnerSlidingSlabKernel(
    const SimControlBlock*  __restrict__ ctrl,
    const SdfMaterialBrick* __restrict__ bricks0,
    const SdfMaterialBrick* __restrict__ bricks1,
    const SdfBrickHashSlot* __restrict__ hash0,
    const SdfBrickHashSlot* __restrict__ hash1,
    __half*                 __restrict__ d_inner_ddf,
    LbmMacroFP16x4*         __restrict__ d_inner_macro,
    uint8_t*                __restrict__ d_inner_flags,
    float*                  __restrict__ d_force_x,
    float*                  __restrict__ d_force_y,
    float*                  __restrict__ d_force_z)
{
    const Vec3i d = ctrl->inner_delta;
    if (d.x == 0 && d.y == 0 && d.z == 0) return;

    const int lx = static_cast<int>(threadIdx.x);
    const int ly = static_cast<int>(blockIdx.x);
    const int lz = static_cast<int>(blockIdx.y);

    constexpr int kDim = static_cast<int>(kInnerGridDim);
    const bool exposed = IsOnExposedSlab(lx, d.x, kDim)
                      || IsOnExposedSlab(ly, d.y, kDim)
                      || IsOnExposedSlab(lz, d.z, kDim);

    const int wx = ctrl->inner_origin.x + lx;
    const int wy = ctrl->inner_origin.y + ly;
    const int wz = ctrl->inner_origin.z + lz;
    const uint32_t idx = TorusIndex<kInnerGridDim>(wx, wy, wz);

    // Update halo bit for all cells after origin shift (cheap bit-twiddle on 0.25 MiB L2 array)
    const bool is_halo = (lx == 0 || lx == kDim - 1 || ly == 0 || ly == kDim - 1 || lz == 0 || lz == kDim - 1);
    if (!exposed) {
        uint8_t f = d_inner_flags[idx];
        f = is_halo ? (f | kCellFlagHalo) : static_cast<uint8_t>(f & ~kCellFlagHalo);
        d_inner_flags[idx] = f;
        return;
    }

    const float dx = (ctrl->dx_inner_m > 0.0f) ? ctrl->dx_inner_m : kInnerDxMeters;
    const float dt = (ctrl->dt_inner_s > 0.0f) ? ctrl->dt_inner_s : kInnerDtSeconds;
    const float inv_clat = dt / dx;

    const uint32_t bank = ctrl->active_brick_bank & 1u;
    const SdfMaterialBrick* bricks = (bank == 0u) ? bricks0 : bricks1;
    const SdfBrickHashSlot* htab   = (bank == 0u) ? hash0   : hash1;
    const uint32_t hash_mask = (ctrl->brick_hash_capacity >= 2u) ? (ctrl->brick_hash_capacity - 1u) : 0u;

    const Vec3f p_world{
        (static_cast<float>(wx) + 0.5f) * dx,
        (static_cast<float>(wy) + 0.5f) * dx,
        (static_cast<float>(wz) + 0.5f) * dx
    };
    const SdfSampleResult smp = SampleSdfVoxel(bricks, htab, hash_mask, ctrl->brick_voxel_size_m, p_world);

    uint8_t flag = is_halo ? kCellFlagHalo : kCellFlagFluid;
    if (smp.is_solid) flag |= kCellFlagSolid;
    d_inner_flags[idx] = flag;
    d_force_x[idx] = 0.0f;
    d_force_y[idx] = 0.0f;
    d_force_z[idx] = 0.0f;

    float ux = 0.0f, uy = 0.0f, uz = 0.0f;
    if (!smp.is_solid) {
        ClampLatWind(ctrl->ambient_wind, inv_clat, kLbmMaxLatSpeed, ux, uy, uz);
    }

    float feq[19];
    ComputeEquilibriumShifted(0.0f, ux, uy, uz, feq);
    EsotericPullWriteCellOwnSlots<kInnerGridDim>(d_inner_ddf, idx, ctrl->timestep_parity, feq);
    d_inner_macro[idx] = LbmMacroFP16x4{
        FloatToFP16S(0.0f), FloatToFP16S(ux), FloatToFP16S(uy), FloatToFP16S(uz)
    };
}

template <uint32_t N>
__global__ void ReinitOuterSlidingSlabKernel(
    const SimControlBlock* __restrict__ ctrl,
    __half*                __restrict__ d_outer_ddf)
{
    const Vec3i d = ctrl->outer_delta;
    if (d.x == 0 && d.y == 0 && d.z == 0) return;

    const int lx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int ly = static_cast<int>(blockIdx.y);
    const int lz = static_cast<int>(blockIdx.z);
    if (lx >= static_cast<int>(N)) return;

    constexpr int kDim = static_cast<int>(N);
    if (!IsOnExposedSlab(lx, d.x, kDim) &&
        !IsOnExposedSlab(ly, d.y, kDim) &&
        !IsOnExposedSlab(lz, d.z, kDim)) {
        return;
    }

    const int wx = ctrl->outer_origin.x + lx;
    const int wy = ctrl->outer_origin.y + ly;
    const int wz = ctrl->outer_origin.z + lz;
    const uint32_t idx = TorusIndex<N>(wx, wy, wz);

    const float inv_clat = ctrl->dt_outer_s / ctrl->dx_outer_m;
    float ux = 0.0f, uy = 0.0f, uz = 0.0f;
    ClampLatWind(ctrl->ambient_wind, inv_clat, kLbmMaxLatSpeed, ux, uy, uz);

    float feq[19];
    ComputeEquilibriumShifted(0.0f, ux, uy, uz, feq);
    EsotericPullWriteCellOwnSlots<N>(d_outer_ddf, idx, ctrl->outer_timestep_parity, feq);
}

// =============================================================================
// 4. Actuator-Line Rotor Force Splatting (3x3x3 Normalized Gaussian Stencil)
// =============================================================================
__global__ void SplatActuatorForcesKernel(
    const SimControlBlock*      __restrict__ ctrl,
    const RotorActuatorSplat64* __restrict__ splat,
    uint8_t*                    __restrict__ d_inner_flags,
    float*                      __restrict__ d_force_x,
    float*                      __restrict__ d_force_y,
    float*                      __restrict__ d_force_z)
{
    const uint32_t tid = threadIdx.x;
    if (!splat || tid >= splat->active_count || tid >= static_cast<uint32_t>(kWakeProbeStations)) {
        return;
    }

    const float dx  = (ctrl->dx_inner_m > 0.0f) ? ctrl->dx_inner_m : kInnerDxMeters;
    const float dt  = (ctrl->dt_inner_s > 0.0f) ? ctrl->dt_inner_s : kInnerDtSeconds;
    const float rho = (ctrl->rho_air > 0.1f)    ? ctrl->rho_air    : kAirDensitySeaLevel;

    const Vec3f pos = splat->pos_world[tid];
    const Vec3f F_n = splat->force_world_n[tid];
    const float k_rad = splat->kernel_radius_m[tid];
    if (!isfinite(pos.x) || !isfinite(pos.y) || !isfinite(pos.z) ||
        !isfinite(F_n.x) || !isfinite(F_n.y) || !isfinite(F_n.z) ||
        !isfinite(k_rad)) {
        return;
    }
    if (F_n.lengthSq() <= 1e-18f) return;

    // Continuous local voxel-center coordinates inside 64^3 inner grid
    const float gx = pos.x / dx - static_cast<float>(ctrl->inner_origin.x) - 0.5f;
    const float gy = pos.y / dx - static_cast<float>(ctrl->inner_origin.y) - 0.5f;
    const float gz = pos.z / dx - static_cast<float>(ctrl->inner_origin.z) - 0.5f;

    const int cx = static_cast<int>(floorf(gx + 0.5f));
    const int cy = static_cast<int>(floorf(gy + 0.5f));
    const int cz = static_cast<int>(floorf(gz + 0.5f));

    constexpr int kDim = static_cast<int>(kInnerGridDim);
    if (cx < 2 || cx > kDim - 3 || cy < 2 || cy > kDim - 3 || cz < 2 || cz > kDim - 3) {
        return;
    }

    const float sigma_cells = fmaxf(0.75f, k_rad / dx);
    const float inv_2sig2   = 0.5f / (sigma_cells * sigma_cells);

    // First pass: accumulate normalization over non-solid 3x3x3 neighborhood
    float w_buf[27];
    uint32_t idx_buf[27];
    float w_fluid_sum = 0.0f;
    float w_free_sum  = 0.0f;
    int k = 0;

    for (int oz = -1; oz <= 1; ++oz) {
        for (int oy = -1; oy <= 1; ++oy) {
            for (int ox = -1; ox <= 1; ++ox) {
                const int lx = cx + ox;
                const int ly = cy + oy;
                const int lz = cz + oz;
                const uint32_t idx = TorusIndex<kInnerGridDim>(
                    ctrl->inner_origin.x + lx,
                    ctrl->inner_origin.y + ly,
                    ctrl->inner_origin.z + lz);
                idx_buf[k] = idx;

                const float rx = static_cast<float>(lx) - gx;
                const float ry = static_cast<float>(ly) - gy;
                const float rz = static_cast<float>(lz) - gz;
                const float w = expf(-(rx * rx + ry * ry + rz * rz) * inv_2sig2);
                w_free_sum += w;

                if ((d_inner_flags[idx] & kCellFlagSolid) != 0u) {
                    w_buf[k] = 0.0f;
                } else {
                    w_buf[k] = w;
                    w_fluid_sum += w;
                }
                ++k;
            }
        }
    }

    if (w_fluid_sum <= 1e-12f) return;

    // F_lat = (F_N / (rho * dx^3)) * (dt^2 / dx)
    // Preserve exact 100% momentum whenever >= 25% of the Gaussian kernel is in fluid;
    // smoothly bound singular concentration when a station grazes an enclosed solid corner.
    const float dx2 = dx * dx;
    const float force_to_lat = (dt * dt) / (rho * dx2 * dx2);
    const float inv_w_sum = 1.0f / fmaxf(w_fluid_sum, 0.25f * w_free_sum);

    const float fx_total = F_n.x * force_to_lat;
    const float fy_total = F_n.y * force_to_lat;
    const float fz_total = F_n.z * force_to_lat;

    for (int j = 0; j < 27; ++j) {
        const float wn = w_buf[j] * inv_w_sum;
        if (wn <= 1e-6f) continue;
        const uint32_t idx = idx_buf[j];
        atomicAdd(&d_force_x[idx], fx_total * wn);
        atomicAdd(&d_force_y[idx], fy_total * wn);
        atomicAdd(&d_force_z[idx], fz_total * wn);
        AtomicSetByteBit(d_inner_flags, idx, kCellFlagActuator);
    }
}

// =============================================================================
// 5. Inner 64^3 (4,000 Hz, 100% L2-Pinned) Esoteric-Pull LBM Kernel
//    + Inline Filippova-Hanel / Lagrava Coarse-to-Fine Halo Rescaling
// =============================================================================
template <uint32_t OuterN>
__device__ __forceinline__ bool SampleOuterForFilippovaHanel(
    const SimControlBlock* __restrict__ ctrl,
    const __half*          __restrict__ d_outer_ddf,
    const uint32_t*        __restrict__ d_outer_solid_bits,
    Vec3f                               p_world,
    float                               tau0_inner,
    float                               tau0_outer,
    float                               f_f_halo[19]) noexcept
{
    if (!d_outer_ddf || !d_outer_solid_bits) return false;
    const float dx_c = ctrl->dx_outer_m;
    const float gx = p_world.x / dx_c - 0.5f;
    const float gy = p_world.y / dx_c - 0.5f;
    const float gz = p_world.z / dx_c - 0.5f;

    const int owx = static_cast<int>(floorf(gx + 0.5f));
    const int owy = static_cast<int>(floorf(gy + 0.5f));
    const int owz = static_cast<int>(floorf(gz + 0.5f));

    const int olx = owx - ctrl->outer_origin.x;
    const int oly = owy - ctrl->outer_origin.y;
    const int olz = owz - ctrl->outer_origin.z;
    constexpr int kDimC = static_cast<int>(OuterN);
    if (olx < 1 || olx >= kDimC - 1 || oly < 1 || oly >= kDimC - 1 || olz < 1 || olz >= kDimC - 1) {
        return false;
    }

    const OuterSolidPred outer_solid{d_outer_solid_bits};
    const uint32_t oidx = TorusIndex<OuterN>(owx, owy, owz);
    if (outer_solid(oidx)) return false;

    float f_c[19];
    float drho_c = 0.0f, ux_c = 0.0f, uy_c = 0.0f, uz_c = 0.0f;
    EsotericPullReadMacroAndDdf<OuterN>(
        d_outer_ddf, owx, owy, owz, ctrl->outer_timestep_parity, outer_solid,
        f_c, drho_c, ux_c, uy_c, uz_c);

    RescaleCoarseToFineFilippovaHanel(
        drho_c, ux_c, uy_c, uz_c, f_c,
        ctrl->dx_inner_m, ctrl->dt_inner_s, tau0_inner,
        ctrl->dx_outer_m, ctrl->dt_outer_s, tau0_outer,
        f_f_halo);
    return true;
}

// Dedicated 6-face boundary halo kernel (23,816 cells = 64^3 - 62^3, visited exactly once!).
// Runs Filippova-Hanel / Lagrava coarse-to-fine non-equilibrium halo rescaling (or open ambient
// sponge) ONLY on the outer 1-cell shell, keeping StepInnerLbmEsotericPullKernel register-lean!
__global__ void ApplyInnerHaloFilippovaHanelKernel(
    const SimControlBlock* __restrict__ ctrl,
    __half*                __restrict__ d_inner_ddf,
    LbmMacroFP16x4*        __restrict__ d_inner_macro,
    const uint8_t*         __restrict__ d_inner_flags,
    const __half*          __restrict__ d_outer_ddf,
    const uint32_t*        __restrict__ d_outer_solid_bits,
    bool                                couple_from_outer)
{
    constexpr int kDim = static_cast<int>(kInnerGridDim);
    constexpr uint32_t kFaceXY = static_cast<uint32_t>(kDim * kDim);                // 4096 (x=0, x=63)
    constexpr uint32_t kFaceXZ = static_cast<uint32_t>((kDim - 2) * kDim);          // 3968 (y=0, y=63, x in 1..62)
    constexpr uint32_t kFaceYZ = static_cast<uint32_t>((kDim - 2) * (kDim - 2));    // 3844 (z=0, z=63, x,y in 1..62)
    constexpr uint32_t kTotalHalo = 2u * kFaceXY + 2u * kFaceXZ + 2u * kFaceYZ;     // 23,816 exact

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= kTotalHalo) return;

    int lx = 0, ly = 0, lz = 0;
    if (tid < 2u * kFaceXY) {
        lx = (tid < kFaceXY) ? 0 : (kDim - 1);
        const uint32_t rem = (tid < kFaceXY) ? tid : (tid - kFaceXY);
        ly = static_cast<int>(rem & 63u);
        lz = static_cast<int>(rem >> 6);
    } else if (tid < 2u * kFaceXY + 2u * kFaceXZ) {
        const uint32_t t = tid - 2u * kFaceXY;
        ly = (t < kFaceXZ) ? 0 : (kDim - 1);
        const uint32_t rem = (t < kFaceXZ) ? t : (t - kFaceXZ);
        lx = 1 + static_cast<int>(rem % static_cast<uint32_t>(kDim - 2));
        lz = static_cast<int>(rem / static_cast<uint32_t>(kDim - 2));
    } else {
        const uint32_t t = tid - (2u * kFaceXY + 2u * kFaceXZ);
        lz = (t < kFaceYZ) ? 0 : (kDim - 1);
        const uint32_t rem = (t < kFaceYZ) ? t : (t - kFaceYZ);
        lx = 1 + static_cast<int>(rem % static_cast<uint32_t>(kDim - 2));
        ly = 1 + static_cast<int>(rem / static_cast<uint32_t>(kDim - 2));
    }

    const int wx = ctrl->inner_origin.x + lx;
    const int wy = ctrl->inner_origin.y + ly;
    const int wz = ctrl->inner_origin.z + lz;
    const uint32_t idx = TorusIndex<kInnerGridDim>(wx, wy, wz);
    if ((d_inner_flags[idx] & kCellFlagSolid) != 0u) return;

    const float dx_f = (ctrl->dx_inner_m > 0.0f) ? ctrl->dx_inner_m : kInnerDxMeters;
    const float dt_f = (ctrl->dt_inner_s > 0.0f) ? ctrl->dt_inner_s : kInnerDtSeconds;
    const float nu   = (ctrl->nu_air > 0.0f)     ? ctrl->nu_air     : kAirKinViscosity;
    const float tau0_f = 0.5f + 3.0f * nu * dt_f / (dx_f * dx_f);

    float f_target[19];
    bool coupled = false;
    if (couple_from_outer && d_outer_ddf && d_outer_solid_bits) {
        const float dx_c = ctrl->dx_outer_m;
        const float dt_c = ctrl->dt_outer_s;
        const float tau0_c = 0.5f + 3.0f * nu * dt_c / (dx_c * dx_c);
        const Vec3f p_world{
            (static_cast<float>(wx) + 0.5f) * dx_f,
            (static_cast<float>(wy) + 0.5f) * dx_f,
            (static_cast<float>(wz) + 0.5f) * dx_f
        };
        if (ctrl->outer_grid_tier == static_cast<uint32_t>(OuterGridTier::HighDomain256)) {
            coupled = SampleOuterForFilippovaHanel<kOuterHighDomainDim>(
                ctrl, d_outer_ddf, d_outer_solid_bits, p_world, tau0_f, tau0_c, f_target);
        } else {
            coupled = SampleOuterForFilippovaHanel<kOuterBalancedDim>(
                ctrl, d_outer_ddf, d_outer_solid_bits, p_world, tau0_f, tau0_c, f_target);
        }
    }

    if (!coupled) {
        const float inv_clat = dt_f / dx_f;
        float uax = 0.0f, uay = 0.0f, uaz = 0.0f;
        ClampLatWind(ctrl->ambient_wind, inv_clat, kLbmMaxLatSpeed, uax, uay, uaz);
        ComputeEquilibriumShifted(0.0f, uax, uay, uaz, f_target);
    }

    // Stream Filippova-Hanel / ambient halo state directly via EsotericPullStore at the current
    // step parity (runs AFTER StepInnerLbmEsotericPullKernel, populating exact incoming populations
    // for all adjacent interior cells on the next tick with zero periodic torus wrap-around!).
    EsotericPullStore<kInnerGridDim>(d_inner_ddf, wx, wy, wz, ctrl->timestep_parity, f_target);

    float drho = f_target[0];
    float mx = 0.0f, my = 0.0f, mz = 0.0f;
#pragma unroll
    for (int i = 1; i < 19; ++i) {
        drho += f_target[i];
        mx   += static_cast<float>(D3Q19Cx(i)) * f_target[i];
        my   += static_cast<float>(D3Q19Cy(i)) * f_target[i];
        mz   += static_cast<float>(D3Q19Cz(i)) * f_target[i];
    }
    const float inv_r = 1.0f / (1.0f + drho);
    d_inner_macro[idx] = LbmMacroFP16x4{
        FloatToFP16S(drho), FloatToFP16S(mx * inv_r), FloatToFP16S(my * inv_r), FloatToFP16S(mz * inv_r)
    };
}

// High-occupancy, 100% L2-pinned 64^3 Esoteric-Pull kernel (physical torus order for 128B coalescing!).
// Executes strictly on interior fluid cells (1..62); halo cells are handled without warp divergence
// by ApplyInnerHaloFilippovaHanelKernel right after this kernel.
__global__ void StepInnerLbmEsotericPullKernel(
    const SimControlBlock* __restrict__ ctrl,
    __half*                __restrict__ d_inner_ddf,
    LbmMacroFP16x4*        __restrict__ d_inner_macro,
    uint8_t*               __restrict__ d_inner_flags,
    float*                 __restrict__ d_force_x,
    float*                 __restrict__ d_force_y,
    float*                 __restrict__ d_force_z)
{
    const uint32_t tx = threadIdx.x & 63u;
    const uint32_t ty = (blockIdx.x << 1) | (threadIdx.x >> 6);
    const uint32_t tz = blockIdx.y;
    const uint32_t idx = tx + kInnerGridDim * (ty + kInnerGridDim * tz);

    const uint8_t flag = d_inner_flags[idx];
    if ((flag & (kCellFlagSolid | kCellFlagHalo)) != 0u) {
        if ((flag & kCellFlagSolid) != 0u) {
            // Esoteric Pull 2nd-order half-way bounce-back: solid cells skip collision completely!
            d_inner_macro[idx] = LbmMacroFP16x4{
                FloatToFP16S(0.0f), FloatToFP16S(0.0f), FloatToFP16S(0.0f), FloatToFP16S(0.0f)
            };
        }
        return;
    }

    const uint32_t parity = ctrl->timestep_parity;
    const float dx_f = (ctrl->dx_inner_m > 0.0f) ? ctrl->dx_inner_m : kInnerDxMeters;
    const float dt_f = (ctrl->dt_inner_s > 0.0f) ? ctrl->dt_inner_s : kInnerDtSeconds;
    const float nu   = (ctrl->nu_air > 0.0f)     ? ctrl->nu_air     : kAirKinViscosity;
    const float tau0_f = 0.5f + 3.0f * nu * dt_f / (dx_f * dx_f);

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    if ((flag & kCellFlagActuator) != 0u) {
        fx = d_force_x[idx];
        fy = d_force_y[idx];
        fz = d_force_z[idx];
        d_force_x[idx] = 0.0f;
        d_force_y[idx] = 0.0f;
        d_force_z[idx] = 0.0f;
        d_inner_flags[idx] = static_cast<uint8_t>(flag & ~kCellFlagActuator);
        const float f_sq = fx * fx + fy * fy + fz * fz;
        constexpr float kMaxF2 = kLbmMaxLatForce * kLbmMaxLatForce;
        if (!(f_sq <= kMaxF2)) {
            if (f_sq > kMaxF2 && f_sq < 1.0e30f) {
                const float sc = kLbmMaxLatForce * rsqrtf(f_sq);
                fx *= sc; fy *= sc; fz *= sc;
            } else {
                fx = 0.0f; fy = 0.0f; fz = 0.0f;
            }
        }
    }

    const InnerSolidPred solid_pred{d_inner_flags};
    float drho = 0.0f, ux = 0.0f, uy = 0.0f, uz = 0.0f;
    EsotericPullFusedStep<kInnerGridDim, true>(
        d_inner_ddf, tx, ty, tz, parity, solid_pred,
        fx, fy, fz, tau0_f,
        drho, ux, uy, uz);

    d_inner_macro[idx] = LbmMacroFP16x4{
        FloatToFP16S(drho), FloatToFP16S(ux), FloatToFP16S(uy), FloatToFP16S(uz)
    };
}

// =============================================================================
// 6. Outer Canyon Esoteric-Pull LBM Kernel (128^3 @ 500 Hz OR 256^3 @ 125 Hz)
//    Runs in 100% cache-line-aligned physical torus order (tx, ty, tz) with a
//    27-word warp-parallel solid check skipping all 18 neighbor checks in air!
//    Far-field 6-face boundary shell runs separately in ApplyOuterBoundaryKernel
//    so interior warps have zero divergence and zero periodic torus wrap-around.
// =============================================================================
template <uint32_t N>
__global__ void ApplyOuterBoundaryKernel(
    const SimControlBlock* __restrict__ ctrl,
    __half*                __restrict__ d_outer_ddf,
    const uint32_t*        __restrict__ d_outer_solid_bits)
{
    constexpr int kDim = static_cast<int>(N);
    constexpr uint32_t kFaceXY = static_cast<uint32_t>(kDim * kDim);
    constexpr uint32_t kFaceXZ = static_cast<uint32_t>((kDim - 2) * kDim);
    constexpr uint32_t kFaceYZ = static_cast<uint32_t>((kDim - 2) * (kDim - 2));
    constexpr uint32_t kTotalBnd = 2u * kFaceXY + 2u * kFaceXZ + 2u * kFaceYZ;

    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= kTotalBnd) return;

    int lx = 0, ly = 0, lz = 0;
    if (tid < 2u * kFaceXY) {
        lx = (tid < kFaceXY) ? 0 : (kDim - 1);
        const uint32_t rem = (tid < kFaceXY) ? tid : (tid - kFaceXY);
        ly = static_cast<int>(rem & (N - 1u));
        lz = static_cast<int>(rem / N);
    } else if (tid < 2u * kFaceXY + 2u * kFaceXZ) {
        const uint32_t t = tid - 2u * kFaceXY;
        ly = (t < kFaceXZ) ? 0 : (kDim - 1);
        const uint32_t rem = (t < kFaceXZ) ? t : (t - kFaceXZ);
        lx = 1 + static_cast<int>(rem % static_cast<uint32_t>(kDim - 2));
        lz = static_cast<int>(rem / static_cast<uint32_t>(kDim - 2));
    } else {
        const uint32_t t = tid - (2u * kFaceXY + 2u * kFaceXZ);
        lz = (t < kFaceYZ) ? 0 : (kDim - 1);
        const uint32_t rem = (t < kFaceYZ) ? t : (t - kFaceYZ);
        lx = 1 + static_cast<int>(rem % static_cast<uint32_t>(kDim - 2));
        ly = 1 + static_cast<int>(rem / static_cast<uint32_t>(kDim - 2));
    }

    const int wx = ctrl->outer_origin.x + lx;
    const int wy = ctrl->outer_origin.y + ly;
    const int wz = ctrl->outer_origin.z + lz;
    const uint32_t idx = TorusIndex<N>(wx, wy, wz);
    const OuterSolidPred solid_pred{d_outer_solid_bits};
    if (solid_pred(idx)) return;

    const float inv_clat = ctrl->dt_outer_s / ctrl->dx_outer_m;
    float sp_ux = 0.0f, sp_uy = 0.0f, sp_uz = 0.0f;
    ClampLatWind(ctrl->ambient_wind, inv_clat, kLbmMaxLatSpeed, sp_ux, sp_uy, sp_uz);
    float feq[19];
    ComputeEquilibriumShifted(0.0f, sp_ux, sp_uy, sp_uz, feq);
    EsotericPullStore<N>(d_outer_ddf, wx, wy, wz, ctrl->outer_timestep_parity, feq);
}

template <uint32_t N>
__global__ void StepOuterLbmEsotericPullKernel(
    const SimControlBlock* __restrict__ ctrl,
    __half*                __restrict__ d_outer_ddf,
    const uint32_t*        __restrict__ d_outer_solid_bits)
{
    constexpr uint32_t kMask = N - 1u;
    constexpr uint32_t kWordsPerRow = N >> 5;
    constexpr uint32_t kWordMaskX   = kWordsPerRow - 1u;

    const uint32_t tx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t ty = blockIdx.y;
    const uint32_t tz = blockIdx.z;
    if (tx >= N) return;

    // Warp-parallel 3x3x3 neighborhood solid check (lanes 0..26 each inspect 1 adjacent 32-cell word)
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t nb_word = 0u;
    if (lane < 27u) {
        const uint32_t tx_word = tx >> 5;
        const int ox = static_cast<int>(lane % 3u) - 1;
        const int oy = static_cast<int>((lane / 3u) % 3u) - 1;
        const int oz = static_cast<int>(lane / 9u) - 1;
        const uint32_t wx_w = (tx_word + static_cast<uint32_t>(ox)) & kWordMaskX;
        const uint32_t wy_w = (ty + static_cast<uint32_t>(oy)) & kMask;
        const uint32_t wz_w = (tz + static_cast<uint32_t>(oz)) & kMask;
        nb_word = d_outer_solid_bits[wx_w + kWordsPerRow * (wy_w + N * wz_w)];
    }
    const bool warp_has_solid = (__ballot_sync(0xFFFFFFFFu, nb_word != 0u) != 0u);

    // Skip outermost 1-cell far-field boundary (handled non-divergently by ApplyOuterBoundaryKernel)
    const uint32_t lx = (tx - static_cast<uint32_t>(ctrl->outer_origin.x)) & kMask;
    const uint32_t ly = (ty - static_cast<uint32_t>(ctrl->outer_origin.y)) & kMask;
    const uint32_t lz = (tz - static_cast<uint32_t>(ctrl->outer_origin.z)) & kMask;
    if (lx == 0u || lx == kMask || ly == 0u || ly == kMask || lz == 0u || lz == kMask) {
        return;
    }

    const uint32_t idx = tx + N * (ty + N * tz);
    const OuterSolidPred solid_pred{d_outer_solid_bits};
    if (warp_has_solid && solid_pred(idx)) {
        return;
    }

    const uint32_t parity = ctrl->outer_timestep_parity;
    const float dx = ctrl->dx_outer_m;
    const float dt = ctrl->dt_outer_s;
    const float nu = (ctrl->nu_air > 0.0f) ? ctrl->nu_air : kAirKinViscosity;
    const float tau0 = 0.5f + 3.0f * nu * dt / (dx * dx);

    float drho = 0.0f, ux = 0.0f, uy = 0.0f, uz = 0.0f;
    if (!warp_has_solid) {
        EsotericPullFusedStep<N, false>(
            d_outer_ddf, tx, ty, tz, parity, solid_pred,
            0.0f, 0.0f, 0.0f, tau0,
            drho, ux, uy, uz);
    } else {
        EsotericPullFusedStep<N, true>(
            d_outer_ddf, tx, ty, tz, parity, solid_pred,
            0.0f, 0.0f, 0.0f, tau0,
            drho, ux, uy, uz);
    }
}

// =============================================================================
// 7. Fine-to-Coarse Restriction Kernel (Inner 64^3 -> Overlapping Outer Cells)
// =============================================================================
template <uint32_t OuterN>
__global__ void RestrictFineToCoarseKernel(
    const SimControlBlock* __restrict__ ctrl,
    const LbmMacroFP16x4*  __restrict__ d_inner_macro,
    const uint8_t*         __restrict__ d_inner_flags,
    __half*                __restrict__ d_outer_ddf,
    const uint32_t*        __restrict__ d_outer_solid_bits)
{
    // Covers a 16x16x16 coarse sub-box overlapping the 3.2m^3 inner box (16 * 0.25 = 4.0m)
    const int rx = static_cast<int>(threadIdx.x);
    const int ry = static_cast<int>(blockIdx.x);
    const int rz = static_cast<int>(blockIdx.y);

    const float dx_f = ctrl->dx_inner_m;
    const float dx_c = ctrl->dx_outer_m;
    const float inner_min_x = static_cast<float>(ctrl->inner_origin.x) * dx_f;
    const float inner_min_y = static_cast<float>(ctrl->inner_origin.y) * dx_f;
    const float inner_min_z = static_cast<float>(ctrl->inner_origin.z) * dx_f;

    const int base_owx = static_cast<int>(floorf(inner_min_x / dx_c));
    const int base_owy = static_cast<int>(floorf(inner_min_y / dx_c));
    const int base_owz = static_cast<int>(floorf(inner_min_z / dx_c));

    const int owx = base_owx + rx;
    const int owy = base_owy + ry;
    const int owz = base_owz + rz;

    const int olx = owx - ctrl->outer_origin.x;
    const int oly = owy - ctrl->outer_origin.y;
    const int olz = owz - ctrl->outer_origin.z;
    constexpr int kDimC = static_cast<int>(OuterN);
    if (olx < 2 || olx >= kDimC - 2 || oly < 2 || oly >= kDimC - 2 || olz < 2 || olz >= kDimC - 2) {
        return;
    }

    const uint32_t oidx = TorusIndex<OuterN>(owx, owy, owz);
    const OuterSolidPred outer_solid{d_outer_solid_bits};
    if (outer_solid(oidx)) return;

    // Coarse cell world center -> inner fine cell center
    const float cx_m = (static_cast<float>(owx) + 0.5f) * dx_c;
    const float cy_m = (static_cast<float>(owy) + 0.5f) * dx_c;
    const float cz_m = (static_cast<float>(owz) + 0.5f) * dx_c;

    const int flx_c = static_cast<int>(floorf(cx_m / dx_f)) - ctrl->inner_origin.x;
    const int fly_c = static_cast<int>(floorf(cy_m / dx_f)) - ctrl->inner_origin.y;
    const int flz_c = static_cast<int>(floorf(cz_m / dx_f)) - ctrl->inner_origin.z;

    // Require strict interior margin (4 fine cells inside the 64^3 box)
    constexpr int kDimF = static_cast<int>(kInnerGridDim);
    if (flx_c < 4 || flx_c >= kDimF - 4 || fly_c < 4 || fly_c >= kDimF - 4 || flz_c < 4 || flz_c >= kDimF - 4) {
        return;
    }

    // Volume average over 3x3x3 fine stencil around coarse center
    float sum_drho = 0.0f, sum_ux = 0.0f, sum_uy = 0.0f, sum_uz = 0.0f;
    int valid_cnt = 0;

    for (int oz = -1; oz <= 1; ++oz) {
        for (int oy = -1; oy <= 1; ++oy) {
            for (int ox = -1; ox <= 1; ++ox) {
                const uint32_t fidx = TorusIndex<kInnerGridDim>(
                    ctrl->inner_origin.x + flx_c + ox,
                    ctrl->inner_origin.y + fly_c + oy,
                    ctrl->inner_origin.z + flz_c + oz);
                if ((d_inner_flags[fidx] & kCellFlagSolid) != 0u) continue;
                const LbmMacroFP16x4 m = d_inner_macro[fidx];
                sum_drho += FP16SToFloat(m.drho);
                sum_ux   += FP16SToFloat(m.ux);
                sum_uy   += FP16SToFloat(m.uy);
                sum_uz   += FP16SToFloat(m.uz);
                ++valid_cnt;
            }
        }
    }

    if (valid_cnt == 0) return;

    const float inv_n = 1.0f / static_cast<float>(valid_cnt);
    const float c_lat_f = dx_f / ctrl->dt_inner_s;
    const float c_lat_c = dx_c / ctrl->dt_outer_s;
    const float f_to_c  = c_lat_f / c_lat_c;

    float drho_c = (sum_drho * inv_n) * f_to_c * f_to_c;
    float ux_c   = (sum_ux   * inv_n) * f_to_c;
    float uy_c   = (sum_uy   * inv_n) * f_to_c;
    float uz_c   = (sum_uz   * inv_n) * f_to_c;

    // Keep coarse cell strictly subsonic (Ma_lat <= 0.395 <= 0.40)
    drho_c = fminf(fmaxf(drho_c, -0.15f), 0.15f);
    const float u2 = ux_c * ux_c + uy_c * uy_c + uz_c * uz_c;
    if (u2 > kLbmMaxLatSpeed * kLbmMaxLatSpeed) {
        const float sc = kLbmMaxLatSpeed * rsqrtf(u2);
        ux_c *= sc;
        uy_c *= sc;
        uz_c *= sc;
    }

    float feq_c[19];
    ComputeEquilibriumShifted(drho_c, ux_c, uy_c, uz_c, feq_c);
    EsotericPullWriteCellOwnSlots<OuterN>(d_outer_ddf, oidx, ctrl->outer_timestep_parity, feq_c);
}

// =============================================================================
// 8. 64-Station Trilinear Inner Wake Probe Kernel
// =============================================================================
__global__ void ProbeWake64Kernel(
    const SimControlBlock* __restrict__ ctrl,
    const LbmMacroFP16x4*  __restrict__ d_inner_macro,
    const uint8_t*         __restrict__ d_inner_flags,
    RotorWakeProbe64*      __restrict__ d_probe)
{
    __shared__ uint32_t s_valid_lo;
    __shared__ uint32_t s_valid_hi;
    __shared__ float    s_max_mach;

    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        s_valid_lo = 0u;
        s_valid_hi = 0u;
        s_max_mach = 0.0f;
    }
    __syncthreads();

    if (!d_probe || tid >= static_cast<uint32_t>(kWakeProbeStations)) return;

    const float dx  = (ctrl->dx_inner_m > 0.0f) ? ctrl->dx_inner_m : kInnerDxMeters;
    const float dt  = (ctrl->dt_inner_s > 0.0f) ? ctrl->dt_inner_s : kInnerDtSeconds;
    const float rho = (ctrl->rho_air > 0.1f)    ? ctrl->rho_air    : kAirDensitySeaLevel;
    const float c_lat = dx / dt;
    const float cs2_phys = (c_lat * c_lat) * kLbmCsSq;

    const Vec3f p = d_probe->probe_pos_world[tid];
    const bool p_finite = isfinite(p.x) && isfinite(p.y) && isfinite(p.z);
    const float gx = p_finite ? (p.x / dx - static_cast<float>(ctrl->inner_origin.x) - 0.5f) : -100.0f;
    const float gy = p_finite ? (p.y / dx - static_cast<float>(ctrl->inner_origin.y) - 0.5f) : -100.0f;
    const float gz = p_finite ? (p.z / dx - static_cast<float>(ctrl->inner_origin.z) - 0.5f) : -100.0f;

    const int x0 = static_cast<int>(floorf(gx));
    const int y0 = static_cast<int>(floorf(gy));
    const int z0 = static_cast<int>(floorf(gz));

    constexpr int kDim = static_cast<int>(kInnerGridDim);
    const bool in_bounds = p_finite &&
                           (x0 >= 0 && x0 < kDim - 1 &&
                            y0 >= 0 && y0 < kDim - 1 &&
                            z0 >= 0 && z0 < kDim - 1);

    if (in_bounds) {
        const float fx = fminf(fmaxf(gx - static_cast<float>(x0), 0.0f), 1.0f);
        const float fy = fminf(fmaxf(gy - static_cast<float>(y0), 0.0f), 1.0f);
        const float fz = fminf(fmaxf(gz - static_cast<float>(z0), 0.0f), 1.0f);

        float drho_fluid = 0.0f;
        float drho_avg   = 0.0f;
        float w_fluid    = 0.0f;
        int   n_fluid    = 0;
        float ux = 0.0f, uy = 0.0f, uz = 0.0f;
#pragma unroll
        for (int oz = 0; oz <= 1; ++oz) {
            const float wz = oz ? fz : (1.0f - fz);
#pragma unroll
            for (int oy = 0; oy <= 1; ++oy) {
                const float wy = oy ? fy : (1.0f - fy);
#pragma unroll
                for (int ox = 0; ox <= 1; ++ox) {
                    const float wx = ox ? fx : (1.0f - fx);
                    const float w = wx * wy * wz;
                    const uint32_t idx = TorusIndex<kInnerGridDim>(
                        ctrl->inner_origin.x + x0 + ox,
                        ctrl->inner_origin.y + y0 + oy,
                        ctrl->inner_origin.z + z0 + oz);
                    const bool is_solid = d_inner_flags && ((d_inner_flags[idx] & kCellFlagSolid) != 0u);
                    const LbmMacroFP16x4 m = d_inner_macro[idx];
                    // Velocity interpolates smoothly to 0 at solid corners (no-slip C0 boundary layer);
                    // pressure perturbation normalizes over fluid corners to satisfy dp/dn = 0 at walls.
                    if (!is_solid) {
                        const float c_drho = FP16SToFloat(m.drho);
                        drho_fluid += w * c_drho;
                        drho_avg   += c_drho;
                        w_fluid    += w;
                        ++n_fluid;
                        ux += w * FP16SToFloat(m.ux);
                        uy += w * FP16SToFloat(m.uy);
                        uz += w * FP16SToFloat(m.uz);
                    }
                }
            }
        }

        const float drho = (w_fluid > 1e-6f)
                         ? (drho_fluid / w_fluid)
                         : ((n_fluid > 0) ? (drho_avg / static_cast<float>(n_fluid)) : 0.0f);

        d_probe->wake_vel_world_mps[tid] = Vec3f{ux * c_lat, uy * c_lat, uz * c_lat};
        d_probe->wake_density_kgm3[tid]  = rho * (1.0f + drho);
        d_probe->pressure_delta_pa[tid]  = rho * cs2_phys * drho;

        const float mach = kLbmSqrt3 * sqrtf(ux * ux + uy * uy + uz * uz);
        AtomicFloatMax(&s_max_mach, mach);
        if (tid < 32u) {
            atomicOr(&s_valid_lo, 1u << tid);
        } else {
            atomicOr(&s_valid_hi, 1u << (tid - 32u));
        }
    } else {
        d_probe->wake_vel_world_mps[tid] = ctrl->ambient_wind;
        d_probe->wake_density_kgm3[tid]  = rho;
        d_probe->pressure_delta_pa[tid]  = 0.0f;
    }

    __syncthreads();
    if (tid == 0u) {
        d_probe->step_index       = ctrl->sim_step_index;
        d_probe->sim_time_ns      = static_cast<uint64_t>(static_cast<double>(ctrl->sim_step_index) *
                                                          static_cast<double>(dt) * 1.0e9);
        d_probe->max_lattice_mach = s_max_mach;
        d_probe->valid_mask_lo    = s_valid_lo;
        d_probe->valid_mask_hi    = s_valid_hi;
    }
}

// =============================================================================
// 9. Global Inner Grid Diagnostics & Ground-Effect Pressure Plane Probe Kernel
// =============================================================================
__global__ void ResetDiagnosticsKernel(LbmDiagnostics* __restrict__ d_diag) {
    d_diag->nan_count           = 0u;
    d_diag->solid_cell_count    = 0u;
    d_diag->fluid_cell_count    = 0u;
    d_diag->max_lattice_mach    = 0.0f;
    d_diag->max_speed_mps       = 0.0f;
    d_diag->max_delta_rho       = -1e9f;
    d_diag->min_delta_rho       =  1e9f;
    d_diag->mean_delta_rho      = 0.0f;
    d_diag->probe_plane_mean_pa = 0.0f;
    d_diag->probe_plane_max_pa  = -1e9f;
    d_diag->probe_plane_samples = 0u;
}

__global__ void ComputeInnerDiagnosticsKernel(
    const SimControlBlock* __restrict__ ctrl,
    const __half*          __restrict__ d_inner_ddf,
    const LbmMacroFP16x4*  __restrict__ d_inner_macro,
    const uint8_t*         __restrict__ d_inner_flags,
    float                               probe_plane_z_m,
    LbmDiagnostics*        __restrict__ d_diag)
{
    const int lx = static_cast<int>(threadIdx.x);
    const int ly = static_cast<int>(blockIdx.x);
    const int lz = static_cast<int>(blockIdx.y);

    const int wx = ctrl->inner_origin.x + lx;
    const int wy = ctrl->inner_origin.y + ly;
    const int wz = ctrl->inner_origin.z + lz;
    const uint32_t idx = TorusIndex<kInnerGridDim>(wx, wy, wz);

    const float dx  = (ctrl->dx_inner_m > 0.0f) ? ctrl->dx_inner_m : kInnerDxMeters;
    const float dt  = (ctrl->dt_inner_s > 0.0f) ? ctrl->dt_inner_s : kInnerDtSeconds;
    const float rho = (ctrl->rho_air > 0.1f)    ? ctrl->rho_air    : kAirDensitySeaLevel;
    const float c_lat = dx / dt;
    const float cs2_phys = (c_lat * c_lat) * kLbmCsSq;

    uint32_t local_nan = 0u;
    const LbmMacroFP16x4 m = d_inner_macro[idx];
    const float drho = FP16SToFloat(m.drho);
    const float ux   = FP16SToFloat(m.ux);
    const float uy   = FP16SToFloat(m.uy);
    const float uz   = FP16SToFloat(m.uz);
    if (!isfinite(drho) || !isfinite(ux) || !isfinite(uy) || !isfinite(uz)) {
        local_nan = 1u;
    }
    // Exhaustively check all 19 D3Q19 DDF slots for NaN/Inf
#pragma unroll
    for (uint32_t q = 0u; q < static_cast<uint32_t>(kD3Q19Q); ++q) {
        if (!isfinite(FP16SToFloat(d_inner_ddf[static_cast<size_t>(q) * kInnerCells + idx]))) {
            local_nan = 1u;
        }
    }

    const bool is_solid = (d_inner_flags[idx] & kCellFlagSolid) != 0u;
    const float u_mag = is_solid ? 0.0f : sqrtf(ux * ux + uy * uy + uz * uz);
    const float mach  = kLbmSqrt3 * u_mag;

    // Block-level reduction (blockDim.x == 64 = 2 warps)
    __shared__ uint32_t s_nan;
    __shared__ uint32_t s_solid;
    __shared__ uint32_t s_fluid;
    __shared__ float    s_max_mach;
    __shared__ float    s_max_drho;
    __shared__ float    s_min_drho;
    __shared__ float    s_sum_drho;
    __shared__ float    s_plane_sum_pa;
    __shared__ float    s_plane_max_pa;
    __shared__ uint32_t s_plane_cnt;

    if (threadIdx.x == 0u) {
        s_nan = 0u; s_solid = 0u; s_fluid = 0u;
        s_max_mach = 0.0f; s_max_drho = -1e9f; s_min_drho = 1e9f; s_sum_drho = 0.0f;
        s_plane_sum_pa = 0.0f; s_plane_max_pa = -1e9f; s_plane_cnt = 0u;
    }
    __syncthreads();

    if (local_nan) atomicAdd(&s_nan, 1u);
    if (is_solid) {
        atomicAdd(&s_solid, 1u);
    } else {
        atomicAdd(&s_fluid, 1u);
        AtomicFloatMax(&s_max_mach, mach);
        AtomicFloatMax(&s_max_drho, drho);
        AtomicFloatMin(&s_min_drho, drho);
        atomicAdd(&s_sum_drho, drho);

        // Optional horizontal pressure probe plane (interior central patch near probe_plane_z_m)
        const float z_cell = (static_cast<float>(wz) + 0.5f) * dx;
        if (fabsf(z_cell - probe_plane_z_m) <= 0.6f * dx &&
            lx >= 20 && lx <= 44 && ly >= 20 && ly <= 44) {
            const float dp_pa = rho * cs2_phys * drho;
            atomicAdd(&s_plane_sum_pa, dp_pa);
            AtomicFloatMax(&s_plane_max_pa, dp_pa);
            atomicAdd(&s_plane_cnt, 1u);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        if (s_nan)   atomicAdd(&d_diag->nan_count, s_nan);
        if (s_solid) atomicAdd(&d_diag->solid_cell_count, s_solid);
        if (s_fluid) {
            atomicAdd(&d_diag->fluid_cell_count, s_fluid);
            AtomicFloatMax(&d_diag->max_lattice_mach, s_max_mach);
            AtomicFloatMax(&d_diag->max_speed_mps, (s_max_mach / kLbmSqrt3) * c_lat);
            AtomicFloatMax(&d_diag->max_delta_rho, s_max_drho);
            AtomicFloatMin(&d_diag->min_delta_rho, s_min_drho);
            atomicAdd(&d_diag->mean_delta_rho, s_sum_drho);
        }
        if (s_plane_cnt > 0u) {
            atomicAdd(&d_diag->probe_plane_mean_pa, s_plane_sum_pa);
            AtomicFloatMax(&d_diag->probe_plane_max_pa, s_plane_max_pa);
            atomicAdd(&d_diag->probe_plane_samples, s_plane_cnt);
        }
    }
}

__global__ void FinalizeDiagnosticsKernel(LbmDiagnostics* __restrict__ d_diag) {
    if (d_diag->fluid_cell_count > 0u) {
        d_diag->mean_delta_rho /= static_cast<float>(d_diag->fluid_cell_count);
    }
    if (d_diag->probe_plane_samples > 0u) {
        d_diag->probe_plane_mean_pa /= static_cast<float>(d_diag->probe_plane_samples);
    }
}

} // namespace

// =============================================================================
// Public Kernel Launchers Declared in fp16s_lbm.cuh
// =============================================================================
cudaError_t LaunchBuildBrickHashTable(LbmGreenEngine& eng, uint32_t bank, uint32_t brick_count, cudaStream_t stream) {
    const uint32_t b = bank & 1u;
    const uint32_t clear_blocks = (kBrickHashCapacity + 255u) / 256u;
    ClearBrickHashBankDirectKernel<<<clear_blocks, 256u, 0, stream>>>(eng.d_brick_hash[b]);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (brick_count > 0u) {
        const uint32_t n = std::min(brick_count, kSdfBricksPerBank);
        const uint32_t ins_blocks = (n + 255u) / 256u;
        InsertBrickHashBankDirectKernel<<<ins_blocks, 256u, 0, stream>>>(
            eng.d_brick_window[b], eng.d_brick_hash[b], n);
        err = cudaGetLastError();
    }
    return err;
}

cudaError_t LaunchInitLbmGrids(LbmGreenEngine& eng, const SimControlBlock& h_ctrl, cudaStream_t stream) {
    cudaError_t err = cudaMemcpyAsync(eng.d_ctrl, &h_ctrl, sizeof(SimControlBlock), cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) return err;

    // Inner 64^3
    const dim3 inner_grid(kInnerGridDim, kInnerGridDim, 1u);
    InitInnerGridKernel<<<inner_grid, kInnerGridDim, 0, stream>>>(
        eng.d_ctrl,
        eng.d_brick_window[0], eng.d_brick_window[1],
        eng.d_brick_hash[0],   eng.d_brick_hash[1],
        eng.d_inner_ddf, eng.d_inner_macro, eng.d_inner_flags,
        eng.d_inner_force_x, eng.d_inner_force_y, eng.d_inner_force_z);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    // Outer 128^3 or 256^3
    if (eng.tier == OuterGridTier::HighDomain256) {
        const dim3 outer_grid(kOuterHighDomainDim / 128u, kOuterHighDomainDim, kOuterHighDomainDim);
        InitOuterGridKernel<kOuterHighDomainDim><<<outer_grid, 128u, 0, stream>>>(
            eng.d_ctrl,
            eng.d_brick_window[0], eng.d_brick_window[1],
            eng.d_brick_hash[0],   eng.d_brick_hash[1],
            eng.d_outer_ddf, eng.d_outer_solid_bits);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        UpdateOuterSolidBitsKernel<kOuterHighDomainDim><<<outer_grid, 128u, 0, stream>>>(
            eng.d_ctrl,
            eng.d_brick_window[0], eng.d_brick_window[1],
            eng.d_brick_hash[0],   eng.d_brick_hash[1],
            nullptr, eng.d_outer_solid_bits);
    } else {
        const dim3 outer_grid(kOuterBalancedDim / 128u, kOuterBalancedDim, kOuterBalancedDim);
        InitOuterGridKernel<kOuterBalancedDim><<<outer_grid, 128u, 0, stream>>>(
            eng.d_ctrl,
            eng.d_brick_window[0], eng.d_brick_window[1],
            eng.d_brick_hash[0],   eng.d_brick_hash[1],
            eng.d_outer_ddf, eng.d_outer_solid_bits);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        UpdateOuterSolidBitsKernel<kOuterBalancedDim><<<outer_grid, 128u, 0, stream>>>(
            eng.d_ctrl,
            eng.d_brick_window[0], eng.d_brick_window[1],
            eng.d_brick_hash[0],   eng.d_brick_hash[1],
            nullptr, eng.d_outer_solid_bits);
    }
    return cudaGetLastError();
}

cudaError_t LaunchUpdateSolidFlags(LbmGreenEngine& eng, bool update_inner, bool update_outer, cudaStream_t stream) {
    cudaError_t err = cudaSuccess;
    if (update_inner) {
        const dim3 inner_grid(kInnerGridDim, kInnerGridDim, 1u);
        UpdateInnerSolidFlagsKernel<<<inner_grid, kInnerGridDim, 0, stream>>>(
            eng.d_ctrl,
            eng.d_brick_window[0], eng.d_brick_window[1],
            eng.d_brick_hash[0],   eng.d_brick_hash[1],
            eng.d_inner_ddf, eng.d_inner_macro, eng.d_inner_flags, true);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }
    if (!update_outer) return err;

    if (eng.tier == OuterGridTier::HighDomain256) {
        const dim3 outer_grid(kOuterHighDomainDim / 128u, kOuterHighDomainDim, kOuterHighDomainDim);
        UpdateOuterSolidBitsKernel<kOuterHighDomainDim><<<outer_grid, 128u, 0, stream>>>(
            eng.d_ctrl,
            eng.d_brick_window[0], eng.d_brick_window[1],
            eng.d_brick_hash[0],   eng.d_brick_hash[1],
            eng.d_outer_ddf, eng.d_outer_solid_bits);
    } else {
        const dim3 outer_grid(kOuterBalancedDim / 128u, kOuterBalancedDim, kOuterBalancedDim);
        UpdateOuterSolidBitsKernel<kOuterBalancedDim><<<outer_grid, 128u, 0, stream>>>(
            eng.d_ctrl,
            eng.d_brick_window[0], eng.d_brick_window[1],
            eng.d_brick_hash[0],   eng.d_brick_hash[1],
            eng.d_outer_ddf, eng.d_outer_solid_bits);
    }
    return cudaGetLastError();
}

cudaError_t LaunchReinitSlidingSlabs(LbmGreenEngine& eng, bool reinit_inner, bool reinit_outer, cudaStream_t stream) {
    cudaError_t err = cudaSuccess;
    if (reinit_inner) {
        const dim3 inner_grid(kInnerGridDim, kInnerGridDim, 1u);
        ReinitInnerSlidingSlabKernel<<<inner_grid, kInnerGridDim, 0, stream>>>(
            eng.d_ctrl,
            eng.d_brick_window[0], eng.d_brick_window[1],
            eng.d_brick_hash[0],   eng.d_brick_hash[1],
            eng.d_inner_ddf, eng.d_inner_macro, eng.d_inner_flags,
            eng.d_inner_force_x, eng.d_inner_force_y, eng.d_inner_force_z);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }
    if (!reinit_outer) return err;

    if (eng.tier == OuterGridTier::HighDomain256) {
        const dim3 outer_grid(kOuterHighDomainDim / 128u, kOuterHighDomainDim, kOuterHighDomainDim);
        ReinitOuterSlidingSlabKernel<kOuterHighDomainDim><<<outer_grid, 128u, 0, stream>>>(
            eng.d_ctrl, eng.d_outer_ddf);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        UpdateOuterSolidBitsKernel<kOuterHighDomainDim><<<outer_grid, 128u, 0, stream>>>(
            eng.d_ctrl,
            eng.d_brick_window[0], eng.d_brick_window[1],
            eng.d_brick_hash[0],   eng.d_brick_hash[1],
            eng.d_outer_ddf, eng.d_outer_solid_bits);
    } else {
        const dim3 outer_grid(kOuterBalancedDim / 128u, kOuterBalancedDim, kOuterBalancedDim);
        ReinitOuterSlidingSlabKernel<kOuterBalancedDim><<<outer_grid, 128u, 0, stream>>>(
            eng.d_ctrl, eng.d_outer_ddf);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        UpdateOuterSolidBitsKernel<kOuterBalancedDim><<<outer_grid, 128u, 0, stream>>>(
            eng.d_ctrl,
            eng.d_brick_window[0], eng.d_brick_window[1],
            eng.d_brick_hash[0],   eng.d_brick_hash[1],
            eng.d_outer_ddf, eng.d_outer_solid_bits);
    }
    return cudaGetLastError();
}

cudaError_t LaunchSplatActuatorForces(LbmGreenEngine& eng, cudaStream_t stream) {
    SplatActuatorForcesKernel<<<1u, kWakeProbeStations, 0, stream>>>(
        eng.d_ctrl, eng.d_actuator_splat,
        eng.d_inner_flags, eng.d_inner_force_x, eng.d_inner_force_y, eng.d_inner_force_z);
    return cudaGetLastError();
}

cudaError_t LaunchStepInnerLbm(LbmGreenEngine& eng, bool couple_from_outer, cudaStream_t stream) {
    const dim3 inner_grid(kInnerGridDim / 2u, kInnerGridDim, 1u); // 32 x 64 blocks x 128 threads = 262,144
    StepInnerLbmEsotericPullKernel<<<inner_grid, 128u, 0, stream>>>(
        eng.d_ctrl,
        eng.d_inner_ddf, eng.d_inner_macro, eng.d_inner_flags,
        eng.d_inner_force_x, eng.d_inner_force_y, eng.d_inner_force_z);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    constexpr uint32_t kHaloCells = 23816u;
    const uint32_t halo_blocks = (kHaloCells + 127u) / 128u;
    ApplyInnerHaloFilippovaHanelKernel<<<halo_blocks, 128u, 0, stream>>>(
        eng.d_ctrl, eng.d_inner_ddf, eng.d_inner_macro, eng.d_inner_flags,
        eng.d_outer_ddf, eng.d_outer_solid_bits, couple_from_outer);
    return cudaGetLastError();
}

cudaError_t LaunchStepOuterLbm(LbmGreenEngine& eng, cudaStream_t stream) {
    if (eng.tier == OuterGridTier::HighDomain256) {
        const dim3 outer_grid(kOuterHighDomainDim / 128u, kOuterHighDomainDim, kOuterHighDomainDim);
        StepOuterLbmEsotericPullKernel<kOuterHighDomainDim><<<outer_grid, 128u, 0, stream>>>(
            eng.d_ctrl, eng.d_outer_ddf, eng.d_outer_solid_bits);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        constexpr uint32_t kBnd256 = 2u * 256u * 256u + 2u * 254u * 256u + 2u * 254u * 254u;
        ApplyOuterBoundaryKernel<kOuterHighDomainDim><<<(kBnd256 + 127u) / 128u, 128u, 0, stream>>>(
            eng.d_ctrl, eng.d_outer_ddf, eng.d_outer_solid_bits);
    } else {
        const dim3 outer_grid(kOuterBalancedDim / 128u, kOuterBalancedDim, kOuterBalancedDim);
        StepOuterLbmEsotericPullKernel<kOuterBalancedDim><<<outer_grid, 128u, 0, stream>>>(
            eng.d_ctrl, eng.d_outer_ddf, eng.d_outer_solid_bits);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        constexpr uint32_t kBnd128 = 2u * 128u * 128u + 2u * 126u * 128u + 2u * 126u * 126u;
        ApplyOuterBoundaryKernel<kOuterBalancedDim><<<(kBnd128 + 127u) / 128u, 128u, 0, stream>>>(
            eng.d_ctrl, eng.d_outer_ddf, eng.d_outer_solid_bits);
    }
    return cudaGetLastError();
}

cudaError_t LaunchRestrictFineToCoarse(LbmGreenEngine& eng, cudaStream_t stream) {
    const dim3 sub_grid(16u, 16u, 1u);
    if (eng.tier == OuterGridTier::HighDomain256) {
        RestrictFineToCoarseKernel<kOuterHighDomainDim><<<sub_grid, 16u, 0, stream>>>(
            eng.d_ctrl, eng.d_inner_macro, eng.d_inner_flags,
            eng.d_outer_ddf, eng.d_outer_solid_bits);
    } else {
        RestrictFineToCoarseKernel<kOuterBalancedDim><<<sub_grid, 16u, 0, stream>>>(
            eng.d_ctrl, eng.d_inner_macro, eng.d_inner_flags,
            eng.d_outer_ddf, eng.d_outer_solid_bits);
    }
    return cudaGetLastError();
}

cudaError_t LaunchProbeWake64(LbmGreenEngine& eng, cudaStream_t stream) {
    ProbeWake64Kernel<<<1u, kWakeProbeStations, 0, stream>>>(
        eng.d_ctrl, eng.d_inner_macro, eng.d_inner_flags, eng.d_wake_probe);
    return cudaGetLastError();
}

cudaError_t LaunchComputeInnerDiagnostics(LbmGreenEngine& eng, float probe_plane_z_m, cudaStream_t stream) {
    ResetDiagnosticsKernel<<<1u, 1u, 0, stream>>>(eng.d_diag);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    const dim3 inner_grid(kInnerGridDim, kInnerGridDim, 1u);
    ComputeInnerDiagnosticsKernel<<<inner_grid, kInnerGridDim, 0, stream>>>(
        eng.d_ctrl, eng.d_inner_ddf, eng.d_inner_macro, eng.d_inner_flags, probe_plane_z_m, eng.d_diag);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    FinalizeDiagnosticsKernel<<<1u, 1u, 0, stream>>>(eng.d_diag);
    return cudaGetLastError();
}

// =============================================================================
// CUDA 13.4 Blackwell (sm_120) 8-SM Green Context Lifecycle & Graph Capture
// =============================================================================
cudaError_t InitBlackwellLbmGreenEngine(
    LbmGreenEngine&       eng,
    int                   dev,
    OuterGridTier         tier,
    SdfMaterialBrick*     h_pinned_staging_bricks,
    SimControlBlock*      h_pinned_ctrl,
    RotorActuatorSplat64* h_pinned_splat,
    RotorWakeProbe64*     h_pinned_probe,
    bool                  enable_outer_coupling)
{
    eng = LbmGreenEngine{};
    eng.device_id             = dev;
    eng.tier                  = tier;
    eng.enable_outer_coupling = enable_outer_coupling;
    eng.outer_dim             = (tier == OuterGridTier::HighDomain256) ? kOuterHighDomainDim : kOuterBalancedDim;
    eng.h_pinned_ctrl   = h_pinned_ctrl;
    eng.h_pinned_bricks = h_pinned_staging_bricks;
    eng.h_pinned_splat  = h_pinned_splat;
    eng.h_pinned_probe  = h_pinned_probe;

    cudaError_t err = cudaSetDevice(dev);
    if (err != cudaSuccess) return err;

    // Explicitly initialize primary context so Green Context create/destroy never pays repeated init overhead
    err = cudaFree(nullptr);
    if (err != cudaSuccess) return err;

    cudaDeviceProp prop{};
    err = cudaGetDeviceProperties(&prop, dev);
    if (err != cudaSuccess) return err;
    eng.total_device_sms        = static_cast<uint32_t>(prop.multiProcessorCount);
    eng.l2_cache_bytes          = static_cast<size_t>(prop.l2CacheSize);
    eng.l2_persisting_max_bytes = static_cast<size_t>(prop.persistingL2CacheMaxSize);

    // 1. Partition >= 8 SMs via CUDA 13.4 Green Context (sm_120 minSmPartitionSize=8, alignment=8 -> leaves 40 SMs)
    cudaDevResource sm_res{};
    if (cudaDeviceGetDevResource(dev, &sm_res, cudaDevResourceTypeSm) == cudaSuccess &&
        sm_res.sm.smCount >= 16u) {
        eng.min_sm_partition_size = sm_res.sm.minSmPartitionSize;
        eng.sm_alignment          = sm_res.sm.smCoscheduledAlignment;
        const unsigned int align      = std::max(1u, sm_res.sm.smCoscheduledAlignment);
        const unsigned int min_part   = std::max(kMinSmGreenPartition, sm_res.sm.minSmPartitionSize);
        const unsigned int target_sms = ((min_part + align - 1u) / align) * align;

        unsigned int nb_groups = 1u;
        cudaDevResource split_res[2]{};
        cudaDevResource rem_res{};
        if (cudaDevSmResourceSplitByCount(split_res, &nb_groups, &sm_res, &rem_res, 0u, target_sms) == cudaSuccess &&
            nb_groups >= 1u) {
            cudaDevResourceDesc_t desc = nullptr;
            if (cudaDevResourceGenerateDesc(&desc, &split_res[0], 1u) == cudaSuccess &&
                cudaGreenCtxCreate(&eng.green_ctx, desc, dev, 0u) == cudaSuccess) {
                eng.owns_green_ctx = true;
                cudaDevResource actual_sm{};
                if (cudaExecutionCtxGetDevResource(eng.green_ctx, &actual_sm, cudaDevResourceTypeSm) == cudaSuccess) {
                    eng.green_ctx_sms = actual_sm.sm.smCount;
                } else {
                    eng.green_ctx_sms = split_res[0].sm.smCount;
                }
            }
        }
    }

    int least_prio = 0, greatest_prio = 0;
    cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
    if (eng.owns_green_ctx) {
        err = cudaExecutionCtxStreamCreate(&eng.sim_stream, eng.green_ctx, cudaStreamNonBlocking, greatest_prio);
    } else {
        cudaDeviceGetExecutionCtx(&eng.green_ctx, dev);
        eng.green_ctx_sms = eng.total_device_sms;
        err = cudaStreamCreateWithPriority(&eng.sim_stream, cudaStreamNonBlocking, greatest_prio);
    }
    if (err != cudaSuccess) {
        DestroyBlackwellLbmGreenEngine(eng);
        return err;
    }

    // 2. Single static VRAM allocation: 172 MiB (Balanced128) or 710 MiB (HighDomain256)
    constexpr size_t kMiB = 1024ULL * 1024ULL;
    const size_t outer_mib = (tier == OuterGridTier::HighDomain256)
                           ? static_cast<size_t>(kOuterHighDomainArenaMiB)
                           : static_cast<size_t>(kOuterBalancedArenaMiB);
    const size_t total_mib = static_cast<size_t>(kInnerArenaMiB)
                           + outer_mib
                           + static_cast<size_t>(kSdfWindowTotalMiB)
                           + static_cast<size_t>(kRfStateArenaMiB)
                           + static_cast<size_t>(kGraphScratchArenaMiB);
    eng.arena_total_bytes = total_mib * kMiB;

    err = cudaMalloc(reinterpret_cast<void**>(&eng.d_arena_base), eng.arena_total_bytes);
    if (err != cudaSuccess) {
        DestroyBlackwellLbmGreenEngine(eng);
        return err;
    }

    err = cudaMemsetAsync(eng.d_arena_base, 0, eng.arena_total_bytes, eng.sim_stream);
    if (err != cudaSuccess) {
        DestroyBlackwellLbmGreenEngine(eng);
        return err;
    }

    // Sub-slice Region 1: 12.0 MiB Inner 64^3 (9.50 MiB DDF + 2.00 MiB macro + 0.25 MiB flags = 11.75 MiB <= 12 MiB)
    uint8_t* p_inner = eng.d_arena_base;
    eng.d_inner_ddf   = reinterpret_cast<__half*>(p_inner);
    eng.d_inner_macro = reinterpret_cast<LbmMacroFP16x4*>(p_inner + static_cast<size_t>(kD3Q19Q) * kInnerCells * sizeof(__half));
    eng.d_inner_flags = p_inner + static_cast<size_t>(kD3Q19Q) * kInnerCells * sizeof(__half)
                                + static_cast<size_t>(kInnerCells) * sizeof(LbmMacroFP16x4);

    // Sub-slice Region 2: Outer Canyon (78 MiB Balanced128 [76+0.25] OR 616 MiB HighDomain256 [608+2.0])
    uint8_t* p_outer = eng.d_arena_base + static_cast<size_t>(kInnerArenaMiB) * kMiB;
    const size_t outer_cells = (tier == OuterGridTier::HighDomain256)
                             ? static_cast<size_t>(kOuter256Cells)
                             : static_cast<size_t>(kOuter128Cells);
    eng.d_outer_ddf        = reinterpret_cast<__half*>(p_outer);
    eng.d_outer_solid_bits = reinterpret_cast<uint32_t*>(p_outer + static_cast<size_t>(kD3Q19Q) * outer_cells * sizeof(__half));

    // Sub-slice Region 3: 64.0 MiB Double-Buffered Active SdfMaterialBrick Window (2 x 32 MiB)
    uint8_t* p_bricks = p_outer + outer_mib * kMiB;
    eng.d_brick_window[0] = reinterpret_cast<SdfMaterialBrick*>(p_bricks);
    eng.d_brick_window[1] = reinterpret_cast<SdfMaterialBrick*>(p_bricks + 32ULL * kMiB);

    // Sub-slice Region 4: 12.0 MiB 5.8 GHz RF State + 512x512 RGBA16F Shared Link Map
    uint8_t* p_rf = p_bricks + static_cast<size_t>(kSdfWindowTotalMiB) * kMiB;
    eng.d_rf_link_map_rgba16f = reinterpret_cast<uint64_t*>(p_rf); // 2.00 MiB (512 * 512 * 8 B)
    eng.d_rf_ray_taps         = reinterpret_cast<RfRayTap*>(p_rf + 2ULL * kMiB);
    eng.d_rf_channel          = reinterpret_cast<RfChannelState*>(p_rf + 2ULL * kMiB + 4096ULL);

    // Sub-slice Region 5: 6.0 MiB CUDA Graph, Actuator Force, Brick Hash & Wake Probe Scratch
    uint8_t* p_scratch = p_rf + static_cast<size_t>(kRfStateArenaMiB) * kMiB;
    eng.d_inner_force_x = reinterpret_cast<float*>(p_scratch);                // 1.00 MiB
    eng.d_inner_force_y = reinterpret_cast<float*>(p_scratch + 1ULL * kMiB);  // 1.00 MiB
    eng.d_inner_force_z = reinterpret_cast<float*>(p_scratch + 2ULL * kMiB);  // 1.00 MiB
    eng.d_brick_hash[0] = reinterpret_cast<SdfBrickHashSlot*>(p_scratch + 3ULL * kMiB);           // 0.50 MiB
    eng.d_brick_hash[1] = reinterpret_cast<SdfBrickHashSlot*>(p_scratch + 3ULL * kMiB + 512ULL * 1024ULL); // 0.50 MiB

    uint8_t* p_meta = p_scratch + 4ULL * kMiB;
    eng.d_ctrl            = reinterpret_cast<SimControlBlock*>(p_meta);
    eng.d_actuator_splat  = reinterpret_cast<RotorActuatorSplat64*>(p_meta + 4096ULL);
    eng.d_wake_probe      = reinterpret_cast<RotorWakeProbe64*>(p_meta + 8192ULL);
    eng.d_diag            = reinterpret_cast<LbmDiagnostics*>(p_meta + 12288ULL);
    eng.d_noop_brick_sink = reinterpret_cast<SdfMaterialBrick*>(p_meta + 16384ULL);

    // Initialize both brick hash tables to kInvalidBrickIndex sentinel
    const uint32_t clear_blocks = (kBrickHashCapacity + 255u) / 256u;
    ClearBrickHashBankDirectKernel<<<clear_blocks, 256u, 0, eng.sim_stream>>>(eng.d_brick_hash[0]);
    ClearBrickHashBankDirectKernel<<<clear_blocks, 256u, 0, eng.sim_stream>>>(eng.d_brick_hash[1]);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        DestroyBlackwellLbmGreenEngine(eng);
        return err;
    }

    // 3. Pin 100% of the 12.0 MiB Inner 64^3 Esoteric-Pull region inside RTX 5070's 30 MiB persisting L2 carveout
    if (prop.persistingL2CacheMaxSize >= static_cast<int>(kInnerArenaMiB * kMiB)) {
        const size_t target_l2 = std::min<size_t>(static_cast<size_t>(prop.persistingL2CacheMaxSize), 16ULL * kMiB);
        if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, target_l2) == cudaSuccess) {
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr  = eng.d_inner_ddf;
            attr.accessPolicyWindow.num_bytes = static_cast<size_t>(kInnerArenaMiB) * kMiB;
            attr.accessPolicyWindow.hitRatio  = 1.0f;
            attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
            if (cudaStreamSetAttribute(eng.sim_stream, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
                eng.l2_persisting_set_bytes = target_l2;
                eng.l2_pinning_active       = true;
            }
        }
    }

    // Sync initial clears before capturing CUDA Graph
    err = cudaStreamSynchronize(eng.sim_stream);
    if (err != cudaSuccess) {
        DestroyBlackwellLbmGreenEngine(eng);
        return err;
    }

    // 4. Capture reusable CUDA Graphs:
    //    (a) sim_graph      : brick-streaming & sliding-torus graph (dma_brick_node + hash + flags + slab + LBM + probe)
    //    (b) sim_graph_fast : razor-lean 4,000 Hz steady-state graph (ctrl + splat + halo + LBM + probe)
    if (h_pinned_ctrl && h_pinned_staging_bricks) {
        const dim3 inner_grid_64(kInnerGridDim, kInnerGridDim, 1u);
        const dim3 inner_grid_128(kInnerGridDim / 2u, kInnerGridDim, 1u);
        constexpr uint32_t kHaloBlocks = (23816u + 127u) / 128u;

        // (a) Full brick-streaming & sliding-slab graph
        err = cudaStreamBeginCapture(eng.sim_stream, cudaStreamCaptureModeThreadLocal);
        if (err != cudaSuccess) {
            DestroyBlackwellLbmGreenEngine(eng);
            return err;
        }

        cudaMemcpyAsync(eng.d_ctrl, h_pinned_ctrl, sizeof(SimControlBlock),
                        cudaMemcpyHostToDevice, eng.sim_stream);
        cudaMemcpyAsync(eng.d_brick_window[0], h_pinned_staging_bricks, sizeof(SdfMaterialBrick),
                        cudaMemcpyHostToDevice, eng.sim_stream);
        if (h_pinned_splat) {
            cudaMemcpyAsync(eng.d_actuator_splat, h_pinned_splat, sizeof(RotorActuatorSplat64),
                            cudaMemcpyHostToDevice, eng.sim_stream);
        }

        ClearBrickHashKernel<<<clear_blocks, 256u, 0, eng.sim_stream>>>(
            eng.d_ctrl, eng.d_brick_hash[0], eng.d_brick_hash[1], false);
        const uint32_t max_ins_blocks = (kSdfBricksPerBank + 255u) / 256u;
        InsertBrickHashKernel<<<max_ins_blocks, 256u, 0, eng.sim_stream>>>(
            eng.d_ctrl,
            eng.d_brick_window[0], eng.d_brick_window[1],
            eng.d_brick_hash[0],   eng.d_brick_hash[1], 0u);

        UpdateInnerSolidFlagsKernel<<<inner_grid_64, kInnerGridDim, 0, eng.sim_stream>>>(
            eng.d_ctrl,
            eng.d_brick_window[0], eng.d_brick_window[1],
            eng.d_brick_hash[0],   eng.d_brick_hash[1],
            eng.d_inner_ddf, eng.d_inner_macro, eng.d_inner_flags, false);

        ReinitInnerSlidingSlabKernel<<<inner_grid_64, kInnerGridDim, 0, eng.sim_stream>>>(
            eng.d_ctrl,
            eng.d_brick_window[0], eng.d_brick_window[1],
            eng.d_brick_hash[0],   eng.d_brick_hash[1],
            eng.d_inner_ddf, eng.d_inner_macro, eng.d_inner_flags,
            eng.d_inner_force_x, eng.d_inner_force_y, eng.d_inner_force_z);

        if (h_pinned_splat) {
            SplatActuatorForcesKernel<<<1u, kWakeProbeStations, 0, eng.sim_stream>>>(
                eng.d_ctrl, eng.d_actuator_splat,
                eng.d_inner_flags, eng.d_inner_force_x, eng.d_inner_force_y, eng.d_inner_force_z);
        }

        StepInnerLbmEsotericPullKernel<<<inner_grid_128, 128u, 0, eng.sim_stream>>>(
            eng.d_ctrl,
            eng.d_inner_ddf, eng.d_inner_macro, eng.d_inner_flags,
            eng.d_inner_force_x, eng.d_inner_force_y, eng.d_inner_force_z);
        ApplyInnerHaloFilippovaHanelKernel<<<kHaloBlocks, 128u, 0, eng.sim_stream>>>(
            eng.d_ctrl, eng.d_inner_ddf, eng.d_inner_macro, eng.d_inner_flags,
            eng.d_outer_ddf, eng.d_outer_solid_bits, eng.enable_outer_coupling);

        if (h_pinned_probe) {
            cudaMemcpyAsync(eng.d_wake_probe->probe_pos_world, h_pinned_probe->probe_pos_world,
                            sizeof(h_pinned_probe->probe_pos_world), cudaMemcpyHostToDevice, eng.sim_stream);
            ProbeWake64Kernel<<<1u, kWakeProbeStations, 0, eng.sim_stream>>>(
                eng.d_ctrl, eng.d_inner_macro, eng.d_inner_flags, eng.d_wake_probe);
            cudaMemcpyAsync(h_pinned_probe, eng.d_wake_probe, sizeof(RotorWakeProbe64),
                            cudaMemcpyDeviceToHost, eng.sim_stream);
        }

        err = cudaStreamEndCapture(eng.sim_stream, &eng.sim_graph);
        if (err != cudaSuccess) {
            DestroyBlackwellLbmGreenEngine(eng);
            return err;
        }

        // Unambiguously locate dma_brick_node (and other DMA nodes) by inspecting captured memcpy targets
        size_t num_nodes = 0u;
        err = cudaGraphGetNodes(eng.sim_graph, nullptr, &num_nodes);
        if (err != cudaSuccess) {
            DestroyBlackwellLbmGreenEngine(eng);
            return err;
        }
        std::vector<cudaGraphNode_t> nodes(num_nodes);
        err = cudaGraphGetNodes(eng.sim_graph, nodes.data(), &num_nodes);
        if (err != cudaSuccess) {
            DestroyBlackwellLbmGreenEngine(eng);
            return err;
        }
        for (cudaGraphNode_t node : nodes) {
            cudaGraphNodeType ntype = cudaGraphNodeTypeEmpty;
            if (cudaGraphNodeGetType(node, &ntype) != cudaSuccess || ntype != cudaGraphNodeTypeMemcpy) {
                continue;
            }
            cudaMemcpy3DParms p{};
            if (cudaGraphMemcpyNodeGetParams(node, &p) != cudaSuccess) continue;
            if (p.dstPtr.ptr == eng.d_brick_window[0]) {
                eng.dma_brick_node = node;
            } else if (p.dstPtr.ptr == eng.d_ctrl) {
                eng.dma_ctrl_node = node;
            } else if (p.dstPtr.ptr == eng.d_actuator_splat) {
                eng.dma_splat_node = node;
            } else if (h_pinned_probe && p.dstPtr.ptr == h_pinned_probe) {
                eng.dma_probe_out_node = node;
            }
        }
        if (!eng.dma_brick_node) {
            DestroyBlackwellLbmGreenEngine(eng);
            return cudaErrorInvalidValue;
        }

        err = cudaGraphInstantiate(&eng.sim_graph_exec, eng.sim_graph, 0ULL);
        if (err != cudaSuccess) {
            DestroyBlackwellLbmGreenEngine(eng);
            return err;
        }

        // (b) Steady-state 4,000 Hz fast-path CUDA Graph (zero brick/flag/slab launch overhead)
        err = cudaStreamBeginCapture(eng.sim_stream, cudaStreamCaptureModeThreadLocal);
        if (err != cudaSuccess) {
            DestroyBlackwellLbmGreenEngine(eng);
            return err;
        }

        cudaMemcpyAsync(eng.d_ctrl, h_pinned_ctrl, sizeof(SimControlBlock),
                        cudaMemcpyHostToDevice, eng.sim_stream);
        if (h_pinned_splat) {
            cudaMemcpyAsync(eng.d_actuator_splat, h_pinned_splat, sizeof(RotorActuatorSplat64),
                            cudaMemcpyHostToDevice, eng.sim_stream);
            SplatActuatorForcesKernel<<<1u, kWakeProbeStations, 0, eng.sim_stream>>>(
                eng.d_ctrl, eng.d_actuator_splat,
                eng.d_inner_flags, eng.d_inner_force_x, eng.d_inner_force_y, eng.d_inner_force_z);
        }
        StepInnerLbmEsotericPullKernel<<<inner_grid_128, 128u, 0, eng.sim_stream>>>(
            eng.d_ctrl,
            eng.d_inner_ddf, eng.d_inner_macro, eng.d_inner_flags,
            eng.d_inner_force_x, eng.d_inner_force_y, eng.d_inner_force_z);
        ApplyInnerHaloFilippovaHanelKernel<<<kHaloBlocks, 128u, 0, eng.sim_stream>>>(
            eng.d_ctrl, eng.d_inner_ddf, eng.d_inner_macro, eng.d_inner_flags,
            eng.d_outer_ddf, eng.d_outer_solid_bits, eng.enable_outer_coupling);
        if (h_pinned_probe) {
            cudaMemcpyAsync(eng.d_wake_probe->probe_pos_world, h_pinned_probe->probe_pos_world,
                            sizeof(h_pinned_probe->probe_pos_world), cudaMemcpyHostToDevice, eng.sim_stream);
            ProbeWake64Kernel<<<1u, kWakeProbeStations, 0, eng.sim_stream>>>(
                eng.d_ctrl, eng.d_inner_macro, eng.d_inner_flags, eng.d_wake_probe);
            cudaMemcpyAsync(h_pinned_probe, eng.d_wake_probe, sizeof(RotorWakeProbe64),
                            cudaMemcpyDeviceToHost, eng.sim_stream);
        }

        err = cudaStreamEndCapture(eng.sim_stream, &eng.sim_graph_fast);
        if (err != cudaSuccess) {
            DestroyBlackwellLbmGreenEngine(eng);
            return err;
        }
        err = cudaGraphInstantiate(&eng.sim_graph_fast_exec, eng.sim_graph_fast, 0ULL);
        if (err != cudaSuccess) {
            DestroyBlackwellLbmGreenEngine(eng);
            return err;
        }
    }

    return cudaSuccess;
}

cudaError_t LaunchStepWithBrickStream(
    LbmGreenEngine&         eng,
    const SdfMaterialBrick* h_src,
    uint32_t                dirty_bricks,
    uint32_t                target_bank)
{
    if (!eng.sim_graph_exec || !eng.sim_stream) {
        return cudaErrorInvalidValue;
    }

    const bool has_origin_shift = eng.h_pinned_ctrl &&
        (eng.h_pinned_ctrl->inner_delta.x != 0 ||
         eng.h_pinned_ctrl->inner_delta.y != 0 ||
         eng.h_pinned_ctrl->inner_delta.z != 0);

    if (dirty_bricks == 0u && !has_origin_shift && eng.sim_graph_fast_exec) {
        return cudaGraphLaunch(eng.sim_graph_fast_exec, eng.sim_stream);
    }

    if (eng.dma_brick_node && h_src) {
        cudaMemcpy3DParms p{};
        if (dirty_bricks > 0u) {
            const uint32_t clamped = std::min(dirty_bricks, kSdfBricksPerBank);
            const size_t copy_bytes = static_cast<size_t>(clamped) * sizeof(SdfMaterialBrick);
            p.srcPtr = make_cudaPitchedPtr(const_cast<SdfMaterialBrick*>(h_src), copy_bytes, copy_bytes, 1);
            p.dstPtr = make_cudaPitchedPtr(eng.d_brick_window[target_bank & 1u], copy_bytes, copy_bytes, 1);
            p.extent = make_cudaExtent(copy_bytes, 1, 1);
        } else {
            // Origin shift with zero dirty bricks: redirect tiny 2 KiB copy to scratch sink
            const size_t copy_bytes = sizeof(SdfMaterialBrick);
            p.srcPtr = make_cudaPitchedPtr(const_cast<SdfMaterialBrick*>(h_src), copy_bytes, copy_bytes, 1);
            p.dstPtr = make_cudaPitchedPtr(eng.d_noop_brick_sink, copy_bytes, copy_bytes, 1);
            p.extent = make_cudaExtent(copy_bytes, 1, 1);
        }
        p.kind = cudaMemcpyHostToDevice;
        cudaError_t err = cudaSuccess;
        if (eng.owns_green_ctx && eng.green_ctx) {
            // CUDA 13.4 Green Context graphs require explicit execution context in cudaGraphNodeParams
            cudaGraphNodeParams np{};
            np.type              = cudaGraphNodeTypeMemcpy;
            np.memcpy.ctx        = eng.green_ctx;
            np.memcpy.copyParams = p;
            err = cudaGraphExecNodeSetParams(eng.sim_graph_exec, eng.dma_brick_node, &np);
        } else {
            err = cudaGraphExecMemcpyNodeSetParams(eng.sim_graph_exec, eng.dma_brick_node, &p);
        }
        if (err != cudaSuccess) return err;
    }

    return cudaGraphLaunch(eng.sim_graph_exec, eng.sim_stream);
}

cudaError_t SyncBlackwellLbmGreenEngine(LbmGreenEngine& eng) {
    if (!eng.sim_stream) return cudaSuccess;
    return cudaStreamSynchronize(eng.sim_stream);
}

cudaError_t DestroyBlackwellLbmGreenEngine(LbmGreenEngine& eng) {
    cudaError_t first_err = cudaSuccess;
    auto track = [&](cudaError_t e) {
        if (first_err == cudaSuccess && e != cudaSuccess) first_err = e;
    };

    if (eng.sim_stream) {
        track(cudaStreamSynchronize(eng.sim_stream));
    }

    if (eng.sim_graph_fast_exec) {
        track(cudaGraphExecDestroy(eng.sim_graph_fast_exec));
        eng.sim_graph_fast_exec = nullptr;
    }
    if (eng.sim_graph_fast) {
        track(cudaGraphDestroy(eng.sim_graph_fast));
        eng.sim_graph_fast = nullptr;
    }
    if (eng.sim_graph_exec) {
        track(cudaGraphExecDestroy(eng.sim_graph_exec));
        eng.sim_graph_exec = nullptr;
    }
    if (eng.sim_graph) {
        track(cudaGraphDestroy(eng.sim_graph));
        eng.sim_graph = nullptr;
    }

    if (eng.sim_stream) {
        if (eng.l2_pinning_active) {
            cudaStreamAttrValue reset_attr{};
            reset_attr.accessPolicyWindow.num_bytes = 0u;
            cudaStreamSetAttribute(eng.sim_stream, cudaStreamAttributeAccessPolicyWindow, &reset_attr);
            cudaCtxResetPersistingL2Cache();
            eng.l2_pinning_active = false;
        }
        track(cudaStreamDestroy(eng.sim_stream));
        eng.sim_stream = nullptr;
    }

    if (eng.d_arena_base) {
        track(cudaFree(eng.d_arena_base));
        eng.d_arena_base = nullptr;
    }

    if (eng.owns_green_ctx && eng.green_ctx) {
        track(cudaExecutionCtxDestroy(eng.green_ctx));
        eng.green_ctx = nullptr;
        eng.owns_green_ctx = false;
    } else {
        eng.green_ctx = nullptr;
    }

    eng.dma_brick_node     = nullptr;
    eng.dma_ctrl_node      = nullptr;
    eng.dma_splat_node     = nullptr;
    eng.dma_probe_out_node = nullptr;
    return first_err;
}

} // namespace fpv::gpu
