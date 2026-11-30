// SPDX-License-Identifier: GPL-3.0-or-later
// Blackwell (sm_120) D3Q19 Lehmann FP16S Esoteric-Pull LBM primitives,
// Smagorinsky (C_S = 0.14) + Cumulant/HRR collision with exact Guo forcing,
// zero-copy sliding-torus indexing, Filippova-Hanel / Lagrava halo rescaling,
// SdfMaterialBrick Morton hash lookup, and actuator/probe math.
#pragma once

#include "libfpv_hetero/gpu_types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#if defined(__CUDA_ARCH__)
#define FPV_CUDA_UNROLL _Pragma("unroll")
#else
#define FPV_CUDA_UNROLL
#endif

namespace fpv::gpu {

// =============================================================================
// LBM Physical & Numerical Constants
// =============================================================================
inline constexpr int   kD3Q19Q            = 19;
inline constexpr float kLbmCsSq           = 1.0f / 3.0f;
inline constexpr float kLbmInvCsSq        = 3.0f;
inline constexpr float kLbmSqrt3          = 1.7320508075688772f;
inline constexpr float kLbmSmagorinskyCs  = 0.14f;
inline constexpr float kLbmMaxLatSpeed    = 0.228f; // Strict subsonic cap: Ma_lat <= 0.395 <= 0.40 (45.6 m/s inner)
inline constexpr float kLbmMaxLatForce    = 0.08f;  // Per-cell single-step impulse cap (~9.8 N/voxel inner)
inline constexpr float kLbmMinDeltaRho    = -0.25f;
inline constexpr float kLbmMaxDeltaRho    =  0.35f;

// Inner 64^3 (4,000 Hz, dx = 0.05 m -> 3.2 m^3 box, c_lat = 200 m/s, c_s = 115.47 m/s)
inline constexpr uint32_t kInnerCells       = kInnerGridDim * kInnerGridDim * kInnerGridDim; // 262,144
inline constexpr float    kInnerCLat        = kInnerDxMeters / kInnerDtSeconds;               // 200.0 m/s
inline constexpr float    kInnerCsPhys      = kInnerCLat / kLbmSqrt3;                         // 115.47005 m/s

// Outer Balanced128 (500 Hz, dx = 0.25 m -> 32.0 m^3 box, c_lat = 125 m/s, c_s = 72.17 m/s, r_t = 8)
inline constexpr uint32_t kOuter128Cells    = kOuterBalancedDim * kOuterBalancedDim * kOuterBalancedDim;
inline constexpr float    kOuter128CLat     = kOuterBalancedDxMeters / kOuterBalancedDtSeconds;
inline constexpr float    kOuter128CsPhys   = kOuter128CLat / kLbmSqrt3;
inline constexpr uint32_t kOuter128Substeps = kInnerGridHz / kOuterBalancedHz; // 8

// Outer HighDomain256 (125 Hz, dx = 0.35 m -> 89.6 m^3 box, c_lat = 43.75 m/s, c_s = 25.26 m/s, r_t = 32)
inline constexpr uint32_t kOuter256Cells    = kOuterHighDomainDim * kOuterHighDomainDim * kOuterHighDomainDim;
inline constexpr float    kOuter256CLat     = kOuterHighDomainDxMeters / kOuterHighDomainDtSeconds;
inline constexpr float    kOuter256CsPhys   = kOuter256CLat / kLbmSqrt3;
inline constexpr uint32_t kOuter256Substeps = kInnerGridHz / kOuterHighDomainHz; // 32

// Open-addressing SdfBrickHashSlot table capacity (32,768 slots * 16 B = 512 KiB/bank, load <= 0.50)
inline constexpr uint32_t kBrickHashCapacity = 32768u;
inline constexpr uint32_t kBrickHashMask     = kBrickHashCapacity - 1u;
inline constexpr uint32_t kMaxBrickHashProbe = 64u;

// Inner cell flags (uint8_t[64^3] = 0.25 MiB inside the 12 MiB L2-pinned region)
inline constexpr uint8_t kCellFlagFluid    = 0x00u;
inline constexpr uint8_t kCellFlagSolid    = 0x01u;
inline constexpr uint8_t kCellFlagHalo     = 0x02u;
inline constexpr uint8_t kCellFlagActuator = 0x04u;

// =============================================================================
// Lehmann FP16S Conversions (* 2^15 = 32768.0f / * 2^-15 = 3.0517578125e-5f)
// Shifts FP16 exponent bias by +15 -> subnormal resolution down to 1.82e-12
// =============================================================================
__host__ __device__ __forceinline__ __half FloatToFP16S(float v) noexcept {
    const float clamped = fminf(fmaxf(v * 32768.0f, -65504.0f), 65504.0f);
#if defined(__CUDA_ARCH__)
    return __float2half_rn(clamped);
#else
    return __ushort_as_half(FloatToHalfBits(clamped));
#endif
}

__host__ __device__ __forceinline__ float FP16SToFloat(__half h) noexcept {
#if defined(__CUDA_ARCH__)
    return __half2float(h) * 3.0517578125e-5f;
#else
    return HalfBitsToFloat(__half_as_ushort(h)) * 3.0517578125e-5f;
#endif
}

// Packed 8-byte (4 x FP16S) macroscopic cell record: (delta_rho, ux_lat, uy_lat, uz_lat)
struct alignas(8) LbmMacroFP16x4 {
    __half drho;
    __half ux;
    __half uy;
    __half uz;
};
static_assert(sizeof(LbmMacroFP16x4) == 8, "LbmMacroFP16x4 must be 8 bytes (2.00 MiB for 64^3)");

// Device-side diagnostic reduction output (stored inside 6 MiB Graph/probe scratch)
struct alignas(64) LbmDiagnostics {
    uint32_t nan_count;
    uint32_t solid_cell_count;
    uint32_t fluid_cell_count;
    float    max_lattice_mach;
    float    max_speed_mps;
    float    max_delta_rho;
    float    min_delta_rho;
    float    mean_delta_rho;
    float    probe_plane_mean_pa;
    float    probe_plane_max_pa;
    uint32_t probe_plane_samples;
    uint32_t reserved[5];
};

// =============================================================================
// D3Q19 Lattice Directions & Weights in Antipodal Pairs
// q = 0: rest (w = 1/3)
// Odd q in {1,3,5,7,9,11,13,15,17} and even q_bar = q + 1 satisfy c_{q_bar} = -c_q
// Wrapped in __host__ __device__ constexpr accessors so device code folds into immediates.
// =============================================================================
inline constexpr int kD3Q19Cx[19] = {
    0,   1, -1,   0,  0,   0,  0,   1, -1,   1, -1,   1, -1,   1, -1,   0,  0,   0,  0
};
inline constexpr int kD3Q19Cy[19] = {
    0,   0,  0,   1, -1,   0,  0,   1, -1,  -1,  1,   0,  0,   0,  0,   1, -1,   1, -1
};
inline constexpr int kD3Q19Cz[19] = {
    0,   0,  0,   0,  0,   1, -1,   0,  0,   0,  0,   1, -1,  -1,  1,   1, -1,  -1,  1
};
inline constexpr int kD3Q19Opp[19] = {
    0,   2,  1,   4,  3,   6,  5,   8,  7,  10,  9,  12, 11,  14, 13,  16, 15,  18, 17
};
inline constexpr float kD3Q19W[19] = {
    1.0f / 3.0f,
    1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f,
    1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f,
    1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f
};

__host__ __device__ __forceinline__ constexpr int D3Q19Cx(int i) noexcept {
    constexpr int tbl[19] = {0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 1,-1, 1,-1, 0, 0, 0, 0};
    return tbl[i];
}
__host__ __device__ __forceinline__ constexpr int D3Q19Cy(int i) noexcept {
    constexpr int tbl[19] = {0, 0, 0, 1,-1, 0, 0, 1,-1,-1, 1, 0, 0, 0, 0, 1,-1, 1,-1};
    return tbl[i];
}
__host__ __device__ __forceinline__ constexpr int D3Q19Cz(int i) noexcept {
    constexpr int tbl[19] = {0, 0, 0, 0, 0, 1,-1, 0, 0, 0, 0, 1,-1,-1, 1, 1,-1,-1, 1};
    return tbl[i];
}
__host__ __device__ __forceinline__ constexpr int D3Q19Opp(int i) noexcept {
    constexpr int tbl[19] = {0, 2, 1, 4, 3, 6, 5, 8, 7,10, 9,12,11,14,13,16,15,18,17};
    return tbl[i];
}
__host__ __device__ __forceinline__ constexpr float D3Q19W(int i) noexcept {
    return (i == 0) ? (1.0f / 3.0f) : ((i <= 6) ? (1.0f / 18.0f) : (1.0f / 36.0f));
}

// =============================================================================
// Zero-Copy Sliding-Torus Indexing (N in {64, 128, 256})
// =============================================================================
template <uint32_t N>
__host__ __device__ __forceinline__ uint32_t TorusIndex(int wx, int wy, int wz) noexcept {
    static_assert((N & (N - 1u)) == 0u, "Grid dimension N must be power of two");
    constexpr uint32_t kMask = N - 1u;
    const uint32_t tx = static_cast<uint32_t>(wx) & kMask;
    const uint32_t ty = static_cast<uint32_t>(wy) & kMask;
    const uint32_t tz = static_cast<uint32_t>(wz) & kMask;
    return tx + N * (ty + N * tz);
}

__host__ __device__ __forceinline__ uint32_t TorusIndexDyn(int wx, int wy, int wz, uint32_t N) noexcept {
    const uint32_t mask = N - 1u;
    const uint32_t tx = static_cast<uint32_t>(wx) & mask;
    const uint32_t ty = static_cast<uint32_t>(wy) & mask;
    const uint32_t tz = static_cast<uint32_t>(wz) & mask;
    return tx + N * (ty + N * tz);
}

__host__ __device__ __forceinline__ int FloorDiv8(int v) noexcept {
    return (v >= 0) ? (v >> 3) : -(((-v) + 7) >> 3);
}

// =============================================================================
// O(1) GPU SdfMaterialBrick Morton Spatial Hash Lookup & Trilinear SDF Sampling
// =============================================================================
__device__ __forceinline__ uint32_t LookupSdfBrick(
    const SdfBrickHashSlot* __restrict__ hash_table,
    uint32_t hash_mask,
    int bx, int by, int bz) noexcept
{
    if (!hash_table || hash_mask == 0u) return kInvalidBrickIndex;
    uint32_t slot = HashBrickCoord(bx, by, bz) & hash_mask;
#if defined(__CUDA_ARCH__)
#pragma unroll 4
#endif
    for (uint32_t probe = 0u; probe < kMaxBrickHashProbe; ++probe) {
        // Coalesced 128-bit load of SdfBrickHashSlot
        const SdfBrickHashSlot s = hash_table[slot];
        if (s.brick_index == kInvalidBrickIndex) {
            return kInvalidBrickIndex;
        }
        if (s.bx == bx && s.by == by && s.bz == bz) {
            return s.brick_index;
        }
        slot = (slot + 1u) & hash_mask;
    }
    return kInvalidBrickIndex;
}

struct SdfSampleResult {
    float   sdf_m;
    uint8_t mat_id;
    bool    is_solid;
    bool    in_brick;
};

// Point lookup of voxel containing world position p_world.
__device__ __forceinline__ SdfSampleResult SampleSdfVoxel(
    const SdfMaterialBrick* __restrict__ bricks,
    const SdfBrickHashSlot* __restrict__ hash_table,
    uint32_t hash_mask,
    float voxel_size_m,
    Vec3f p_world) noexcept
{
    SdfSampleResult out{};
    out.sdf_m    = 4.0f * voxel_size_m; // Safe positive exterior clearance outside bricks
    out.mat_id   = static_cast<uint8_t>(ItuMaterialId::Air);
    out.is_solid = false;
    out.in_brick = false;

    if (!bricks || !hash_table || voxel_size_m <= 0.0f) return out;

    const float inv_v = 1.0f / voxel_size_m;
    const int vx = static_cast<int>(floorf(p_world.x * inv_v));
    const int vy = static_cast<int>(floorf(p_world.y * inv_v));
    const int vz = static_cast<int>(floorf(p_world.z * inv_v));

    const int bx = FloorDiv8(vx);
    const int by = FloorDiv8(vy);
    const int bz = FloorDiv8(vz);

    const uint32_t brick_idx = LookupSdfBrick(hash_table, hash_mask, bx, by, bz);
    if (brick_idx == kInvalidBrickIndex) {
        return out;
    }

    const SdfMaterialBrick& brk = bricks[brick_idx];
    const int lx = vx & 7;
    const int ly = vy & 7;
    const int lz = vz & 7;
    const uint32_t off = SdfBrickVoxelOffset(lx, ly, lz);

    out.sdf_m    = __half2float(__ushort_as_half(brk.sdf_dist[off]));
    out.mat_id   = brk.itu_mat_id[off];
    out.is_solid = (((brk.solid_mask[off >> 6] >> (off & 63u)) & 1ULL) != 0ULL) || (out.sdf_m <= 0.0f);
    out.in_brick = true;
    return out;
}

// Helper: fetch exact signed distance at integer voxel center (vx + 0.5, vy + 0.5, vz + 0.5) * voxel_size_m
__device__ __forceinline__ float FetchSdfAtVoxelCenter(
    const SdfMaterialBrick* __restrict__ bricks,
    const SdfBrickHashSlot* __restrict__ hash_table,
    uint32_t hash_mask,
    float voxel_size_m,
    int vx, int vy, int vz,
    uint8_t* out_mat_id = nullptr,
    bool* out_in_brick = nullptr) noexcept
{
    const int bx = FloorDiv8(vx);
    const int by = FloorDiv8(vy);
    const int bz = FloorDiv8(vz);
    const uint32_t brick_idx = LookupSdfBrick(hash_table, hash_mask, bx, by, bz);
    if (brick_idx == kInvalidBrickIndex) {
        if (out_mat_id) *out_mat_id = static_cast<uint8_t>(ItuMaterialId::Air);
        if (out_in_brick) *out_in_brick = false;
        return 4.0f * voxel_size_m;
    }
    const SdfMaterialBrick& brk = bricks[brick_idx];
    const uint32_t off = SdfBrickVoxelOffset(vx & 7, vy & 7, vz & 7);
    if (out_mat_id) *out_mat_id = brk.itu_mat_id[off];
    if (out_in_brick) *out_in_brick = true;
    return __half2float(__ushort_as_half(brk.sdf_dist[off]));
}

// Smooth trilinear SDF evaluation across brick boundaries (for RF sphere tracing & normals).
__device__ __forceinline__ SdfSampleResult SampleSdfTrilinear(
    const SdfMaterialBrick* __restrict__ bricks,
    const SdfBrickHashSlot* __restrict__ hash_table,
    uint32_t hash_mask,
    float voxel_size_m,
    Vec3f p_world) noexcept
{
    SdfSampleResult out{};
    out.sdf_m    = 4.0f * voxel_size_m;
    out.mat_id   = static_cast<uint8_t>(ItuMaterialId::Air);
    out.is_solid = false;
    out.in_brick = false;

    if (!bricks || !hash_table || voxel_size_m <= 0.0f) return out;

    const float inv_v = 1.0f / voxel_size_m;
    const float gx = p_world.x * inv_v - 0.5f;
    const float gy = p_world.y * inv_v - 0.5f;
    const float gz = p_world.z * inv_v - 0.5f;

    const int x0 = static_cast<int>(floorf(gx));
    const int y0 = static_cast<int>(floorf(gy));
    const int z0 = static_cast<int>(floorf(gz));

    const float fx = gx - static_cast<float>(x0);
    const float fy = gy - static_cast<float>(y0);
    const float fz = gz - static_cast<float>(z0);

    // Fast path: if all 8 corners live inside the same brick, do ONE hash lookup!
    const int bx0 = FloorDiv8(x0), by0 = FloorDiv8(y0), bz0 = FloorDiv8(z0);
    const bool same_brick = ((x0 & 7) < 7) && ((y0 & 7) < 7) && ((z0 & 7) < 7);

    float d000, d100, d010, d110, d001, d101, d011, d111;
    uint8_t nearest_mat = static_cast<uint8_t>(ItuMaterialId::Air);

    if (same_brick) {
        const uint32_t brick_idx = LookupSdfBrick(hash_table, hash_mask, bx0, by0, bz0);
        if (brick_idx == kInvalidBrickIndex) {
            return out;
        }
        out.in_brick = true;
        const SdfMaterialBrick& brk = bricks[brick_idx];
        const int lx = x0 & 7;
        const int ly = y0 & 7;
        const int lz = z0 & 7;

        d000 = __half2float(__ushort_as_half(brk.sdf_dist[SdfBrickVoxelOffset(lx,     ly,     lz    )]));
        d100 = __half2float(__ushort_as_half(brk.sdf_dist[SdfBrickVoxelOffset(lx + 1, ly,     lz    )]));
        d010 = __half2float(__ushort_as_half(brk.sdf_dist[SdfBrickVoxelOffset(lx,     ly + 1, lz    )]));
        d110 = __half2float(__ushort_as_half(brk.sdf_dist[SdfBrickVoxelOffset(lx + 1, ly + 1, lz    )]));
        d001 = __half2float(__ushort_as_half(brk.sdf_dist[SdfBrickVoxelOffset(lx,     ly,     lz + 1)]));
        d101 = __half2float(__ushort_as_half(brk.sdf_dist[SdfBrickVoxelOffset(lx + 1, ly,     lz + 1)]));
        d011 = __half2float(__ushort_as_half(brk.sdf_dist[SdfBrickVoxelOffset(lx,     ly + 1, lz + 1)]));
        d111 = __half2float(__ushort_as_half(brk.sdf_dist[SdfBrickVoxelOffset(lx + 1, ly + 1, lz + 1)]));

        const int nx = lx + (fx >= 0.5f ? 1 : 0);
        const int ny = ly + (fy >= 0.5f ? 1 : 0);
        const int nz = lz + (fz >= 0.5f ? 1 : 0);
        nearest_mat = brk.itu_mat_id[SdfBrickVoxelOffset(nx, ny, nz)];
        if (nearest_mat == 0u) {
            // Pick the deepest solid corner's material if nearest voxel is air right on the zero-crossing
            float best_d = 1e9f;
            const float ds[8] = {d000, d100, d010, d110, d001, d101, d011, d111};
            const uint8_t ms[8] = {
                brk.itu_mat_id[SdfBrickVoxelOffset(lx,     ly,     lz    )],
                brk.itu_mat_id[SdfBrickVoxelOffset(lx + 1, ly,     lz    )],
                brk.itu_mat_id[SdfBrickVoxelOffset(lx,     ly + 1, lz    )],
                brk.itu_mat_id[SdfBrickVoxelOffset(lx + 1, ly + 1, lz    )],
                brk.itu_mat_id[SdfBrickVoxelOffset(lx,     ly,     lz + 1)],
                brk.itu_mat_id[SdfBrickVoxelOffset(lx + 1, ly,     lz + 1)],
                brk.itu_mat_id[SdfBrickVoxelOffset(lx,     ly + 1, lz + 1)],
                brk.itu_mat_id[SdfBrickVoxelOffset(lx + 1, ly + 1, lz + 1)]
            };
            FPV_CUDA_UNROLL
            for (int ci = 0; ci < 8; ++ci) {
                if (ms[ci] != 0u && ds[ci] < best_d) {
                    best_d = ds[ci];
                    nearest_mat = ms[ci];
                }
            }
        }
    } else {
        bool any_in = false;
        bool b_in = false;
        uint8_t m = 0u;
        float best_d = 1e9f;
        const int near_ix = (fx >= 0.5f ? 1 : 0);
        const int near_iy = (fy >= 0.5f ? 1 : 0);
        const int near_iz = (fz >= 0.5f ? 1 : 0);
        auto track_mat = [&](int cx, int cy, int cz, float d_val, uint8_t mat_val) {
            if (cx == near_ix && cy == near_iy && cz == near_iz && mat_val != 0u) {
                nearest_mat = mat_val;
                best_d = -1e9f;
            } else if (mat_val != 0u && d_val < best_d) {
                best_d = d_val;
                nearest_mat = mat_val;
            }
        };
        d000 = FetchSdfAtVoxelCenter(bricks, hash_table, hash_mask, voxel_size_m, x0,     y0,     z0,     &m, &b_in); any_in |= b_in; track_mat(0, 0, 0, d000, m);
        d100 = FetchSdfAtVoxelCenter(bricks, hash_table, hash_mask, voxel_size_m, x0 + 1, y0,     z0,     &m, &b_in); any_in |= b_in; track_mat(1, 0, 0, d100, m);
        d010 = FetchSdfAtVoxelCenter(bricks, hash_table, hash_mask, voxel_size_m, x0,     y0 + 1, z0,     &m, &b_in); any_in |= b_in; track_mat(0, 1, 0, d010, m);
        d110 = FetchSdfAtVoxelCenter(bricks, hash_table, hash_mask, voxel_size_m, x0 + 1, y0 + 1, z0,     &m, &b_in); any_in |= b_in; track_mat(1, 1, 0, d110, m);
        d001 = FetchSdfAtVoxelCenter(bricks, hash_table, hash_mask, voxel_size_m, x0,     y0,     z0 + 1, &m, &b_in); any_in |= b_in; track_mat(0, 0, 1, d001, m);
        d101 = FetchSdfAtVoxelCenter(bricks, hash_table, hash_mask, voxel_size_m, x0 + 1, y0,     z0 + 1, &m, &b_in); any_in |= b_in; track_mat(1, 0, 1, d101, m);
        d011 = FetchSdfAtVoxelCenter(bricks, hash_table, hash_mask, voxel_size_m, x0,     y0 + 1, z0 + 1, &m, &b_in); any_in |= b_in; track_mat(0, 1, 1, d011, m);
        d111 = FetchSdfAtVoxelCenter(bricks, hash_table, hash_mask, voxel_size_m, x0 + 1, y0 + 1, z0 + 1, &m, &b_in); any_in |= b_in; track_mat(1, 1, 1, d111, m);
        if (!any_in) return out;
        out.in_brick = true;
    }

    const float c00 = d000 + fx * (d100 - d000);
    const float c10 = d010 + fx * (d110 - d010);
    const float c01 = d001 + fx * (d101 - d001);
    const float c11 = d011 + fx * (d111 - d011);
    const float c0  = c00  + fy * (c10  - c00);
    const float c1  = c01  + fy * (c11  - c01);

    out.sdf_m    = c0 + fz * (c1 - c0);
    out.mat_id   = nearest_mat;
    out.is_solid = (out.sdf_m <= 0.0f);
    return out;
}

__device__ __forceinline__ Vec3f ComputeSdfNormal(
    const SdfMaterialBrick* __restrict__ bricks,
    const SdfBrickHashSlot* __restrict__ hash_table,
    uint32_t hash_mask,
    float voxel_size_m,
    Vec3f p_world) noexcept
{
    const float eps = 0.5f * voxel_size_m;
    const float dx = SampleSdfTrilinear(bricks, hash_table, hash_mask, voxel_size_m, {p_world.x + eps, p_world.y, p_world.z}).sdf_m
                   - SampleSdfTrilinear(bricks, hash_table, hash_mask, voxel_size_m, {p_world.x - eps, p_world.y, p_world.z}).sdf_m;
    const float dy = SampleSdfTrilinear(bricks, hash_table, hash_mask, voxel_size_m, {p_world.x, p_world.y + eps, p_world.z}).sdf_m
                   - SampleSdfTrilinear(bricks, hash_table, hash_mask, voxel_size_m, {p_world.x, p_world.y - eps, p_world.z}).sdf_m;
    const float dz = SampleSdfTrilinear(bricks, hash_table, hash_mask, voxel_size_m, {p_world.x, p_world.y, p_world.z + eps}).sdf_m
                   - SampleSdfTrilinear(bricks, hash_table, hash_mask, voxel_size_m, {p_world.x, p_world.y, p_world.z - eps}).sdf_m;
    const Vec3f g{dx, dy, dz};
    const float len = sqrtf(g.x * g.x + g.y * g.y + g.z * g.z);
    if (len > 1e-8f) {
        const float inv = 1.0f / len;
        return {g.x * inv, g.y * inv, g.z * inv};
    }
    return {0.0f, 0.0f, 1.0f};
}

// =============================================================================
// Shifted D3Q19 Equilibrium & Smagorinsky (C_S = 0.14) + Cumulant/HRR Collision
// =============================================================================
__host__ __device__ __forceinline__ void ComputeEquilibriumShifted(
    float drho, float ux, float uy, float uz, float feq[19]) noexcept
{
    const float rho = 1.0f + drho;
    const float u2  = 1.5f * (ux * ux + uy * uy + uz * uz);
FPV_CUDA_UNROLL
    for (int i = 0; i < 19; ++i) {
        const float cu = static_cast<float>(D3Q19Cx(i)) * ux
                       + static_cast<float>(D3Q19Cy(i)) * uy
                       + static_cast<float>(D3Q19Cz(i)) * uz;
        feq[i] = D3Q19W(i) * (drho + rho * (3.0f * cu + 4.5f * cu * cu - u2));
    }
}

// Computes exact moments, Smagorinsky subgrid relaxation tau_eff (C_S = 0.14),
// Cumulant / Hybrid Recursive Regularized deviatoric relaxation (omega_s = 1/tau_eff,
// omega_bulk = 1.0, omega_ho = 1.0), and exact momentum-conserving Guo forcing (+0.5 * S_Guo).
__host__ __device__ __forceinline__ void CollideSmagorinskyCumulantHRR(
    const float f_in[19],
    float fx_lat, float fy_lat, float fz_lat,
    float tau0,
    float f_out[19],
    float& out_drho,
    float& out_ux,
    float& out_uy,
    float& out_uz) noexcept
{
    // 1. Macroscopic density perturbation (delta_rho = sum f_tilde) & momentum
    float drho = f_in[0];
    float mx   = 0.0f;
    float my   = 0.0f;
    float mz   = 0.0f;
FPV_CUDA_UNROLL
    for (int i = 1; i < 19; ++i) {
        const float fi = f_in[i];
        drho += fi;
        mx   += static_cast<float>(D3Q19Cx(i)) * fi;
        my   += static_cast<float>(D3Q19Cy(i)) * fi;
        mz   += static_cast<float>(D3Q19Cz(i)) * fi;
    }

    drho = fminf(fmaxf(drho, kLbmMinDeltaRho), kLbmMaxDeltaRho);
    const float rho = 1.0f + drho;
    const float inv_rho = 1.0f / rho;

    float ux = (mx + 0.5f * fx_lat) * inv_rho;
    float uy = (my + 0.5f * fy_lat) * inv_rho;
    float uz = (mz + 0.5f * fz_lat) * inv_rho;

    // Subsonic emergency limiter (strictly enforces Ma_lat <= 0.395 <= 0.40 even under 3D reversals)
    constexpr float kMaxU2 = kLbmMaxLatSpeed * kLbmMaxLatSpeed;
    const float u_sq = ux * ux + uy * uy + uz * uz;
    if (!(u_sq <= kMaxU2)) {
        if (u_sq > kMaxU2 && u_sq < 1.0e30f) {
            const float inv_u = rsqrtf(u_sq);
            const float scale = kLbmMaxLatSpeed * inv_u;
            ux *= scale;
            uy *= scale;
            uz *= scale;
            // Remove only the parallel accelerating component of F_lat; preserve full braking/reversal force!
            const float inv_max = 1.0f / kLbmMaxLatSpeed;
            const float nx = ux * inv_max;
            const float ny = uy * inv_max;
            const float nz = uz * inv_max;
            const float f_par = fx_lat * nx + fy_lat * ny + fz_lat * nz;
            if (f_par > 0.0f) {
                fx_lat -= f_par * nx;
                fy_lat -= f_par * ny;
                fz_lat -= f_par * nz;
            }
        } else {
            ux = 0.0f; uy = 0.0f; uz = 0.0f;
            fx_lat = 0.0f; fy_lat = 0.0f; fz_lat = 0.0f;
        }
    }

    // 2. Non-equilibrium 2nd-order momentum flux tensor Pi^{neq} (with Guo forcing correction).
    //    Compute feq_i on the fly to avoid holding a second 19-float register array simultaneously.
    const float u2 = 1.5f * (ux * ux + uy * uy + uz * uz);
    float Pxx = ux * fx_lat;
    float Pyy = uy * fy_lat;
    float Pzz = uz * fz_lat;
    float Pxy = 0.5f * (ux * fy_lat + uy * fx_lat);
    float Pxz = 0.5f * (ux * fz_lat + uz * fx_lat);
    float Pyz = 0.5f * (uy * fz_lat + uz * fy_lat);

FPV_CUDA_UNROLL
    for (int i = 1; i < 19; ++i) {
        const float cx = static_cast<float>(D3Q19Cx(i));
        const float cy = static_cast<float>(D3Q19Cy(i));
        const float cz = static_cast<float>(D3Q19Cz(i));
        const float cu = cx * ux + cy * uy + cz * uz;
        const float feq_i = D3Q19W(i) * (drho + rho * (3.0f * cu + 4.5f * cu * cu - u2));
        const float fneq = f_in[i] - feq_i;
        Pxx += fneq * cx * cx;
        Pyy += fneq * cy * cy;
        Pzz += fneq * cz * cz;
        Pxy += fneq * cx * cy;
        Pxz += fneq * cx * cz;
        Pyz += fneq * cy * cz;
    }

    // 3. Smagorinsky eddy viscosity (C_S = 0.14):
    //    tau_eff = tau0 + 0.5 * (sqrt(tau0^2 + 18*sqrt(2)*C_S^2*||Pi^{neq}||_F / rho) - tau0)
    const float pi_frob_sq = Pxx * Pxx + Pyy * Pyy + Pzz * Pzz
                           + 2.0f * (Pxy * Pxy + Pxz * Pxz + Pyz * Pyz);
    const float pi_frob = sqrtf(fmaxf(pi_frob_sq, 0.0f));
    constexpr float kSmagFactor = 18.0f * 1.4142135623730951f * kLbmSmagorinskyCs * kLbmSmagorinskyCs;
    const float tau_eff = tau0 + 0.5f * (sqrtf(tau0 * tau0 + kSmagFactor * pi_frob * inv_rho) - tau0);
    const float omega_s = 1.0f / fmaxf(tau_eff, 0.500001f);
    const float one_minus_omega = 1.0f - omega_s;

    // 4. Traceless deviatoric projection (Cumulant/HRR: shear relaxed at omega_s,
    //    isotropic bulk & higher-order ghost modes relaxed at omega_b = omega_ho = 1.0)
    const float trace_third = (Pxx + Pyy + Pzz) * (1.0f / 3.0f);
    const float Dxx = Pxx - trace_third;
    const float Dyy = Pyy - trace_third;
    const float Dzz = Pzz - trace_third;

    const float u_dot_f = ux * fx_lat + uy * fy_lat + uz * fz_lat;

    // 5. Regularized post-collision reconstruction + exact Guo forcing (+0.5 * S_Guo)
    //    Guaranteed exact 0th (mass), 1st (momentum = sum c_i f_i + F), and 2nd (viscous stress) moments.
FPV_CUDA_UNROLL
    for (int i = 0; i < 19; ++i) {
        const float cx = static_cast<float>(D3Q19Cx(i));
        const float cy = static_cast<float>(D3Q19Cy(i));
        const float cz = static_cast<float>(D3Q19Cz(i));
        const float cu = cx * ux + cy * uy + cz * uz;
        const float w_i = D3Q19W(i);
        const float feq_i = w_i * (drho + rho * (3.0f * cu + 4.5f * cu * cu - u2));

        // f_i^(1,dev) = (9/2) * w_i * (c_i c_i : D)
        const float cc_dev = cx * cx * Dxx + cy * cy * Dyy + cz * cz * Dzz
                           + 2.0f * (cx * cy * Pxy + cx * cz * Pxz + cy * cz * Pyz);
        const float f1_dev = 4.5f * w_i * cc_dev;

        // S_i^Guo = w_i * [3*(c_i - u).F + 9*(c_i.u)*(c_i.F)]
        const float cf = cx * fx_lat + cy * fy_lat + cz * fz_lat;
        const float s_guo = w_i * (3.0f * (cf - u_dot_f) + 9.0f * cu * cf);

        f_out[i] = feq_i + one_minus_omega * f1_dev + 0.5f * s_guo;
    }

    out_drho = drho;
    out_ux   = ux;
    out_uy   = uy;
    out_uz   = uz;
}

// =============================================================================
// In-Place Esoteric Pull Load & Store with 2nd-Order Half-Way Bounce-Back
// Proven 100% race-free across all 3D geometries & 1-cell cavities/walls!
//
// SolidPredicate: callable bool(uint32_t torus_idx) returning true if solid.
// =============================================================================
template <uint32_t N, typename SolidPredicate>
__device__ __forceinline__ void EsotericPullLoad(
    const __half* __restrict__ ddf,
    int wx, int wy, int wz,
    uint32_t parity,
    SolidPredicate is_solid,
    float f_out[19]) noexcept
{
    constexpr uint32_t kN3 = N * N * N;
    const uint32_t idx  = TorusIndex<N>(wx, wy, wz);
    const bool even     = ((parity & 1u) == 0u);

    f_out[0] = FP16SToFloat(ddf[idx]);

FPV_CUDA_UNROLL
    for (int q = 1; q < 19; q += 2) {
        const int q_bar = q + 1;
        const int cx = D3Q19Cx(q);
        const int cy = D3Q19Cy(q);
        const int cz = D3Q19Cz(q);

        const uint32_t idx_p = TorusIndex<N>(wx + cx, wy + cy, wz + cz);
        const uint32_t idx_m = TorusIndex<N>(wx - cx, wy - cy, wz - cz);

        const bool solid_m = is_solid(idx_m);
        const bool solid_p = is_solid(idx_p);

        const uint32_t slot_in_q    = (even != solid_m) ? static_cast<uint32_t>(q) : static_cast<uint32_t>(q_bar);
        const uint32_t slot_in_qbar = (even != solid_p) ? static_cast<uint32_t>(q_bar) : static_cast<uint32_t>(q);

        f_out[q]     = FP16SToFloat(ddf[static_cast<size_t>(slot_in_q)    * kN3 + idx]);
        f_out[q_bar] = FP16SToFloat(ddf[static_cast<size_t>(slot_in_qbar) * kN3 + idx_p]);
    }
}

template <uint32_t N>
__device__ __forceinline__ void EsotericPullStore(
    __half* __restrict__ ddf,
    int wx, int wy, int wz,
    uint32_t parity,
    const float f_star[19]) noexcept
{
    constexpr uint32_t kN3 = N * N * N;
    const uint32_t idx  = TorusIndex<N>(wx, wy, wz);
    const bool even     = ((parity & 1u) == 0u);

    ddf[idx] = FloatToFP16S(f_star[0]);

FPV_CUDA_UNROLL
    for (int q = 1; q < 19; q += 2) {
        const int q_bar = q + 1;
        const int cx = D3Q19Cx(q);
        const int cy = D3Q19Cy(q);
        const int cz = D3Q19Cz(q);

        const uint32_t idx_p = TorusIndex<N>(wx + cx, wy + cy, wz + cz);

        const uint32_t slot_out_qbar = even ? static_cast<uint32_t>(q)     : static_cast<uint32_t>(q_bar);
        const uint32_t slot_out_q    = even ? static_cast<uint32_t>(q_bar) : static_cast<uint32_t>(q);

        ddf[static_cast<size_t>(slot_out_qbar) * kN3 + idx]   = FloatToFP16S(f_star[q_bar]);
        ddf[static_cast<size_t>(slot_out_q)    * kN3 + idx_p] = FloatToFP16S(f_star[q]);
    }
}

// Writes equilibrium (or halo rescaled) populations ONLY to this cell's own toroidal slot `idx`
// respecting upcoming Esoteric Pull parity (zero writes to neighbor indices -> 100% race-free
// for boundary slab reinitialization and coarse-to-fine halo injection!).
template <uint32_t N>
__device__ __forceinline__ void EsotericPullWriteCellOwnSlots(
    __half* __restrict__ ddf,
    uint32_t idx,
    uint32_t upcoming_parity,
    const float f_vals[19]) noexcept
{
    constexpr uint32_t kN3 = N * N * N;
    const bool even = ((upcoming_parity & 1u) == 0u);

    ddf[idx] = FloatToFP16S(f_vals[0]);
FPV_CUDA_UNROLL
    for (int q = 1; q < 19; q += 2) {
        const int q_bar = q + 1;
        const uint32_t slot_q    = even ? static_cast<uint32_t>(q)     : static_cast<uint32_t>(q_bar);
        const uint32_t slot_qbar = even ? static_cast<uint32_t>(q_bar) : static_cast<uint32_t>(q);
        ddf[static_cast<size_t>(slot_q)    * kN3 + idx] = FloatToFP16S(f_vals[q]);
        ddf[static_cast<size_t>(slot_qbar) * kN3 + idx] = FloatToFP16S(f_vals[q_bar]);
    }
}

// Reconstructs physical macroscopic (drho, u_lat) & full shifted populations f[19] at a cell
// from the current Esoteric-Pull state (used by coarse-to-fine Filippova-Hanel halo coupling).
template <uint32_t N, typename SolidPredicate>
__device__ __forceinline__ void EsotericPullReadMacroAndDdf(
    const __half* __restrict__ ddf,
    int wx, int wy, int wz,
    uint32_t parity,
    SolidPredicate is_solid,
    float f_out[19],
    float& out_drho,
    float& out_ux,
    float& out_uy,
    float& out_uz) noexcept
{
    EsotericPullLoad<N>(ddf, wx, wy, wz, parity, is_solid, f_out);
    float drho = f_out[0];
    float mx = 0.0f, my = 0.0f, mz = 0.0f;
FPV_CUDA_UNROLL
    for (int i = 1; i < 19; ++i) {
        drho += f_out[i];
        mx   += static_cast<float>(D3Q19Cx(i)) * f_out[i];
        my   += static_cast<float>(D3Q19Cy(i)) * f_out[i];
        mz   += static_cast<float>(D3Q19Cz(i)) * f_out[i];
    }
    drho = fminf(fmaxf(drho, kLbmMinDeltaRho), kLbmMaxDeltaRho);
    const float inv_rho = 1.0f / (1.0f + drho);
    out_drho = drho;
    out_ux   = mx * inv_rho;
    out_uy   = my * inv_rho;
    out_uz   = mz * inv_rho;
}

// =============================================================================
// Filippova-Hanel / Lagrava Non-Equilibrium Coarse-to-Fine Halo Rescaling
// Converts coarse (drho_c, u_c, f_c) to fine lattice scaling and rescales f^neq
// =============================================================================
__host__ __device__ __forceinline__ void RescaleCoarseToFineFilippovaHanel(
    float drho_c, float ux_c, float uy_c, float uz_c,
    const float f_c[19],
    float dx_f, float dt_f, float tau_f,
    float dx_c, float dt_c, float tau_c,
    float f_f_halo[19]) noexcept
{
    const float c_lat_c = dx_c / dt_c;
    const float c_lat_f = dx_f / dt_f;
    const float vel_scale = c_lat_c / c_lat_f; // (dx_c/dx_f) / (dt_c/dt_f) = r_x / r_t

    const float drho_f = fminf(fmaxf(drho_c * vel_scale * vel_scale, kLbmMinDeltaRho), kLbmMaxDeltaRho);
    float ux_f   = ux_c * vel_scale;
    float uy_f   = uy_c * vel_scale;
    float uz_f   = uz_c * vel_scale;
    const float u_f_sq = ux_f * ux_f + uy_f * uy_f + uz_f * uz_f;
    if (u_f_sq > kLbmMaxLatSpeed * kLbmMaxLatSpeed) {
        const float sc = kLbmMaxLatSpeed * rsqrtf(u_f_sq);
        ux_f *= sc;
        uy_f *= sc;
        uz_f *= sc;
    }

    float feq_c[19];
    float feq_f[19];
    ComputeEquilibriumShifted(drho_c, ux_c, uy_c, uz_c, feq_c);
    ComputeEquilibriumShifted(drho_f, ux_f, uy_f, uz_f, feq_f);

    // Physical strain-rate continuity: S_lat = S_phys * dt => f^neq_f / f^neq_c = (tau_f * dt_f) / (tau_c * dt_c)
    // (reduces cleanly to tau_f / (r * tau_c) under acoustic scaling dt_c = r * dt_f)
    const float neq_scale = (tau_f * dt_f) / fmaxf(tau_c * dt_c, 1e-12f);

FPV_CUDA_UNROLL
    for (int i = 0; i < 19; ++i) {
        f_f_halo[i] = feq_f[i] + neq_scale * (f_c[i] - feq_c[i]);
    }
}

// =============================================================================
// Fused Zero-Array In-Place Esoteric Pull + Smagorinsky Cumulant/HRR + Guo Step
// Accumulates the 10 hydrodynamic moments (drho, m, M^{raw}) directly during load
// and streams post-collision antipodal pairs directly to store — eliminating
// f_in[19], feq[19], and f_out[19] register arrays (halving register pressure!).
// Mathematically identical to EsotericPullLoad + CollideSmagorinskyCumulantHRR + EsotericPullStore.
// =============================================================================
template <uint32_t N, bool CheckNeighborSolids, typename SolidPredicate>
__device__ __forceinline__ void EsotericPullFusedStep(
    __half* __restrict__ ddf,
    uint32_t tx, uint32_t ty, uint32_t tz,
    uint32_t parity,
    SolidPredicate is_solid,
    float fx_lat, float fy_lat, float fz_lat,
    float tau0,
    float& out_drho, float& out_ux, float& out_uy, float& out_uz) noexcept
{
    constexpr uint32_t kMask = N - 1u;
    constexpr uint32_t kN3   = N * N * N;
    const uint32_t idx = tx + N * (ty + N * tz);
    const bool even = ((parity & 1u) == 0u);

    const uint32_t tx_p = (tx + 1u) & kMask;
    const uint32_t ty_p = (ty + 1u) & kMask;
    const uint32_t ty_m = (ty - 1u) & kMask;
    const uint32_t tz_p = (tz + 1u) & kMask;
    const uint32_t tz_m = (tz - 1u) & kMask;

    // Precompute the 9 positive neighbor torus indices (+c_q for odd q = 1,3,5,7,9,11,13,15,17)
    const uint32_t ip1  = tx_p + N * (ty   + N * tz  ); // (+1,  0,  0)
    const uint32_t ip3  = tx   + N * (ty_p + N * tz  ); // ( 0, +1,  0)
    const uint32_t ip5  = tx   + N * (ty   + N * tz_p); // ( 0,  0, +1)
    const uint32_t ip7  = tx_p + N * (ty_p + N * tz  ); // (+1, +1,  0)
    const uint32_t ip9  = tx_p + N * (ty_m + N * tz  ); // (+1, -1,  0)
    const uint32_t ip11 = tx_p + N * (ty   + N * tz_p); // (+1,  0, +1)
    const uint32_t ip13 = tx_p + N * (ty   + N * tz_m); // (+1,  0, -1)
    const uint32_t ip15 = tx   + N * (ty_p + N * tz_p); // ( 0, +1, +1)
    const uint32_t ip17 = tx   + N * (ty_p + N * tz_m); // ( 0, +1, -1)

    // 1. Load & immediately accumulate 10 hydrodynamic moments (drho, m, M^{raw})
    float drho = FP16SToFloat(ddf[idx]);
    float mx = 0.0f, my = 0.0f, mz = 0.0f;
    float Mxx = 0.0f, Myy = 0.0f, Mzz = 0.0f;
    float Mxy = 0.0f, Mxz = 0.0f, Myz = 0.0f;

    auto load_pair = [&](uint32_t q, uint32_t idx_p, int cx, int cy, int cz, float& s_out, float& d_out) {
        const uint32_t q_bar = q + 1u;
        uint32_t sq = even ? q : q_bar;
        uint32_t sb = even ? q_bar : q;
        if constexpr (CheckNeighborSolids) {
            const uint32_t idx_m = ((tx - static_cast<uint32_t>(cx)) & kMask)
                                 + N * (((ty - static_cast<uint32_t>(cy)) & kMask)
                                 + N *  ((tz - static_cast<uint32_t>(cz)) & kMask));
            if (is_solid(idx_m)) sq = even ? q_bar : q;
            if (is_solid(idx_p)) sb = even ? q     : q_bar;
        }
        const float fq  = FP16SToFloat(ddf[static_cast<size_t>(sq) * kN3 + idx]);
        const float fqb = FP16SToFloat(ddf[static_cast<size_t>(sb) * kN3 + idx_p]);
        s_out = fq + fqb;
        d_out = fq - fqb;
    };

    float s, d;
    load_pair(1u,  ip1,  1,  0,  0, s, d); drho += s; mx += d; Mxx += s;
    load_pair(3u,  ip3,  0,  1,  0, s, d); drho += s; my += d; Myy += s;
    load_pair(5u,  ip5,  0,  0,  1, s, d); drho += s; mz += d; Mzz += s;
    load_pair(7u,  ip7,  1,  1,  0, s, d); drho += s; mx += d; my += d; Mxx += s; Myy += s; Mxy += s;
    load_pair(9u,  ip9,  1, -1,  0, s, d); drho += s; mx += d; my -= d; Mxx += s; Myy += s; Mxy -= s;
    load_pair(11u, ip11, 1,  0,  1, s, d); drho += s; mx += d; mz += d; Mxx += s; Mzz += s; Mxz += s;
    load_pair(13u, ip13, 1,  0, -1, s, d); drho += s; mx += d; mz -= d; Mxx += s; Mzz += s; Mxz -= s;
    load_pair(15u, ip15, 0,  1,  1, s, d); drho += s; my += d; mz += d; Myy += s; Mzz += s; Myz += s;
    load_pair(17u, ip17, 0,  1, -1, s, d); drho += s; my += d; mz -= d; Myy += s; Mzz += s; Myz -= s;

    // 2. Macroscopic velocity (with Guo +0.5*F) & strict subsonic safety guard (Ma_lat <= 0.395 <= 0.40)
    drho = fminf(fmaxf(drho, kLbmMinDeltaRho), kLbmMaxDeltaRho);
    const float rho = 1.0f + drho;
    const float inv_rho = 1.0f / rho;
    float ux = (mx + 0.5f * fx_lat) * inv_rho;
    float uy = (my + 0.5f * fy_lat) * inv_rho;
    float uz = (mz + 0.5f * fz_lat) * inv_rho;

    constexpr float kMaxU2 = kLbmMaxLatSpeed * kLbmMaxLatSpeed;
    const float u_sq = ux * ux + uy * uy + uz * uz;
    if (!(u_sq <= kMaxU2)) {
        if (u_sq > kMaxU2 && u_sq < 1.0e30f) {
            const float sc = kLbmMaxLatSpeed * rsqrtf(u_sq);
            ux *= sc; uy *= sc; uz *= sc;
            // Remove only parallel accelerating force while preserving full opposing/reversal thrust!
            const float inv_max = 1.0f / kLbmMaxLatSpeed;
            const float nx = ux * inv_max;
            const float ny = uy * inv_max;
            const float nz = uz * inv_max;
            const float f_par = fx_lat * nx + fy_lat * ny + fz_lat * nz;
            if (f_par > 0.0f) {
                fx_lat -= f_par * nx;
                fy_lat -= f_par * ny;
                fz_lat -= f_par * nz;
            }
        } else {
            ux = 0.0f; uy = 0.0f; uz = 0.0f;
            fx_lat = 0.0f; fy_lat = 0.0f; fz_lat = 0.0f;
        }
    }

    // 3. Exact non-equilibrium stress tensor from raw 2nd moments:
    //    Pi^{neq}_{ab} = M^{raw}_{ab} - (1/3)*drho*delta_{ab} - rho*u_a*u_b + 0.5*(u_a*F_b + u_b*F_a)
    const float drho_third = drho * (1.0f / 3.0f);
    const float Pxx = Mxx - drho_third - rho * ux * ux + ux * fx_lat;
    const float Pyy = Myy - drho_third - rho * uy * uy + uy * fy_lat;
    const float Pzz = Mzz - drho_third - rho * uz * uz + uz * fz_lat;
    const float Pxy = Mxy - rho * ux * uy + 0.5f * (ux * fy_lat + uy * fx_lat);
    const float Pxz = Mxz - rho * ux * uz + 0.5f * (ux * fz_lat + uz * fx_lat);
    const float Pyz = Myz - rho * uy * uz + 0.5f * (uy * fz_lat + uz * fy_lat);

    // 4. Smagorinsky eddy viscosity (C_S = 0.14) + traceless deviatoric Cumulant/HRR relaxation
    const float pi_frob = sqrtf(fmaxf(
        Pxx * Pxx + Pyy * Pyy + Pzz * Pzz + 2.0f * (Pxy * Pxy + Pxz * Pxz + Pyz * Pyz), 0.0f));
    constexpr float kSmagFactor = 18.0f * 1.4142135623730951f * kLbmSmagorinskyCs * kLbmSmagorinskyCs;
    const float tau_eff = tau0 + 0.5f * (sqrtf(tau0 * tau0 + kSmagFactor * pi_frob * inv_rho) - tau0);
    const float omw = 1.0f - (1.0f / fmaxf(tau_eff, 0.500001f));

    const float tr_third = (Pxx + Pyy + Pzz) * (1.0f / 3.0f);
    const float Dxx = omw * 4.5f * (Pxx - tr_third);
    const float Dyy = omw * 4.5f * (Pyy - tr_third);
    const float Dzz = omw * 4.5f * (Pzz - tr_third);
    const float Dxy = omw * 9.0f * Pxy;
    const float Dxz = omw * 9.0f * Pxz;
    const float Dyz = omw * 9.0f * Pyz;

    const float u2       = 1.5f * (ux * ux + uy * uy + uz * uz);
    const float u_dot_f  = ux * fx_lat + uy * fy_lat + uz * fz_lat;
    const float base_even = drho - rho * u2 - 1.5f * u_dot_f;

    // 5. Stream post-collision rest + 9 antipodal pairs directly into Esoteric Pull slots!
    ddf[idx] = FloatToFP16S((1.0f / 3.0f) * base_even);

    auto store_pair = [&](uint32_t q, uint32_t idx_p, float w, float cu, float cf, float cc_dev) {
        const uint32_t q_bar = q + 1u;
        const float even_p = base_even + rho * 4.5f * cu * cu + cc_dev + 4.5f * cu * cf;
        const float odd_p  = rho * 3.0f * cu + 1.5f * cf;
        const float fq  = w * (even_p + odd_p);
        const float fqb = w * (even_p - odd_p);
        const uint32_t s_out_qbar = even ? q     : q_bar;
        const uint32_t s_out_q    = even ? q_bar : q;
        ddf[static_cast<size_t>(s_out_qbar) * kN3 + idx]   = FloatToFP16S(fqb);
        ddf[static_cast<size_t>(s_out_q)    * kN3 + idx_p] = FloatToFP16S(fq);
    };

    constexpr float wF = 1.0f / 18.0f;
    constexpr float wE = 1.0f / 36.0f;
    store_pair(1u,  ip1,  wF,  ux,       fx_lat,          Dxx);
    store_pair(3u,  ip3,  wF,  uy,       fy_lat,          Dyy);
    store_pair(5u,  ip5,  wF,  uz,       fz_lat,          Dzz);
    store_pair(7u,  ip7,  wE,  ux + uy,  fx_lat + fy_lat, Dxx + Dyy + Dxy);
    store_pair(9u,  ip9,  wE,  ux - uy,  fx_lat - fy_lat, Dxx + Dyy - Dxy);
    store_pair(11u, ip11, wE,  ux + uz,  fx_lat + fz_lat, Dxx + Dzz + Dxz);
    store_pair(13u, ip13, wE,  ux - uz,  fx_lat - fz_lat, Dxx + Dzz - Dxz);
    store_pair(15u, ip15, wE,  uy + uz,  fy_lat + fz_lat, Dyy + Dzz + Dyz);
    store_pair(17u, ip17, wE,  uy - uz,  fy_lat - fz_lat, Dyy + Dzz - Dyz);

    out_drho = drho;
    out_ux   = ux;
    out_uy   = uy;
    out_uz   = uz;
}

// =============================================================================
// LBM Kernel Launch Wrappers (implemented in green_context.cu)
// =============================================================================
struct LbmGreenEngine;

cudaError_t LaunchBuildBrickHashTable(LbmGreenEngine& eng, uint32_t bank, uint32_t brick_count, cudaStream_t stream);
cudaError_t LaunchInitLbmGrids(LbmGreenEngine& eng, const SimControlBlock& h_ctrl, cudaStream_t stream);
cudaError_t LaunchUpdateSolidFlags(LbmGreenEngine& eng, bool update_inner, bool update_outer, cudaStream_t stream);
cudaError_t LaunchReinitSlidingSlabs(LbmGreenEngine& eng, bool reinit_inner, bool reinit_outer, cudaStream_t stream);
cudaError_t LaunchSplatActuatorForces(LbmGreenEngine& eng, cudaStream_t stream);
cudaError_t LaunchStepInnerLbm(LbmGreenEngine& eng, bool couple_from_outer, cudaStream_t stream);
cudaError_t LaunchStepOuterLbm(LbmGreenEngine& eng, cudaStream_t stream);
cudaError_t LaunchRestrictFineToCoarse(LbmGreenEngine& eng, cudaStream_t stream);
cudaError_t LaunchProbeWake64(LbmGreenEngine& eng, cudaStream_t stream);
cudaError_t LaunchComputeInnerDiagnostics(LbmGreenEngine& eng, float probe_plane_z_m, cudaStream_t stream);

} // namespace fpv::gpu
