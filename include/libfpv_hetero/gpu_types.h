// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// Canonical GPU CFD (LBM), 2,048-byte SdfMaterialBrick, 5.8 GHz ITU-R P.2040-3 RF,
// and 64-station wake probe contracts shared across CPU C++20 and Blackwell CUDA sm_120.
#pragma once

#include "libfpv_hetero/types.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#endif

namespace fpv::gpu {

// =============================================================================
// Verified RTX 5070 Blackwell (sm_120) VRAM & Grid Architecture Constants
// (Bandwidth-governed; NO artificial 1 GB VRAM cap; 256^3 NEVER stepped at 1000 Hz)
// =============================================================================
inline constexpr uint32_t kMinSmGreenPartition      = 8u;     // Verified sm_120 minSmPartitionSize = 8
inline constexpr uint32_t kInnerGridDim             = 64u;
inline constexpr uint32_t kInnerGridHz              = 4000u;
inline constexpr float    kInnerDxMeters            = 0.05f;  // 3.2 m^3 co-moving box, c_lat = 200 m/s
inline constexpr float    kInnerDtSeconds           = 0.00025f;
inline constexpr uint64_t kInnerArenaMiB            = 12ULL;  // 100% pinned inside 30 MiB persisting L2

inline constexpr uint32_t kOuterBalancedDim         = 128u;
inline constexpr uint32_t kOuterBalancedHz          = 500u;   // 81.8 GB/s GDDR7 (12.2% of 672 GB/s)
inline constexpr float    kOuterBalancedDxMeters    = 0.25f;  // 32.0 m^3 canyon box
inline constexpr float    kOuterBalancedDtSeconds   = 0.002f;
inline constexpr uint64_t kOuterBalancedArenaMiB    = 78ULL;

inline constexpr uint32_t kOuterHighDomainDim       = 256u;
inline constexpr uint32_t kOuterHighDomainHz        = 125u;   // 161.5 GB/s GDDR7 (24.0% of 672 GB/s)
inline constexpr float    kOuterHighDomainDxMeters  = 0.35f;  // 89.6 m^3 canyon box
inline constexpr float    kOuterHighDomainDtSeconds = 0.008f;
inline constexpr uint64_t kOuterHighDomainArenaMiB  = 616ULL;

inline constexpr uint64_t kSdfWindowTotalMiB        = 64ULL;  // 2 x 32 MiB double-buffered banks
inline constexpr uint32_t kSdfBricksPerBank         = 16384u; // 32 MiB / 2,048 B
inline constexpr uint64_t kRfStateArenaMiB          = 12ULL;  // 33-ray state + 512x512 RGBA16F link map
inline constexpr uint64_t kGraphScratchArenaMiB     = 6ULL;   // SimControlBlock + splat + 64-station probe
inline constexpr uint64_t kTotalVramBalancedMiB     = 172ULL; // 12 + 78 + 64 + 12 + 6
inline constexpr uint64_t kTotalVramHighDomainMiB   = 710ULL; // 12 + 616 + 64 + 12 + 6
inline constexpr uint32_t kRfRayCount               = 33u;
inline constexpr uint32_t kRfLinkMapDim             = 512u;

enum class OuterGridTier : uint8_t {
    Balanced128   = 0, // 128^3 @ 500 Hz, 172 MiB total VRAM, 81.8 GB/s GDDR7
    HighDomain256 = 1  // 256^3 @ 125 Hz, 710 MiB total VRAM, 161.5 GB/s GDDR7
};

// ITU-R P.2040-3 Material IDs (Table 3, 5.800 GHz complex permittivity)
enum class ItuMaterialId : uint8_t {
    Air             = 0,
    Concrete        = 1,
    Brick           = 2,
    Plasterboard    = 3,
    WoodFoliage     = 4,
    Glass           = 5,
    Metal           = 6,
    MediumDryGround = 7,
    WetGround       = 8
};

// =============================================================================
// Portable IEEE 754 Binary16 (FP16) & Lehmann FP16S Bit Conversions
// Identical bit representation across pure C++20 host compilers and CUDA sm_120.
// =============================================================================
FPV_HD inline uint16_t FloatToHalfBits(float value) noexcept {
#if defined(__CUDA_ARCH__)
    return __half_as_ushort(__float2half_rn(value));
#else
    uint32_t bits = 0u;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;

    if (abs_bits >= 0x7F800000u) {
        // Inf or NaN
        const uint32_t nan_mant = (abs_bits > 0x7F800000u) ? (0x0200u | ((abs_bits >> 13) & 0x01FFu)) : 0u;
        return static_cast<uint16_t>(sign | 0x7C00u | nan_mant);
    }
    if (abs_bits > 0x477FEFFFu) {
        // Overflow to +/- Inf
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_bits < 0x38800000u) {
        // Subnormal or underflow to zero
        if (abs_bits < 0x33000000u) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t exp = abs_bits >> 23;
        const uint32_t mant = (abs_bits & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 126u - exp;
        const uint32_t half_mant = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1u);
        const uint32_t round_up = (rem > halfway || (rem == halfway && (half_mant & 1u))) ? 1u : 0u;
        return static_cast<uint16_t>(sign | (half_mant + round_up));
    }

    // Normal binary16 with round-to-nearest-even
    const uint32_t shifted = abs_bits - 0x38000000u;
    const uint32_t lsb = (shifted >> 13) & 1u;
    const uint32_t rounded = shifted + 0x00000FFFu + lsb;
    return static_cast<uint16_t>(sign | (rounded >> 13));
#endif
}

FPV_HD inline float HalfBitsToFloat(uint16_t h) noexcept {
#if defined(__CUDA_ARCH__)
    return __half2float(__ushort_as_half(h));
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0u;

    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float result = 0.0f;
    std::memcpy(&result, &out, sizeof(result));
    return result;
#endif
}

// Lehmann FP16S shifted DDF encoding (bias +15 -> subnormal resolution ~1.82e-12)
FPV_HD inline uint16_t FloatToFP16SBits(float shifted_ddf) noexcept {
    return FloatToHalfBits(shifted_ddf * 32768.0f);
}

FPV_HD inline float FP16SBitsToFloat(uint16_t fp16s_bits) noexcept {
    return HalfBitsToFloat(fp16s_bits) * 3.0517578125e-5f;
}

// =============================================================================
// 3D Morton Code & Brick Voxel Indexing (Matches OpenVDB/NanoVDB Mask<3>)
// =============================================================================
FPV_HD constexpr uint32_t Part1By2_10bit(uint32_t n) noexcept {
    n &= 0x000003FFu;
    n = (n | (n << 16)) & 0x030000FFu;
    n = (n | (n << 8))  & 0x0300F00Fu;
    n = (n | (n << 4))  & 0x030C30C3u;
    n = (n | (n << 2))  & 0x09249249u;
    return n;
}

// 30-bit Morton code of signed world brick coordinates (wrapped modulo 1024 per axis).
FPV_HD constexpr uint32_t MortonEncodeBrickCoord(int32_t bx, int32_t by, int32_t bz) noexcept {
    const uint32_t ux = static_cast<uint32_t>(bx) & 0x3FFu;
    const uint32_t uy = static_cast<uint32_t>(by) & 0x3FFu;
    const uint32_t uz = static_cast<uint32_t>(bz) & 0x3FFu;
    return Part1By2_10bit(ux) | (Part1By2_10bit(uy) << 1) | (Part1By2_10bit(uz) << 2);
}

// Fast 32-bit avalanche hash for open-addressing GPU brick hash table lookup.
FPV_HD constexpr uint32_t HashBrickCoord(int32_t bx, int32_t by, int32_t bz) noexcept {
    uint32_t h = static_cast<uint32_t>(bx) * 73856093u
               ^ static_cast<uint32_t>(by) * 19349663u
               ^ static_cast<uint32_t>(bz) * 83492791u;
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    h *= 0x846CA68Bu;
    h ^= h >> 16;
    return h;
}

// Matches nanovdb::LeafNode::CoordToOffset: ((x & 7) << 6) | ((y & 7) << 3) | (z & 7)
FPV_HD constexpr uint32_t SdfBrickVoxelOffset(int x, int y, int z) noexcept {
    return ((static_cast<uint32_t>(x) & 7u) << 6)
         | ((static_cast<uint32_t>(y) & 7u) << 3)
         | (static_cast<uint32_t>(z) & 7u);
}

// =============================================================================
// 2,048-Byte Sparse 8^3 SDF + ITU-R P.2040-3 Material Brick (alignas(256))
// =============================================================================
struct alignas(256) SdfMaterialBrick {
    Vec3i    world_brick_coord; //   12 B: Quantized 8-voxel world brick origin
    uint32_t morton_key;        //    4 B: 30-bit Morton key for spatial ordering / hashing
    uint64_t solid_mask[8];     //   64 B: 512-bit solid occupancy mask (exact nanovdb::Mask<3> layout)
    uint16_t sdf_dist[512];     // 1024 B: IEEE 754 binary16 signed distance [m] (bit-identical to __half[512])
    uint8_t  itu_mat_id[512];   //  512 B: ITU-R P.2040-3 material enum (0=air, 1..8=materials)
    uint8_t  pad[432];          //  432 B: Pad to exact 2,048 bytes for coalesced PCIe 5.0 DMA
};

static_assert(sizeof(SdfMaterialBrick) == 2048, "SdfMaterialBrick must be exactly 2,048 bytes");
static_assert(alignof(SdfMaterialBrick) == 256, "SdfMaterialBrick must be 256-byte aligned");
static_assert(offsetof(SdfMaterialBrick, solid_mask) == 16, "solid_mask offset must be 16");
static_assert(offsetof(SdfMaterialBrick, sdf_dist) == 80, "sdf_dist offset must be 80");
static_assert(offsetof(SdfMaterialBrick, itu_mat_id) == 1104, "itu_mat_id offset must be 1104");
static_assert(std::is_trivially_copyable_v<SdfMaterialBrick> && std::is_standard_layout_v<SdfMaterialBrick>);

FPV_HD inline bool SdfBrickIsSolid(const SdfMaterialBrick& b, int x, int y, int z) noexcept {
    const uint32_t off = SdfBrickVoxelOffset(x, y, z);
    return ((b.solid_mask[off >> 6] >> (off & 63u)) & 1ULL) != 0ULL;
}

FPV_HD inline void SdfBrickSetSolid(SdfMaterialBrick& b, int x, int y, int z, bool solid) noexcept {
    const uint32_t off = SdfBrickVoxelOffset(x, y, z);
    const uint64_t bit = 1ULL << (off & 63u);
    if (solid) {
        b.solid_mask[off >> 6] |= bit;
    } else {
        b.solid_mask[off >> 6] &= ~bit;
    }
}

FPV_HD inline float SdfBrickGetDist(const SdfMaterialBrick& b, int x, int y, int z) noexcept {
    return HalfBitsToFloat(b.sdf_dist[SdfBrickVoxelOffset(x, y, z)]);
}

FPV_HD inline void SdfBrickSetDist(SdfMaterialBrick& b, int x, int y, int z, float dist_m) noexcept {
    b.sdf_dist[SdfBrickVoxelOffset(x, y, z)] = FloatToHalfBits(dist_m);
}

// 16-byte GPU-coalesced (single 128-bit ld.global.v4) open-addressing brick hash slot.
inline constexpr uint32_t kInvalidBrickIndex = 0xFFFFFFFFu;

struct alignas(16) SdfBrickHashSlot {
    int32_t  bx;
    int32_t  by;
    int32_t  bz;
    uint32_t brick_index; // kInvalidBrickIndex when empty
};

static_assert(sizeof(SdfBrickHashSlot) == 16, "SdfBrickHashSlot must be 16 bytes");
static_assert(std::is_trivially_copyable_v<SdfBrickHashSlot> && std::is_standard_layout_v<SdfBrickHashSlot>);

// =============================================================================
// Device-Resident Simulation Control Block (Copied per CUDA Graph Launch)
// =============================================================================
struct alignas(64) SimControlBlock {
    Vec3i    inner_origin;          // Quantized world-cell origin of 64^3 inner grid
    Vec3i    inner_delta;           // {-1, 0, +1} sliding-torus shift this step
    Vec3i    outer_origin;          // Quantized world-cell origin of 128^3 / 256^3 outer grid
    Vec3i    outer_delta;           // {-1, 0, +1} sliding-torus shift this step
    Vec3f    ambient_wind;          // Host game ambient wind velocity [m/s]
    uint32_t active_brick_bank;     // 0 or 1 inside 64 MiB double-buffered SDF window
    uint32_t brick_upload_count;    // Dirty bricks uploaded this step (0..16384)
    uint32_t timestep_parity;       // Inner Esoteric-Pull odd/even parity bit (0 or 1)
    uint32_t outer_timestep_parity; // Outer Esoteric-Pull odd/even parity bit (0 or 1)
    uint32_t step_outer_this_tick;  // 1 when outer grid advances on this launch, else 0
    uint32_t outer_grid_tier;       // static_cast<uint32_t>(OuterGridTier)
    uint32_t brick_hash_capacity;   // Power-of-2 capacity of GPU SdfBrickHashSlot table
    float    dx_inner_m;            // 0.05f
    float    dt_inner_s;            // 0.00025f (4,000 Hz)
    float    dx_outer_m;            // 0.25f (Balanced128) or 0.35f (HighDomain256)
    float    dt_outer_s;            // 0.002f (500 Hz) or 0.008f (125 Hz)
    float    rho_air;               // Ambient air density [kg/m^3]
    float    nu_air;                // Kinematic viscosity [m^2/s]
    float    brick_voxel_size_m;    // Voxel spacing of SdfMaterialBrick (e.g., 0.125f -> 1m brick)
    Vec3f    drone_pos_world;       // Drone world CoM [m]
    Vec3f    pilot_pos_world;       // Pilot / VRX ground station position [m]
    Vec3f    drone_ant_dir_world;   // VTX antenna boresight unit vector
    Vec3f    pilot_ant_dir_world;   // VRX antenna boresight unit vector
    float    tx_power_dbm;          // VTX output power [dBm] (e.g., 24.0 dBm = 250 mW)
    float    carrier_freq_ghz;      // 5.800f
    float    tx_axial_ratio_db;     // VTX circular polarization axial ratio [dB]
    float    rx_axial_ratio_db;     // VRX circular polarization axial ratio [dB]
    uint64_t sim_step_index;        // Monotonic GPU step counter
    uint32_t run_rf_this_tick;      // 1 to execute 33-ray 5.8 GHz multipath RF pass
    uint32_t reserved[5];
};

static_assert(sizeof(SimControlBlock) % 64 == 0, "SimControlBlock must be cache-line multiple");
static_assert(std::is_trivially_copyable_v<SimControlBlock> && std::is_standard_layout_v<SimControlBlock>);

// =============================================================================
// 5.8 GHz ITU-R P.2040-3 Volumetric Multipath RF Link Output State
// =============================================================================
struct alignas(64) RfChannelState {
    uint64_t update_seq;
    uint64_t sim_time_ns;
    float    sinr_db;             // Post-fading 5.8 GHz SINR [dB]
    float    rssi_dbm;            // Coherent received power [dBm]
    float    fspl_db;             // Free-space path loss [dB]
    float    knife_edge_loss_db;  // Fresnel-Kirchhoff single knife-edge diffraction loss [dB]
    float    penetration_loss_db; // Interior SDF attenuation loss [dB]
    float    delay_spread_ns;     // RMS multipath delay spread tau_rms [ns]
    float    ghost_delay_us;      // Dominant multipath echo excess delay [us]
    float    ghost_gain;          // Relative amplitude of dominant multipath echo [0..1]
    float    link_quality_0_1;    // Normalized RF link quality [0..1]
    float    chord_distance_m;    // Direct pilot-to-drone range D [m]
    uint32_t los_blocked;         // 0 = clear LOS, 1 = obstructed
    uint32_t active_rays;         // Number of rays traced (default 33)
    uint32_t link_mode;           // 0 = Analog NTSC/PAL, 1 = HDZero Progressive Slice
    uint32_t reserved;
};

static_assert(sizeof(RfChannelState) % 64 == 0, "RfChannelState must be cache-line multiple");
static_assert(std::is_trivially_copyable_v<RfChannelState> && std::is_standard_layout_v<RfChannelState>);

// =============================================================================
// Actuator-Line Force Splat (CPU -> GPU) & 64-Station Wake Probe (GPU -> CPU)
// =============================================================================
struct alignas(64) RotorActuatorSplat64 {
    uint64_t step_index;
    uint64_t sim_time_ns;
    Vec3f    pos_world[kWakeProbeStations];      // 4 rotors x 16 blade/disk stations [m]
    Vec3f    force_world_n[kWakeProbeStations];  // Aerodynamic reaction force applied TO fluid [N]
    float    kernel_radius_m[kWakeProbeStations];// Gaussian splat radius [m]
    uint32_t active_count;                       // Number of valid entries (0..64)
    uint32_t reserved[3];
};

struct alignas(64) RotorWakeProbe64 {
    uint64_t step_index;
    uint64_t sim_time_ns;
    Vec3f    probe_pos_world[kWakeProbeStations];     // Query positions in world space [m]
    Vec3f    wake_vel_world_mps[kWakeProbeStations];  // Trilinearly interpolated LBM velocity [m/s]
    float    wake_density_kgm3[kWakeProbeStations];   // Local fluid density rho [kg/m^3]
    float    pressure_delta_pa[kWakeProbeStations];   // Local delta_p = c_s^2 * delta_rho [Pa]
    float    max_lattice_mach;                        // Subsonic stability diagnostic (<= 0.40)
    uint32_t valid_mask_lo;                           // Bits 0..31 valid inside active LBM domain
    uint32_t valid_mask_hi;                           // Bits 32..63 valid inside active LBM domain
    uint32_t reserved;
};

static_assert(std::is_trivially_copyable_v<RotorActuatorSplat64> && std::is_standard_layout_v<RotorActuatorSplat64>);
static_assert(std::is_trivially_copyable_v<RotorWakeProbe64> && std::is_standard_layout_v<RotorWakeProbe64>);

} // namespace fpv::gpu
