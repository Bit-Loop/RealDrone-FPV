// SPDX-License-Identifier: GPL-3.0-or-later
// Pure C++20 host facade for the Blackwell (sm_120) 8-SM Green Context LBM CFD
// & 5.8 GHz ITU-R P.2040-3 Multipath RF Engine.
// Intentionally leaks ZERO CUDA headers (<cuda_runtime.h>/<cuda_fp16.h>) so
// pure-C++20 callers (Core 15 daemon, standalone testbed) compile cleanly.
#pragma once

#include "libfpv_hetero/gpu_types.h"
#include "libfpv_hetero/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace fpv::gpu {

struct GpuCfdConfig {
    int           device_id          = 0;
    OuterGridTier outer_tier         = OuterGridTier::Balanced128;
    Vec3f         initial_drone_pos  = {0.0f, 0.0f, 1.5f};
    Vec3f         initial_pilot_pos  = {0.0f, -15.0f, 1.6f};
    Vec3f         ambient_wind_mps   = {0.0f, 0.0f, 0.0f};
    float         brick_voxel_size_m = 0.125f; // 8^3 brick = 1.0 m^3 (configurable)
    float         rho_air            = kAirDensitySeaLevel;
    float         nu_air             = kAirKinViscosity;
    float         tx_power_dbm       = 24.0f;  // 250 mW 5.8 GHz VTX
    float         carrier_freq_ghz   = 5.800f;
    float         tx_axial_ratio_db  = 1.5f;   // Typical RHCP lollipop
    float         rx_axial_ratio_db  = 1.5f;   // Typical RHCP goggle antenna
    bool          enable_outer_grid  = true;
    bool          enable_rf_solver   = true;
    bool          update_rf_link_map = false;
};

struct GpuHardwareInfo {
    char          device_name[256]{};
    int           compute_major           = 0;
    int           compute_minor           = 0;
    uint32_t      total_device_sms        = 0u;
    uint32_t      green_ctx_sms           = 0u;
    uint32_t      host_game_sms_remaining = 0u;
    uint32_t      min_sm_partition_size   = 0u;
    uint32_t      sm_alignment            = 0u;
    bool          owns_green_ctx          = false;
    bool          l2_pinning_active       = false;
    size_t        l2_cache_bytes          = 0u;
    size_t        l2_persisting_max_bytes = 0u;
    size_t        l2_persisting_set_bytes = 0u;
    size_t        static_vram_arena_bytes = 0u;
    OuterGridTier outer_tier              = OuterGridTier::Balanced128;
};

struct GpuStepDiagnostics {
    uint32_t nan_count           = 0u;
    uint32_t solid_cell_count    = 0u;
    uint32_t fluid_cell_count    = 0u;
    float    max_lattice_mach    = 0.0f;
    float    max_speed_mps       = 0.0f;
    float    max_delta_rho       = 0.0f;
    float    min_delta_rho       = 0.0f;
    float    mean_delta_rho      = 0.0f;
    float    probe_plane_mean_pa = 0.0f;
    float    probe_plane_max_pa  = 0.0f;
    uint32_t probe_plane_samples = 0u;
    float    last_inner_step_us  = 0.0f;
    float    last_outer_step_us  = 0.0f;
};

class GpuCfdEngine {
public:
    GpuCfdEngine();
    ~GpuCfdEngine();

    GpuCfdEngine(const GpuCfdEngine&) = delete;
    GpuCfdEngine& operator=(const GpuCfdEngine&) = delete;
    GpuCfdEngine(GpuCfdEngine&&) noexcept;
    GpuCfdEngine& operator=(GpuCfdEngine&&) noexcept;

    bool initialize(const GpuCfdConfig& cfg);
    void shutdown();
    bool isInitialized() const noexcept;

    GpuHardwareInfo hardwareInfo() const noexcept;
    std::string     lastError() const;

    // Uploads an active bank of SdfMaterialBricks (flips double-buffered bank & rebuilds GPU hash/flags).
    bool uploadSdfBricks(const SdfMaterialBrick* bricks, uint32_t brick_count, bool sync_now = true);

    // Advances one 4,000 Hz inner LBM step via CUDA Graph LaunchStepWithBrickStream.
    // Automatically steps the outer canyon grid at 500 Hz (Balanced128) or 125 Hz (HighDomain256)
    // and runs the 33-ray 5.8 GHz multipath RF solver when due.
    bool stepInner4kHz(
        const Vec3f&                drone_pos_world,
        const Vec3f&                pilot_pos_world,
        const Vec3f&                ambient_wind_mps,
        const RotorActuatorSplat64* splat_opt,
        const Vec3f                 probe_positions_world[kWakeProbeStations],
        RotorWakeProbe64*           out_probe_opt,
        RfChannelState*             out_rf_opt = nullptr,
        const SdfMaterialBrick*     dirty_bricks_opt = nullptr,
        uint32_t                    dirty_brick_count = 0u,
        bool                        sync_outputs = true);

    // Explicitly executes one outer canyon LBM step on the Green Context stream (for benchmarks/tests).
    bool stepOuterOnce(float* out_elapsed_us = nullptr);

    // Sets world-space VTX (drone) and VRX (pilot) dipole/cloverleaf antenna axis unit vectors
    // for the 5.8 GHz toroidal elevation pattern (default {0, 0, 1} vertical mast).
    void setAntennaDirections(
        const Vec3f& drone_ant_dir_world,
        const Vec3f& pilot_ant_dir_world) noexcept;

    // Explicitly evaluates the 33-ray 5.8 GHz multipath RF solver (and optional 512x512 RGBA16F map).
    bool solveRf58GHz(
        const Vec3f&    drone_pos_world,
        const Vec3f&    pilot_pos_world,
        RfChannelState& out_rf,
        bool            update_link_map_512 = false);

    // Reads back the 512x512 RGBA16F shared RF link map (packed uint64_t per pixel, 2.0 MiB total).
    bool readRfLinkMap512(uint64_t* dst_rgba16f_512x512) const;

    // Computes inner grid stability diagnostics (NaN count, max lattice Mach, horizontal plane pressure).
    bool computeDiagnostics(float probe_plane_z_m, GpuStepDiagnostics& out_diag);

    // Reinitializes inner & outer LBM flow fields around a new drone position (e.g., F9 rewind / respawn).
    bool resetFlowField(const Vec3f& drone_pos_world, const Vec3f& ambient_wind_mps);

    uint64_t stepCount() const noexcept;
    Vec3i    innerOrigin() const noexcept;
    Vec3i    outerOrigin() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace fpv::gpu
