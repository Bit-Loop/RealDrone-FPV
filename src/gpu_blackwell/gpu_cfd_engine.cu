// SPDX-License-Identifier: GPL-3.0-or-later
// Implementation of the pure-C++20 GpuCfdEngine facade over Blackwell sm_120
// 8-SM Green Context, L2-pinned Esoteric-Pull LBM, and 5.8 GHz Multipath RF.

#include "gpu_cfd_engine.h"
#include "green_context.h"
#include "rf_multipath_58ghz.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

namespace fpv::gpu {

namespace {

inline Vec3i ComputeQuantizedOrigin(const Vec3f& center_world, float dx_m, uint32_t dim) noexcept {
    const int half = static_cast<int>(dim / 2u);
    return Vec3i{
        static_cast<int32_t>(std::floor(center_world.x / dx_m)) - half,
        static_cast<int32_t>(std::floor(center_world.y / dx_m)) - half,
        static_cast<int32_t>(std::floor(center_world.z / dx_m)) - half
    };
}

inline int32_t ClampShift(int32_t delta, int32_t max_abs) noexcept {
    return std::max(-max_abs, std::min(max_abs, delta));
}

inline Vec3f SafeUnitAxis(const Vec3f& v) noexcept {
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
        return Vec3f{0.0f, 0.0f, 1.0f};
    }
    const float len_sq = v.x * v.x + v.y * v.y + v.z * v.z;
    if (len_sq <= 1e-12f) {
        return Vec3f{0.0f, 0.0f, 1.0f};
    }
    const float inv = 1.0f / std::sqrt(len_sq);
    return Vec3f{v.x * inv, v.y * inv, v.z * inv};
}

} // namespace

struct GpuCfdEngine::Impl {
    GpuCfdConfig          cfg{};
    LbmGreenEngine        eng{};
    bool                  initialized     = false;
    std::string           last_error;

    // Pinned host staging buffers (owned by Impl)
    SimControlBlock*      h_ctrl          = nullptr;
    SdfMaterialBrick*     h_bricks        = nullptr;
    uint32_t              h_bricks_cap    = 0u;
    RotorActuatorSplat64* h_splat         = nullptr;
    RotorWakeProbe64*     h_probe         = nullptr;
    RfChannelState*       h_rf            = nullptr;
    LbmDiagnostics*       h_diag          = nullptr;

    // Timing & synchronization events (cudaEventDisableTiming for sync, timed pair for profiling)
    cudaEvent_t           ev_step_done    = nullptr;
    cudaEvent_t           ev_prof_start   = nullptr;
    cudaEvent_t           ev_prof_stop    = nullptr;
    bool                  step_in_flight  = false;

    uint32_t              active_bank            = 0u;
    uint32_t              bank_brick_cnt[2]{0u, 0u};
    bool                  outer_solid_bits_dirty = false;
    uint32_t              inner_parity           = 0u;
    uint32_t              outer_parity           = 0u;
    uint64_t              step_count      = 0ULL;
    float                 last_inner_us   = 0.0f;
    float                 last_outer_us   = 0.0f;
    Vec3f                 drone_ant_dir   = Vec3f{0.0f, 0.0f, 1.0f};
    Vec3f                 pilot_ant_dir   = Vec3f{0.0f, 0.0f, 1.0f};

    cudaDeviceProp        dev_prop{};

    bool setCudaError(const char* where, cudaError_t err) {
        if (err == cudaSuccess) return true;
        last_error = std::string(where) + ": " + cudaGetErrorString(err);
        return false;
    }

    void waitPendingStep() {
        if (step_in_flight && ev_step_done) {
            cudaEventSynchronize(ev_step_done);
            step_in_flight = false;
        }
    }

    void cleanup() {
        waitPendingStep();
        if (initialized) {
            DestroyBlackwellLbmGreenEngine(eng);
            initialized = false;
        }
        if (ev_step_done)  { cudaEventDestroy(ev_step_done);  ev_step_done  = nullptr; }
        if (ev_prof_start) { cudaEventDestroy(ev_prof_start); ev_prof_start = nullptr; }
        if (ev_prof_stop)  { cudaEventDestroy(ev_prof_stop);  ev_prof_stop  = nullptr; }

        if (h_ctrl)   { cudaFreeHost(h_ctrl);   h_ctrl   = nullptr; }
        if (h_bricks) { cudaFreeHost(h_bricks); h_bricks = nullptr; }
        if (h_splat)  { cudaFreeHost(h_splat);  h_splat  = nullptr; }
        if (h_probe)  { cudaFreeHost(h_probe);  h_probe  = nullptr; }
        if (h_rf)     { cudaFreeHost(h_rf);     h_rf     = nullptr; }
        if (h_diag)   { cudaFreeHost(h_diag);   h_diag   = nullptr; }
        h_bricks_cap = 0u;
    }

    ~Impl() {
        cleanup();
    }
};

GpuCfdEngine::GpuCfdEngine() : impl_(std::make_unique<Impl>()) {}
GpuCfdEngine::~GpuCfdEngine() = default;
GpuCfdEngine::GpuCfdEngine(GpuCfdEngine&&) noexcept = default;
GpuCfdEngine& GpuCfdEngine::operator=(GpuCfdEngine&&) noexcept = default;

bool GpuCfdEngine::initialize(const GpuCfdConfig& cfg) {
    impl_->cleanup();
    impl_->cfg = cfg;
    impl_->last_error.clear();

    int dev_count = 0;
    if (!impl_->setCudaError("cudaGetDeviceCount", cudaGetDeviceCount(&dev_count)) || dev_count <= 0) {
        if (impl_->last_error.empty()) impl_->last_error = "No CUDA-capable GPU detected";
        return false;
    }
    if (cfg.device_id < 0 || cfg.device_id >= dev_count) {
        impl_->last_error = "Invalid CUDA device_id";
        return false;
    }
    if (!impl_->setCudaError("cudaSetDevice", cudaSetDevice(cfg.device_id))) return false;
    if (!impl_->setCudaError("cudaGetDeviceProperties", cudaGetDeviceProperties(&impl_->dev_prop, cfg.device_id))) return false;

    // Allocate pinned host staging buffers
    if (!impl_->setCudaError("cudaHostAlloc(ctrl)",  cudaHostAlloc(&impl_->h_ctrl,  sizeof(SimControlBlock),      cudaHostAllocDefault)) ||
        !impl_->setCudaError("cudaHostAlloc(splat)", cudaHostAlloc(&impl_->h_splat, sizeof(RotorActuatorSplat64), cudaHostAllocDefault)) ||
        !impl_->setCudaError("cudaHostAlloc(probe)", cudaHostAlloc(&impl_->h_probe, sizeof(RotorWakeProbe64),     cudaHostAllocDefault)) ||
        !impl_->setCudaError("cudaHostAlloc(rf)",    cudaHostAlloc(&impl_->h_rf,    sizeof(RfChannelState),       cudaHostAllocDefault)) ||
        !impl_->setCudaError("cudaHostAlloc(diag)",  cudaHostAlloc(&impl_->h_diag,  sizeof(LbmDiagnostics),       cudaHostAllocDefault))) {
        impl_->cleanup();
        return false;
    }

    // Allocate 32 MiB pinned staging for up to 16,384 SdfMaterialBricks (graceful fallback to 4 MiB on small-RAM hosts)
    impl_->h_bricks_cap = kSdfBricksPerBank;
    if (cudaHostAlloc(&impl_->h_bricks, static_cast<size_t>(impl_->h_bricks_cap) * sizeof(SdfMaterialBrick),
                      cudaHostAllocDefault) != cudaSuccess) {
        impl_->h_bricks_cap = 2048u;
        if (!impl_->setCudaError("cudaHostAlloc(bricks)",
                                 cudaHostAlloc(&impl_->h_bricks,
                                               static_cast<size_t>(impl_->h_bricks_cap) * sizeof(SdfMaterialBrick),
                                               cudaHostAllocDefault))) {
            impl_->cleanup();
            return false;
        }
    }

    *impl_->h_ctrl   = SimControlBlock{};
    *impl_->h_splat  = RotorActuatorSplat64{};
    *impl_->h_probe  = RotorWakeProbe64{};
    *impl_->h_rf     = RfChannelState{};
    *impl_->h_diag   = LbmDiagnostics{};
    *impl_->h_bricks = SdfMaterialBrick{};

    const bool is_high = (cfg.outer_tier == OuterGridTier::HighDomain256);
    const float dx_outer = is_high ? kOuterHighDomainDxMeters  : kOuterBalancedDxMeters;
    const float dt_outer = is_high ? kOuterHighDomainDtSeconds : kOuterBalancedDtSeconds;
    const uint32_t outer_dim = is_high ? kOuterHighDomainDim : kOuterBalancedDim;

    impl_->h_ctrl->inner_origin         = ComputeQuantizedOrigin(cfg.initial_drone_pos, kInnerDxMeters, kInnerGridDim);
    impl_->h_ctrl->inner_delta          = Vec3i{0, 0, 0};
    impl_->h_ctrl->outer_origin         = ComputeQuantizedOrigin(cfg.initial_drone_pos, dx_outer, outer_dim);
    impl_->h_ctrl->outer_delta          = Vec3i{0, 0, 0};
    impl_->h_ctrl->ambient_wind         = cfg.ambient_wind_mps;
    impl_->h_ctrl->active_brick_bank    = 0u;
    impl_->h_ctrl->brick_upload_count   = 0u;
    impl_->h_ctrl->timestep_parity      = 0u;
    impl_->h_ctrl->outer_timestep_parity = 0u;
    impl_->h_ctrl->step_outer_this_tick = 0u;
    impl_->h_ctrl->outer_grid_tier      = static_cast<uint32_t>(cfg.outer_tier);
    impl_->h_ctrl->brick_hash_capacity  = kBrickHashCapacity;
    impl_->h_ctrl->dx_inner_m           = kInnerDxMeters;
    impl_->h_ctrl->dt_inner_s           = kInnerDtSeconds;
    impl_->h_ctrl->dx_outer_m           = dx_outer;
    impl_->h_ctrl->dt_outer_s           = dt_outer;
    impl_->h_ctrl->rho_air              = cfg.rho_air;
    impl_->h_ctrl->nu_air               = cfg.nu_air;
    impl_->h_ctrl->brick_voxel_size_m   = cfg.brick_voxel_size_m;
    impl_->h_ctrl->drone_pos_world      = cfg.initial_drone_pos;
    impl_->h_ctrl->pilot_pos_world      = cfg.initial_pilot_pos;
    impl_->drone_ant_dir          = Vec3f{0.0f, 0.0f, 1.0f};
    impl_->pilot_ant_dir          = Vec3f{0.0f, 0.0f, 1.0f};
    impl_->h_ctrl->drone_ant_dir_world  = impl_->drone_ant_dir;
    impl_->h_ctrl->pilot_ant_dir_world  = impl_->pilot_ant_dir;
    impl_->h_ctrl->tx_power_dbm         = cfg.tx_power_dbm;
    impl_->h_ctrl->carrier_freq_ghz     = cfg.carrier_freq_ghz;
    impl_->h_ctrl->tx_axial_ratio_db    = cfg.tx_axial_ratio_db;
    impl_->h_ctrl->rx_axial_ratio_db    = cfg.rx_axial_ratio_db;
    impl_->h_ctrl->sim_step_index       = 0ULL;
    impl_->h_ctrl->run_rf_this_tick     = 0u;

    if (!impl_->setCudaError("InitBlackwellLbmGreenEngine",
                             InitBlackwellLbmGreenEngine(impl_->eng, cfg.device_id, cfg.outer_tier,
                                                         impl_->h_bricks, impl_->h_ctrl,
                                                         impl_->h_splat, impl_->h_probe,
                                                         cfg.enable_outer_grid))) {
        impl_->cleanup();
        return false;
    }

    if (!impl_->setCudaError("cudaEventCreate(sync)",  cudaEventCreateWithFlags(&impl_->ev_step_done, cudaEventDisableTiming)) ||
        !impl_->setCudaError("cudaEventCreate(start)", cudaEventCreate(&impl_->ev_prof_start)) ||
        !impl_->setCudaError("cudaEventCreate(stop)",  cudaEventCreate(&impl_->ev_prof_stop))) {
        impl_->initialized = true; // Ensure DestroyBlackwellLbmGreenEngine runs inside cleanup
        impl_->cleanup();
        return false;
    }

    impl_->initialized            = true;
    impl_->active_bank            = 0u;
    impl_->bank_brick_cnt[0]      = 0u;
    impl_->bank_brick_cnt[1]      = 0u;
    impl_->outer_solid_bits_dirty = false;
    impl_->inner_parity           = 0u;
    impl_->outer_parity           = 0u;
    impl_->step_count             = 0ULL;

    // Initialize inner & outer Esoteric-Pull grids to clean ambient equilibrium
    if (!impl_->setCudaError("LaunchInitLbmGrids", LaunchInitLbmGrids(impl_->eng, *impl_->h_ctrl, impl_->eng.sim_stream)) ||
        !impl_->setCudaError("SyncAfterInit",      SyncBlackwellLbmGreenEngine(impl_->eng))) {
        impl_->cleanup();
        return false;
    }

    return true;
}

void GpuCfdEngine::shutdown() {
    impl_->cleanup();
}

bool GpuCfdEngine::isInitialized() const noexcept {
    return impl_->initialized;
}

GpuHardwareInfo GpuCfdEngine::hardwareInfo() const noexcept {
    GpuHardwareInfo info{};
    if (!impl_->initialized) return info;
    std::snprintf(info.device_name, sizeof(info.device_name), "%s", impl_->dev_prop.name);
    info.compute_major           = impl_->dev_prop.major;
    info.compute_minor           = impl_->dev_prop.minor;
    info.total_device_sms        = impl_->eng.total_device_sms;
    info.green_ctx_sms           = impl_->eng.green_ctx_sms;
    info.host_game_sms_remaining = (impl_->eng.owns_green_ctx && impl_->eng.total_device_sms >= impl_->eng.green_ctx_sms)
                                 ? (impl_->eng.total_device_sms - impl_->eng.green_ctx_sms)
                                 : 0u;
    info.min_sm_partition_size   = impl_->eng.min_sm_partition_size;
    info.sm_alignment            = impl_->eng.sm_alignment;
    info.owns_green_ctx          = impl_->eng.owns_green_ctx;
    info.l2_pinning_active       = impl_->eng.l2_pinning_active;
    info.l2_cache_bytes          = impl_->eng.l2_cache_bytes;
    info.l2_persisting_max_bytes = impl_->eng.l2_persisting_max_bytes;
    info.l2_persisting_set_bytes = impl_->eng.l2_persisting_set_bytes;
    info.static_vram_arena_bytes = impl_->eng.arena_total_bytes;
    info.outer_tier              = impl_->eng.tier;
    return info;
}

std::string GpuCfdEngine::lastError() const {
    return impl_->last_error;
}

bool GpuCfdEngine::uploadSdfBricks(const SdfMaterialBrick* bricks, uint32_t brick_count, bool sync_now) {
    if (!impl_->initialized) {
        impl_->last_error = "GpuCfdEngine not initialized";
        return false;
    }
    impl_->waitPendingStep();

    const uint32_t next_bank = impl_->active_bank ^ 1u;
    const uint32_t count = (bricks && brick_count > 0u) ? std::min(brick_count, impl_->h_bricks_cap) : 0u;

    if (count > 0u) {
        std::memcpy(impl_->h_bricks, bricks, static_cast<size_t>(count) * sizeof(SdfMaterialBrick));
        if (!impl_->setCudaError("cudaMemcpyAsync(bricks)",
                                 cudaMemcpyAsync(impl_->eng.d_brick_window[next_bank], impl_->h_bricks,
                                                 static_cast<size_t>(count) * sizeof(SdfMaterialBrick),
                                                 cudaMemcpyHostToDevice, impl_->eng.sim_stream))) {
            return false;
        }
    }

    if (!impl_->setCudaError("LaunchBuildBrickHashTable",
                             LaunchBuildBrickHashTable(impl_->eng, next_bank, count, impl_->eng.sim_stream))) {
        return false;
    }

    impl_->active_bank = next_bank;
    impl_->bank_brick_cnt[next_bank]      = count;
    impl_->h_ctrl->active_brick_bank      = next_bank;
    impl_->h_ctrl->brick_upload_count     = 0u; // Already uploaded & hashed directly
    // Sync current Esoteric-Pull parities so newly uncovered air cells seed in exact parity!
    impl_->h_ctrl->timestep_parity        = impl_->inner_parity;
    impl_->h_ctrl->outer_timestep_parity  = impl_->outer_parity;
    impl_->h_ctrl->inner_delta            = Vec3i{0, 0, 0};
    impl_->h_ctrl->outer_delta            = Vec3i{0, 0, 0};

    if (!impl_->setCudaError("cudaMemcpyAsync(ctrl_bank)",
                             cudaMemcpyAsync(impl_->eng.d_ctrl, impl_->h_ctrl, sizeof(SimControlBlock),
                                             cudaMemcpyHostToDevice, impl_->eng.sim_stream))) {
        return false;
    }

    if (!impl_->setCudaError("LaunchUpdateSolidFlags",
                             LaunchUpdateSolidFlags(impl_->eng, /*update_inner=*/true,
                                                    /*update_outer=*/impl_->cfg.enable_outer_grid,
                                                    impl_->eng.sim_stream))) {
        return false;
    }
    impl_->outer_solid_bits_dirty = !impl_->cfg.enable_outer_grid;

    if (sync_now) {
        return impl_->setCudaError("SyncAfterBrickUpload", SyncBlackwellLbmGreenEngine(impl_->eng));
    }
    return true;
}

bool GpuCfdEngine::stepInner4kHz(
    const Vec3f&                drone_pos_world,
    const Vec3f&                pilot_pos_world,
    const Vec3f&                ambient_wind_mps,
    const RotorActuatorSplat64* splat_opt,
    const Vec3f                 probe_positions_world[kWakeProbeStations],
    RotorWakeProbe64*           out_probe_opt,
    RfChannelState*             out_rf_opt,
    const SdfMaterialBrick*     dirty_bricks_opt,
    uint32_t                    dirty_brick_count,
    bool                        sync_outputs)
{
    if (!impl_->initialized) {
        impl_->last_error = "GpuCfdEngine not initialized";
        return false;
    }

    // Ensure previous async graph finished reading h_ctrl / h_splat / h_bricks before mutating
    impl_->waitPendingStep();

    // 1. Sliding-torus origin tracking (zero-copy shift; full reinit on large teleport >= 16 cells)
    const Vec3i target_inner = ComputeQuantizedOrigin(drone_pos_world, impl_->h_ctrl->dx_inner_m, kInnerGridDim);
    const Vec3i raw_inner_delta = target_inner - impl_->h_ctrl->inner_origin;
    const int32_t max_abs_delta = std::max({std::abs(raw_inner_delta.x), std::abs(raw_inner_delta.y), std::abs(raw_inner_delta.z)});

    if (max_abs_delta >= 16) {
        // Large teleport / F9 rewind -> full clean reinitialization
        if (!resetFlowField(drone_pos_world, ambient_wind_mps)) return false;
    } else {
        const Vec3i clamped_delta{
            ClampShift(raw_inner_delta.x, 4),
            ClampShift(raw_inner_delta.y, 4),
            ClampShift(raw_inner_delta.z, 4)
        };
        impl_->h_ctrl->inner_origin = impl_->h_ctrl->inner_origin + clamped_delta;
        impl_->h_ctrl->inner_delta  = clamped_delta;
    }

    // Outer origin tracking (only applied when outer steps)
    const uint32_t outer_substeps = (impl_->eng.tier == OuterGridTier::HighDomain256)
                                  ? kOuter256Substeps : kOuter128Substeps;
    const bool step_outer = impl_->cfg.enable_outer_grid && ((impl_->step_count % outer_substeps) == 0ULL);
    const bool run_rf     = impl_->cfg.enable_rf_solver  && ((impl_->step_count % outer_substeps) == 0ULL);

    if (step_outer) {
        const Vec3i target_outer = ComputeQuantizedOrigin(drone_pos_world, impl_->h_ctrl->dx_outer_m, impl_->eng.outer_dim);
        const Vec3i raw_odelta = target_outer - impl_->h_ctrl->outer_origin;
        const Vec3i clamped_odelta{
            ClampShift(raw_odelta.x, 2),
            ClampShift(raw_odelta.y, 2),
            ClampShift(raw_odelta.z, 2)
        };
        impl_->h_ctrl->outer_origin = impl_->h_ctrl->outer_origin + clamped_odelta;
        impl_->h_ctrl->outer_delta  = clamped_odelta;
    } else {
        impl_->h_ctrl->outer_delta  = Vec3i{0, 0, 0};
    }

    // 2. Stage optional dirty SdfMaterialBricks for CUDA Graph DMA node
    uint32_t upload_cnt = 0u;
    uint32_t target_bank = impl_->active_bank;
    if (dirty_bricks_opt && dirty_brick_count > 0u) {
        upload_cnt  = std::min(dirty_brick_count, impl_->h_bricks_cap);
        target_bank = impl_->active_bank ^ 1u;
        std::memcpy(impl_->h_bricks, dirty_bricks_opt, static_cast<size_t>(upload_cnt) * sizeof(SdfMaterialBrick));
    }

    // 3. Populate pinned control block, actuator splat, and 64-station probe query positions
    impl_->h_ctrl->ambient_wind          = ambient_wind_mps;
    impl_->h_ctrl->active_brick_bank     = target_bank;
    impl_->h_ctrl->brick_upload_count    = upload_cnt;
    impl_->h_ctrl->timestep_parity       = impl_->inner_parity;
    impl_->h_ctrl->outer_timestep_parity = impl_->outer_parity;
    impl_->h_ctrl->step_outer_this_tick  = step_outer ? 1u : 0u;
    impl_->h_ctrl->run_rf_this_tick      = run_rf ? 1u : 0u;
    impl_->h_ctrl->drone_pos_world       = drone_pos_world;
    impl_->h_ctrl->pilot_pos_world       = pilot_pos_world;
    impl_->h_ctrl->drone_ant_dir_world   = impl_->drone_ant_dir;
    impl_->h_ctrl->pilot_ant_dir_world   = impl_->pilot_ant_dir;
    impl_->h_ctrl->sim_step_index        = impl_->step_count;

    if (splat_opt) {
        *impl_->h_splat = *splat_opt;
    } else {
        impl_->h_splat->active_count = 0u;
    }

    if (probe_positions_world) {
        std::memcpy(impl_->h_probe->probe_pos_world, probe_positions_world,
                    sizeof(impl_->h_probe->probe_pos_world));
    }

    // 4. Launch reusable CUDA Graph via LaunchStepWithBrickStream (updates brick DMA via cudaGraphExecMemcpyNodeSetParams)
    if (!impl_->setCudaError("LaunchStepWithBrickStream",
                             LaunchStepWithBrickStream(impl_->eng, impl_->h_bricks, upload_cnt, target_bank))) {
        return false;
    }

    if (upload_cnt > 0u) {
        impl_->active_bank = target_bank;
        impl_->bank_brick_cnt[target_bank] = upload_cnt;
        impl_->outer_solid_bits_dirty = true;
    }

    // Advance inner Esoteric-Pull parity for next tick
    impl_->inner_parity ^= 1u;

    // 5. Periodic outer canyon step (500 Hz Balanced128 / 125 Hz HighDomain256) + Fine->Coarse restriction
    //    CRITICAL: Never touch inner grid kernels here because inner_parity already advanced above!
    if (step_outer) {
        const bool outer_shifted = (impl_->h_ctrl->outer_delta.x != 0 ||
                                    impl_->h_ctrl->outer_delta.y != 0 ||
                                    impl_->h_ctrl->outer_delta.z != 0);
        if (outer_shifted) {
            // ReinitOuterSlidingSlab also refreshes d_outer_solid_bits in full
            if (!impl_->setCudaError("ReinitOuterSlidingSlab",
                                     LaunchReinitSlidingSlabs(impl_->eng, /*reinit_inner=*/false,
                                                              /*reinit_outer=*/true,
                                                              impl_->eng.sim_stream))) {
                return false;
            }
            impl_->outer_solid_bits_dirty = false;
        } else if (impl_->outer_solid_bits_dirty) {
            if (!impl_->setCudaError("UpdateOuterFlags",
                                     LaunchUpdateSolidFlags(impl_->eng, /*update_inner=*/false,
                                                            /*update_outer=*/true,
                                                            impl_->eng.sim_stream))) {
                return false;
            }
            impl_->outer_solid_bits_dirty = false;
        }
        if (!impl_->setCudaError("LaunchRestrictFineToCoarse",
                                 LaunchRestrictFineToCoarse(impl_->eng, impl_->eng.sim_stream))) {
            return false;
        }
        if (!impl_->setCudaError("LaunchStepOuterLbm",
                                 LaunchStepOuterLbm(impl_->eng, impl_->eng.sim_stream))) {
            return false;
        }
        impl_->outer_parity ^= 1u;
    }

    // 6. Periodic 33-ray 5.8 GHz ITU-R P.2040-3 multipath RF solver
    if (run_rf) {
        if (!impl_->setCudaError("LaunchSolveMultipath58GHz",
                                 LaunchSolveMultipath58GHz(impl_->eng, impl_->cfg.update_rf_link_map,
                                                           impl_->eng.sim_stream))) {
            return false;
        }
        if (out_rf_opt) {
            if (!impl_->setCudaError("cudaMemcpyAsync(rf_out)",
                                     cudaMemcpyAsync(impl_->h_rf, impl_->eng.d_rf_channel, sizeof(RfChannelState),
                                                     cudaMemcpyDeviceToHost, impl_->eng.sim_stream))) {
                return false;
            }
        }
    }

    ++impl_->step_count;

    if (!impl_->setCudaError("cudaEventRecord(step_done)",
                             cudaEventRecord(impl_->ev_step_done, impl_->eng.sim_stream))) {
        return false;
    }
    impl_->step_in_flight = true;

    if (sync_outputs) {
        impl_->waitPendingStep();
        if (out_probe_opt) *out_probe_opt = *impl_->h_probe;
        if (out_rf_opt && run_rf) *out_rf_opt = *impl_->h_rf;
    }

    return true;
}

bool GpuCfdEngine::stepOuterOnce(float* out_elapsed_us) {
    if (!impl_->initialized) {
        impl_->last_error = "GpuCfdEngine not initialized";
        return false;
    }
    impl_->waitPendingStep();

    impl_->h_ctrl->outer_timestep_parity = impl_->outer_parity;
    impl_->h_ctrl->outer_delta = Vec3i{0, 0, 0};
    if (!impl_->setCudaError("cudaMemcpyAsync(ctrl_outer)",
                             cudaMemcpyAsync(impl_->eng.d_ctrl, impl_->h_ctrl, sizeof(SimControlBlock),
                                             cudaMemcpyHostToDevice, impl_->eng.sim_stream))) {
        return false;
    }

    if (!impl_->setCudaError("cudaEventRecord(outer_start)",
                             cudaEventRecord(impl_->ev_prof_start, impl_->eng.sim_stream))) {
        return false;
    }
    if (!impl_->setCudaError("LaunchStepOuterLbm", LaunchStepOuterLbm(impl_->eng, impl_->eng.sim_stream))) {
        return false;
    }
    if (!impl_->setCudaError("cudaEventRecord(outer_stop)",
                             cudaEventRecord(impl_->ev_prof_stop, impl_->eng.sim_stream))) {
        return false;
    }
    if (!impl_->setCudaError("cudaEventSynchronize(outer)", cudaEventSynchronize(impl_->ev_prof_stop))) {
        return false;
    }

    float ms = 0.0f;
    if (!impl_->setCudaError("cudaEventElapsedTime(outer)",
                             cudaEventElapsedTime(&ms, impl_->ev_prof_start, impl_->ev_prof_stop))) {
        return false;
    }
    impl_->last_outer_us = ms * 1000.0f;
    impl_->outer_parity ^= 1u;
    if (out_elapsed_us) *out_elapsed_us = impl_->last_outer_us;
    return true;
}

void GpuCfdEngine::setAntennaDirections(
    const Vec3f& drone_ant_dir_world,
    const Vec3f& pilot_ant_dir_world) noexcept
{
    impl_->drone_ant_dir = SafeUnitAxis(drone_ant_dir_world);
    impl_->pilot_ant_dir = SafeUnitAxis(pilot_ant_dir_world);
}

bool GpuCfdEngine::solveRf58GHz(
    const Vec3f&    drone_pos_world,
    const Vec3f&    pilot_pos_world,
    RfChannelState& out_rf,
    bool            update_link_map_512)
{
    if (!impl_->initialized) {
        impl_->last_error = "GpuCfdEngine not initialized";
        return false;
    }
    impl_->waitPendingStep();

    impl_->h_ctrl->drone_pos_world     = drone_pos_world;
    impl_->h_ctrl->pilot_pos_world     = pilot_pos_world;
    impl_->h_ctrl->drone_ant_dir_world = impl_->drone_ant_dir;
    impl_->h_ctrl->pilot_ant_dir_world = impl_->pilot_ant_dir;
    impl_->h_ctrl->active_brick_bank   = impl_->active_bank;
    impl_->h_ctrl->sim_step_index      = impl_->step_count;

    if (!impl_->setCudaError("cudaMemcpyAsync(ctrl_rf)",
                             cudaMemcpyAsync(impl_->eng.d_ctrl, impl_->h_ctrl, sizeof(SimControlBlock),
                                             cudaMemcpyHostToDevice, impl_->eng.sim_stream))) {
        return false;
    }
    if (!impl_->setCudaError("LaunchSolveMultipath58GHz",
                             LaunchSolveMultipath58GHz(impl_->eng, update_link_map_512, impl_->eng.sim_stream))) {
        return false;
    }
    if (!impl_->setCudaError("cudaMemcpyAsync(rf_readback)",
                             cudaMemcpyAsync(impl_->h_rf, impl_->eng.d_rf_channel, sizeof(RfChannelState),
                                             cudaMemcpyDeviceToHost, impl_->eng.sim_stream))) {
        return false;
    }
    if (!impl_->setCudaError("SyncAfterRf", SyncBlackwellLbmGreenEngine(impl_->eng))) {
        return false;
    }

    out_rf = *impl_->h_rf;
    return true;
}

bool GpuCfdEngine::readRfLinkMap512(uint64_t* dst_rgba16f_512x512) const {
    if (!impl_->initialized || !dst_rgba16f_512x512 || !impl_->eng.d_rf_link_map_rgba16f) {
        return false;
    }
    impl_->waitPendingStep();
    const size_t bytes = static_cast<size_t>(kRfLinkMapDim) * static_cast<size_t>(kRfLinkMapDim) * sizeof(uint64_t);
    return impl_->setCudaError("cudaMemcpyAsync(link_map_512)",
                               cudaMemcpyAsync(dst_rgba16f_512x512, impl_->eng.d_rf_link_map_rgba16f,
                                               bytes, cudaMemcpyDeviceToHost, impl_->eng.sim_stream)) &&
           impl_->setCudaError("SyncAfterLinkMap", SyncBlackwellLbmGreenEngine(impl_->eng));
}

bool GpuCfdEngine::computeDiagnostics(float probe_plane_z_m, GpuStepDiagnostics& out_diag) {
    if (!impl_->initialized) {
        impl_->last_error = "GpuCfdEngine not initialized";
        return false;
    }
    impl_->waitPendingStep();

    if (!impl_->setCudaError("LaunchComputeInnerDiagnostics",
                             LaunchComputeInnerDiagnostics(impl_->eng, probe_plane_z_m, impl_->eng.sim_stream))) {
        return false;
    }
    if (!impl_->setCudaError("cudaMemcpyAsync(diag)",
                             cudaMemcpyAsync(impl_->h_diag, impl_->eng.d_diag, sizeof(LbmDiagnostics),
                                             cudaMemcpyDeviceToHost, impl_->eng.sim_stream))) {
        return false;
    }
    if (!impl_->setCudaError("SyncAfterDiag", SyncBlackwellLbmGreenEngine(impl_->eng))) {
        return false;
    }

    out_diag.nan_count           = impl_->h_diag->nan_count;
    out_diag.solid_cell_count    = impl_->h_diag->solid_cell_count;
    out_diag.fluid_cell_count    = impl_->h_diag->fluid_cell_count;
    out_diag.max_lattice_mach    = impl_->h_diag->max_lattice_mach;
    out_diag.max_speed_mps       = impl_->h_diag->max_speed_mps;
    out_diag.max_delta_rho       = impl_->h_diag->max_delta_rho;
    out_diag.min_delta_rho       = impl_->h_diag->min_delta_rho;
    out_diag.mean_delta_rho      = impl_->h_diag->mean_delta_rho;
    out_diag.probe_plane_mean_pa = impl_->h_diag->probe_plane_mean_pa;
    out_diag.probe_plane_max_pa  = impl_->h_diag->probe_plane_max_pa;
    out_diag.probe_plane_samples = impl_->h_diag->probe_plane_samples;
    out_diag.last_inner_step_us  = impl_->last_inner_us;
    out_diag.last_outer_step_us  = impl_->last_outer_us;
    return true;
}

bool GpuCfdEngine::resetFlowField(const Vec3f& drone_pos_world, const Vec3f& ambient_wind_mps) {
    if (!impl_->initialized) {
        impl_->last_error = "GpuCfdEngine not initialized";
        return false;
    }
    impl_->waitPendingStep();

    impl_->inner_parity           = 0u;
    impl_->outer_parity           = 0u;
    impl_->outer_solid_bits_dirty = false;
    impl_->h_ctrl->inner_origin          = ComputeQuantizedOrigin(drone_pos_world, impl_->h_ctrl->dx_inner_m, kInnerGridDim);
    impl_->h_ctrl->inner_delta           = Vec3i{0, 0, 0};
    impl_->h_ctrl->outer_origin          = ComputeQuantizedOrigin(drone_pos_world, impl_->h_ctrl->dx_outer_m, impl_->eng.outer_dim);
    impl_->h_ctrl->outer_delta           = Vec3i{0, 0, 0};
    impl_->h_ctrl->ambient_wind          = ambient_wind_mps;
    impl_->h_ctrl->drone_pos_world       = drone_pos_world;
    impl_->h_ctrl->active_brick_bank     = impl_->active_bank;
    impl_->h_ctrl->timestep_parity       = 0u;
    impl_->h_ctrl->outer_timestep_parity = 0u;
    impl_->h_ctrl->brick_upload_count    = 0u;

    return impl_->setCudaError("LaunchInitLbmGrids(reset)",
                               LaunchInitLbmGrids(impl_->eng, *impl_->h_ctrl, impl_->eng.sim_stream)) &&
           impl_->setCudaError("SyncAfterReset", SyncBlackwellLbmGreenEngine(impl_->eng));
}

uint64_t GpuCfdEngine::stepCount() const noexcept {
    return impl_->step_count;
}

Vec3i GpuCfdEngine::innerOrigin() const noexcept {
    return impl_->h_ctrl ? impl_->h_ctrl->inner_origin : Vec3i{};
}

Vec3i GpuCfdEngine::outerOrigin() const noexcept {
    return impl_->h_ctrl ? impl_->h_ctrl->outer_origin : Vec3i{};
}

} // namespace fpv::gpu
