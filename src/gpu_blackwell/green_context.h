// SPDX-License-Identifier: GPL-3.0-or-later
// CUDA 13.4 Blackwell (sm_120) 8-SM Green Context, 12 MiB L2 persisting window,
// single static VRAM arena (172 MiB Balanced128 / 710 MiB HighDomain256), and
// CUDA Graph brick-streaming + LBM execution engine.
#pragma once

#include "fp16s_lbm.cuh"
#include "libfpv_hetero/gpu_types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace fpv::gpu {

// Individual multipath ray tap record stored inside the 12 MiB RF VRAM region.
struct alignas(32) RfRayTap {
    float    amp_re;       // Coherent complex baseband amplitude (real)
    float    amp_im;       // Coherent complex baseband amplitude (imag)
    float    excess_delay_s;
    float    path_len_m;
    float    attenuation_db;
    uint32_t bounce_count; // 0 = LOS, 1 = 1-bounce, 2 = 2-bounce
    uint32_t valid;
    uint32_t mat_id;
};
static_assert(sizeof(RfRayTap) == 32, "RfRayTap must be 32 bytes");

struct LbmGreenEngine {
    int                    device_id             = 0;
    OuterGridTier          tier                  = OuterGridTier::Balanced128;
    bool                   enable_outer_coupling = true;

    // CUDA 13.4 Green Context & high-priority stream
    cudaExecutionContext_t green_ctx             = nullptr;
    bool                   owns_green_ctx        = false;
    cudaStream_t           sim_stream            = nullptr;

    // Hardware telemetry probed on live silicon
    uint32_t               total_device_sms      = 0u;
    uint32_t               green_ctx_sms         = 0u;
    uint32_t               min_sm_partition_size = 0u;
    uint32_t               sm_alignment          = 0u;
    size_t                 l2_cache_bytes        = 0u;
    size_t                 l2_persisting_max_bytes = 0u;
    size_t                 l2_persisting_set_bytes = 0u;
    bool                   l2_pinning_active     = false;

    // CUDA Graph + dynamic brick DMA node
    //   sim_graph_exec      : brick-streaming & sliding-slab graph (invoked when dirty_bricks > 0 or delta != 0)
    //   sim_graph_fast_exec : steady-state 4,000 Hz inner LBM graph (zero no-op overhead)
    cudaGraph_t            sim_graph             = nullptr;
    cudaGraphExec_t        sim_graph_exec        = nullptr;
    cudaGraph_t            sim_graph_fast        = nullptr;
    cudaGraphExec_t        sim_graph_fast_exec   = nullptr;
    cudaGraphNode_t        dma_brick_node        = nullptr;
    cudaGraphNode_t        dma_ctrl_node         = nullptr;
    cudaGraphNode_t        dma_splat_node        = nullptr;
    cudaGraphNode_t        dma_probe_out_node    = nullptr;

    // Single static VRAM allocation (172 MiB Balanced128 / 710 MiB HighDomain256)
    uint8_t*               d_arena_base          = nullptr;
    size_t                 arena_total_bytes     = 0u;

    // Region 1: 12.0 MiB Inner 64^3 Esoteric-Pull (100% pinned inside 30 MiB L2 persisting carveout)
    __half*                d_inner_ddf           = nullptr; // 9.50 MiB (19 * 64^3 * 2 B)
    LbmMacroFP16x4*        d_inner_macro         = nullptr; // 2.00 MiB (64^3 * 8 B)
    uint8_t*               d_inner_flags         = nullptr; // 0.25 MiB (64^3 * 1 B)

    // Region 2: Outer Canyon Esoteric-Pull (78 MiB Balanced128 OR 616 MiB HighDomain256)
    __half*                d_outer_ddf           = nullptr; // 76 MiB (128^3) or 608 MiB (256^3)
    uint32_t*              d_outer_solid_bits    = nullptr; // 0.25 MiB (128^3) or 2.0 MiB (256^3)
    uint32_t               outer_dim             = kOuterBalancedDim;

    // Region 3: 64.0 MiB Double-Buffered Active SdfMaterialBrick Window (2 x 32 MiB)
    SdfMaterialBrick*      d_brick_window[2]{};

    // Region 4: 12.0 MiB 5.8 GHz RF State + 512x512 RGBA16F Shared Link Map
    uint64_t*              d_rf_link_map_rgba16f = nullptr; // 2.00 MiB (512 * 512 * 8 B)
    RfRayTap*              d_rf_ray_taps         = nullptr; // 33 * 32 B
    RfChannelState*        d_rf_channel          = nullptr;

    // Region 5: 6.0 MiB CUDA Graph, Actuator Splat, Brick Hash & Wake Probe Scratch
    float*                 d_inner_force_x       = nullptr; // 1.00 MiB
    float*                 d_inner_force_y       = nullptr; // 1.00 MiB
    float*                 d_inner_force_z       = nullptr; // 1.00 MiB
    SdfBrickHashSlot*      d_brick_hash[2]{};               // 2 x 0.50 MiB (32,768 slots/bank)
    SimControlBlock*       d_ctrl                = nullptr;
    RotorActuatorSplat64*  d_actuator_splat      = nullptr;
    RotorWakeProbe64*      d_wake_probe          = nullptr;
    LbmDiagnostics*        d_diag                = nullptr;
    SdfMaterialBrick*      d_noop_brick_sink     = nullptr; // 2,048 B sink when dirty_bricks == 0

    // Host pinned buffers passed at graph capture time (non-owning pointers)
    SimControlBlock*       h_pinned_ctrl         = nullptr;
    SdfMaterialBrick*      h_pinned_bricks       = nullptr;
    RotorActuatorSplat64*  h_pinned_splat        = nullptr;
    RotorWakeProbe64*      h_pinned_probe        = nullptr;
};

// Initializes CUDA 13.4 8-SM Green Context (with clean primary-context high-priority stream fallback),
// allocates the single static 172 MiB / 710 MiB VRAM arena, configures the 12 MiB L2 persisting window,
// and captures the reusable CUDA Graph for brick DMA + LBM step + 64-station wake probe.
cudaError_t InitBlackwellLbmGreenEngine(
    LbmGreenEngine&       eng,
    int                   dev,
    OuterGridTier         tier,
    SdfMaterialBrick*     h_pinned_staging_bricks,
    SimControlBlock*      h_pinned_ctrl,
    RotorActuatorSplat64* h_pinned_splat = nullptr,
    RotorWakeProbe64*     h_pinned_probe = nullptr,
    bool                  enable_outer_coupling = true);

// Updates the CUDA Graph brick DMA node via cudaGraphExecMemcpyNodeSetParams and launches the graph.
// When dirty_bricks == 0, redirects the DMA node to d_noop_brick_sink so active bricks are preserved.
cudaError_t LaunchStepWithBrickStream(
    LbmGreenEngine&         eng,
    const SdfMaterialBrick* h_src,
    uint32_t                dirty_bricks,
    uint32_t                target_bank);

// Synchronizes the Green Context simulation stream.
cudaError_t SyncBlackwellLbmGreenEngine(LbmGreenEngine& eng);

// Cleanly destroys CUDA Graph, stream, single static VRAM arena, resets L2 policy,
// and destroys the Green Context (only if owns_green_ctx == true).
cudaError_t DestroyBlackwellLbmGreenEngine(LbmGreenEngine& eng);

} // namespace fpv::gpu
