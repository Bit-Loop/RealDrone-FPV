// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// Dynamic L3 cache domain (Dual-CCD) discovery and realtime thread affinity/priority
// isolation for Linux (/sys/devices/system/cpu) and Win32 (GetSystemCpuSetInformation + MMCSS).
// NEVER hardcodes logical CPU integers across OS boundaries.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace fpv::sys {

// Semantic CCD1 realtime thread roles (mapped dynamically onto discovered L3=1 physical cores)
enum class Ccd1Role : uint8_t {
    MasterHilCore8      = 0, // 64 kHz sub-stepped AVX-512 BEMT + 6-DOF + powertrain (primary SMT0 only)
    FirmwareElrsCore9   = 1, // 8 / 3.2 kHz SimITL + 1 kHz USB HID + ELRS gate (primary SMT0 only)
    JoltSweptCcdCore10  = 2, // 16-32 kHz JoltPhysics swept blade/duct CCD (primary SMT0 only)
    MeshSdfWorkerPool   = 3, // Async Jolt mesh & 2 KiB SdfMaterialBrick compiler pool (cores 3..5 + SMT)
    FarassatAudioCore14 = 4, // 64 kHz -> 48 kHz Farassat 1A aeroacoustics DSP
    GpuDispatcherCore15 = 5  // CUDA 8-SM Green Context Graph dispatcher, Blackbox & WS :5761
};

struct CpuIsaFeatures {
    bool avx2        = false;
    bool fma         = false;
    bool avx512f     = false;
    bool avx512dq    = false;
    bool avx512bw    = false;
    bool avx512vl    = false;
    bool avx512vbmi2 = false;
};

struct LogicalCpuInfo {
    uint32_t os_id       = 0; // Linux logical CPU id or Win32 CPU Set ID
    uint32_t logical_idx = 0; // Logical processor index
    uint32_t core_idx    = 0; // Physical core index within package/LLC
    uint32_t llc_idx     = 0; // Last-level cache (L3) domain ID
    bool     is_primary  = true; // True for SMT0 (lowest sibling ID on physical core)
};

struct CcdTopology {
    std::vector<uint32_t> ccd0_all_logical_ids;   // All logical IDs in Host Game L3 domain (CCD0)
    std::vector<uint32_t> ccd0_primary_ids;       // Primary SMT0 IDs in CCD0
    std::vector<uint32_t> ccd0_smt_ids;           // SMT sibling IDs in CCD0
    std::vector<uint32_t> ccd1_smt0_physical_ids; // Primary SMT0 IDs in Realtime L3 domain (CCD1)
    std::vector<uint32_t> ccd1_smt1_worker_ids;   // SMT sibling IDs in Realtime L3 domain (CCD1)
    std::vector<LogicalCpuInfo> all_cpus;

    uint32_t       ccd0_llc_index = 0;
    uint32_t       ccd1_llc_index = 0;
    uint32_t       total_logical_cpus = 0;
    uint32_t       total_physical_cores = 0;
    bool           has_dual_ccd = false; // True when >= 2 distinct L3 cache domains discovered
    CpuIsaFeatures isa{};
};

// RAII guard holding OS-specific realtime scheduling state (e.g., Win32 MMCSS "Pro Audio" handle).
class RealtimeThreadGuard {
public:
    RealtimeThreadGuard() = default;
    ~RealtimeThreadGuard();

    RealtimeThreadGuard(const RealtimeThreadGuard&) = delete;
    RealtimeThreadGuard& operator=(const RealtimeThreadGuard&) = delete;
    RealtimeThreadGuard(RealtimeThreadGuard&& other) noexcept;
    RealtimeThreadGuard& operator=(RealtimeThreadGuard&& other) noexcept;

    void release() noexcept;
    bool hasMmcssBoost() const noexcept { return mmcss_handle_ != nullptr; }
    bool hasRtPriority() const noexcept { return rt_priority_applied_; }

    // Internal setup called by PinRealtimeThreadToCcd1Role
    void setNativeState(void* mmcss_handle, uint32_t task_idx, bool rt_applied) noexcept;

private:
    void*    mmcss_handle_        = nullptr;
    uint32_t mmcss_task_index_    = 0;
    bool     rt_priority_applied_ = false;
};

// Dynamically discovers L3 cache domains, primary vs. SMT sibling threads, and SIMD ISA.
// On Linux: reads /sys/devices/system/cpu/cpu*/cache/index3/id + topology/thread_siblings_list.
// On Win32: calls GetSystemCpuSetInformation grouped by LastLevelCacheIndex + CoreIndex.
CcdTopology DiscoverDualCcdTopology();

// Detects x86_64 AVX2 / FMA / AVX-512 ISA support at runtime.
CpuIsaFeatures DetectCpuIsaFeatures() noexcept;

// Resolves which OS CPU/CpuSet IDs correspond to a semantic CCD1 role.
std::vector<uint32_t> ResolveRoleCpuIds(Ccd1Role role, const CcdTopology& topo);

// Confines the calling process (e.g., Host Game) to CCD0 L3 domain.
bool PinCurrentProcessToCcd0(const CcdTopology& topo);

// Pins the calling thread to a specific single OS logical CPU / Win32 CPU Set ID.
bool PinCurrentThreadToCpuId(uint32_t os_cpu_id);

// Pins the calling thread to a set of OS logical CPU / Win32 CPU Set IDs.
bool PinCurrentThreadToCpuIds(const std::vector<uint32_t>& os_cpu_ids);

// Pins the calling thread to a semantic CCD1 role and applies MMCSS "Pro Audio" (Win32)
// or best-effort RT priority (Linux). Hard-realtime roles mask off SMT siblings.
bool PinRealtimeThreadToCcd1Role(Ccd1Role role, const CcdTopology& topo,
                                 RealtimeThreadGuard* out_guard = nullptr);

// Returns current executing logical CPU ID (or -1 if unavailable).
int32_t GetCurrentLogicalCpu() noexcept;

// Formats a concise human-readable diagnostic summary of the discovered topology.
std::string FormatTopologySummary(const CcdTopology& topo);

} // namespace fpv::sys
