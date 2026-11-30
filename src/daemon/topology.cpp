// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
#include "daemon/topology.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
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
#include <avrt.h>
#include <intrin.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif
#endif

namespace fpv::sys {

// =============================================================================
// RealtimeThreadGuard RAII
// =============================================================================
RealtimeThreadGuard::~RealtimeThreadGuard() {
    release();
}

RealtimeThreadGuard::RealtimeThreadGuard(RealtimeThreadGuard&& other) noexcept
    : mmcss_handle_(other.mmcss_handle_),
      mmcss_task_index_(other.mmcss_task_index_),
      rt_priority_applied_(other.rt_priority_applied_) {
    other.mmcss_handle_        = nullptr;
    other.mmcss_task_index_    = 0;
    other.rt_priority_applied_ = false;
}

RealtimeThreadGuard& RealtimeThreadGuard::operator=(RealtimeThreadGuard&& other) noexcept {
    if (this != &other) {
        release();
        mmcss_handle_              = other.mmcss_handle_;
        mmcss_task_index_          = other.mmcss_task_index_;
        rt_priority_applied_       = other.rt_priority_applied_;
        other.mmcss_handle_        = nullptr;
        other.mmcss_task_index_    = 0;
        other.rt_priority_applied_ = false;
    }
    return *this;
}

void RealtimeThreadGuard::release() noexcept {
#if defined(_WIN32)
    if (mmcss_handle_) {
        AvRevertMmThreadCharacteristics(static_cast<HANDLE>(mmcss_handle_));
        mmcss_handle_ = nullptr;
    }
#endif
    mmcss_task_index_    = 0;
    rt_priority_applied_ = false;
}

void RealtimeThreadGuard::setNativeState(void* mmcss_handle, uint32_t task_idx, bool rt_applied) noexcept {
    release();
    mmcss_handle_        = mmcss_handle;
    mmcss_task_index_    = task_idx;
    rt_priority_applied_ = rt_applied;
}

// =============================================================================
// Runtime CPU SIMD ISA Detection (x86_64 CPUID + OSXSAVE check)
// =============================================================================
CpuIsaFeatures DetectCpuIsaFeatures() noexcept {
    CpuIsaFeatures f{};
#if defined(__x86_64__) || defined(_M_X64)
    auto cpuid_query = [](uint32_t leaf, uint32_t subleaf, uint32_t out[4]) noexcept {
#if defined(_WIN32)
        int regs[4] = {0, 0, 0, 0};
        __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
        for (int i = 0; i < 4; ++i) out[i] = static_cast<uint32_t>(regs[i]);
#elif defined(__GNUC__) || defined(__clang__)
        __cpuid_count(leaf, subleaf, out[0], out[1], out[2], out[3]);
#else
        (void)leaf; (void)subleaf;
        out[0] = out[1] = out[2] = out[3] = 0;
#endif
    };

    uint32_t r0[4]{}, r1[4]{}, r7[4]{};
    cpuid_query(0, 0, r0);
    const uint32_t max_leaf = r0[0];
    if (max_leaf < 1) return f;

    cpuid_query(1, 0, r1);
    const bool has_osxsave = (r1[2] & (1u << 27)) != 0u;
    const bool has_avx     = (r1[2] & (1u << 28)) != 0u;
    const bool has_fma     = (r1[2] & (1u << 12)) != 0u;

    uint64_t xcr0 = 0;
    if (has_osxsave) {
#if defined(_WIN32)
        xcr0 = _xgetbv(0);
#elif defined(__GNUC__) || defined(__clang__)
        uint32_t eax = 0, edx = 0;
        __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0u));
        xcr0 = (static_cast<uint64_t>(edx) << 32) | eax;
#endif
    }

    const bool os_avx_ok    = has_osxsave && has_avx && ((xcr0 & 0x6ULL) == 0x6ULL);
    const bool os_avx512_ok = os_avx_ok && ((xcr0 & 0xE0ULL) == 0xE0ULL); // opmask + ZMM_Hi256 + Hi16_ZMM

    if (max_leaf >= 7) {
        cpuid_query(7, 0, r7);
        if (os_avx_ok) {
            f.avx2 = (r7[1] & (1u << 5)) != 0u;
            f.fma  = has_fma;
        }
        if (os_avx512_ok) {
            f.avx512f     = (r7[1] & (1u << 16)) != 0u;
            f.avx512dq    = (r7[1] & (1u << 17)) != 0u;
            f.avx512bw    = (r7[1] & (1u << 30)) != 0u;
            f.avx512vl    = (r7[1] & (1u << 31)) != 0u;
            f.avx512vbmi2 = (r7[2] & (1u << 6)) != 0u;
        }
    }
#endif
    return f;
}

// =============================================================================
// Platform-Specific Dynamic L3 Cache-Domain Discovery
// =============================================================================
#if defined(__linux__)

namespace {

bool ReadUintFromFile(const std::filesystem::path& path, uint32_t& out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    uint32_t val = 0;
    if (!(ifs >> val)) return false;
    out = val;
    return true;
}

bool ReadStringFromFile(const std::filesystem::path& path, std::string& out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    std::getline(ifs, out);
    return !out.empty();
}

// Parses Linux sysfs CPU list syntax like "0,16" or "0-1" or "8,24" and returns minimum CPU ID.
uint32_t ParseLowestSiblingId(const std::string& siblings_list, uint32_t fallback_cpu) {
    uint32_t min_id = fallback_cpu;
    bool found_any  = false;
    std::size_t pos = 0;
    while (pos < siblings_list.size()) {
        while (pos < siblings_list.size() &&
               (siblings_list[pos] == ',' || std::isspace(static_cast<unsigned char>(siblings_list[pos])))) {
            ++pos;
        }
        if (pos >= siblings_list.size()) break;

        char* end_ptr = nullptr;
        unsigned long first = std::strtoul(siblings_list.c_str() + pos, &end_ptr, 10);
        if (end_ptr == siblings_list.c_str() + pos) break;

        const uint32_t id = static_cast<uint32_t>(first);
        if (!found_any || id < min_id) {
            min_id    = id;
            found_any = true;
        }

        pos = static_cast<std::size_t>(end_ptr - siblings_list.c_str());
        if (pos < siblings_list.size() && siblings_list[pos] == '-') {
            ++pos;
            char* end_hi = nullptr;
            (void)std::strtoul(siblings_list.c_str() + pos, &end_hi, 10);
            if (end_hi > siblings_list.c_str() + pos) {
                pos = static_cast<std::size_t>(end_hi - siblings_list.c_str());
            }
        }
    }
    return min_id;
}

// Discovers L3 cache domain ID for cpu_dir: checks cache/index3/id first, then scans cache/index* for level == 3.
bool ReadL3CacheId(const std::filesystem::path& cpu_dir, uint32_t& out_l3_id) {
    const auto index3_id    = cpu_dir / "cache" / "index3" / "id";
    const auto index3_level = cpu_dir / "cache" / "index3" / "level";
    uint32_t lvl = 0;
    if (ReadUintFromFile(index3_level, lvl) && lvl == 3u && ReadUintFromFile(index3_id, out_l3_id)) {
        return true;
    }

    const auto cache_dir = cpu_dir / "cache";
    std::error_code ec;
    if (std::filesystem::exists(cache_dir, ec)) {
        for (const auto& entry : std::filesystem::directory_iterator(cache_dir, ec)) {
            const std::string name = entry.path().filename().string();
            if (name.rfind("index", 0) != 0) continue;
            uint32_t entry_level = 0;
            if (ReadUintFromFile(entry.path() / "level", entry_level) && entry_level == 3u) {
                if (ReadUintFromFile(entry.path() / "id", out_l3_id)) {
                    return true;
                }
            }
        }
    }
    out_l3_id = 0u;
    return false;
}

} // namespace

CcdTopology DiscoverDualCcdTopology() {
    CcdTopology topo{};
    topo.isa = DetectCpuIsaFeatures();

    const std::filesystem::path cpu_root("/sys/devices/system/cpu");
    std::error_code ec;
    std::map<uint32_t, std::vector<LogicalCpuInfo>> by_llc;
    uint32_t lowest_cpu_id = 0xFFFFFFFFu;
    uint32_t lp0_llc       = 0u;

    if (std::filesystem::exists(cpu_root, ec)) {
        for (const auto& entry : std::filesystem::directory_iterator(cpu_root, ec)) {
            const std::string name = entry.path().filename().string();
            if (name.size() <= 3 || name.rfind("cpu", 0) != 0) continue;
            bool all_digits = true;
            for (std::size_t i = 3; i < name.size(); ++i) {
                if (!std::isdigit(static_cast<unsigned char>(name[i]))) {
                    all_digits = false;
                    break;
                }
            }
            if (!all_digits) continue;

            const uint32_t cpu_id = static_cast<uint32_t>(std::strtoul(name.c_str() + 3, nullptr, 10));

            // Skip offline CPUs (cpu0 typically has no 'online' file and is always online)
            uint32_t online = 1u;
            if (ReadUintFromFile(entry.path() / "online", online) && online == 0u) {
                continue;
            }

            uint32_t l3_id = 0u;
            ReadL3CacheId(entry.path(), l3_id);

            uint32_t core_id = cpu_id;
            ReadUintFromFile(entry.path() / "topology" / "core_id", core_id);

            std::string sib_str;
            uint32_t lowest_sib = cpu_id;
            if (ReadStringFromFile(entry.path() / "topology" / "thread_siblings_list", sib_str)) {
                lowest_sib = ParseLowestSiblingId(sib_str, cpu_id);
            }

            LogicalCpuInfo info{};
            info.os_id       = cpu_id;
            info.logical_idx = cpu_id;
            info.core_idx    = core_id;
            info.llc_idx     = l3_id;
            info.is_primary  = (cpu_id == lowest_sib);

            if (cpu_id < lowest_cpu_id) {
                lowest_cpu_id = cpu_id;
                lp0_llc       = l3_id;
            }

            topo.all_cpus.push_back(info);
            by_llc[l3_id].push_back(info);
        }
    }

    // Defensive fallback if sysfs is unavailable (e.g., restricted container)
    if (topo.all_cpus.empty()) {
        const long nprocs = sysconf(_SC_NPROCESSORS_ONLN);
        const uint32_t n  = (nprocs > 0) ? static_cast<uint32_t>(nprocs) : 1u;
        for (uint32_t i = 0; i < n; ++i) {
            LogicalCpuInfo info{i, i, i, 0u, true};
            topo.all_cpus.push_back(info);
            by_llc[0u].push_back(info);
        }
        lp0_llc = 0u;
    }

    std::sort(topo.all_cpus.begin(), topo.all_cpus.end(),
              [](const LogicalCpuInfo& a, const LogicalCpuInfo& b) { return a.os_id < b.os_id; });

    topo.total_logical_cpus = static_cast<uint32_t>(topo.all_cpus.size());
    topo.total_physical_cores = 0u;
    for (const auto& c : topo.all_cpus) {
        if (c.is_primary) topo.total_physical_cores++;
    }

    topo.ccd0_llc_index = lp0_llc;
    auto& ccd0_list     = by_llc[lp0_llc];
    std::sort(ccd0_list.begin(), ccd0_list.end(),
              [](const LogicalCpuInfo& a, const LogicalCpuInfo& b) { return a.os_id < b.os_id; });

    for (const auto& c : ccd0_list) {
        topo.ccd0_all_logical_ids.push_back(c.os_id);
        if (c.is_primary) {
            topo.ccd0_primary_ids.push_back(c.os_id);
        } else {
            topo.ccd0_smt_ids.push_back(c.os_id);
        }
    }

    // Select secondary L3 domain (CCD1) with the most physical cores
    bool found_ccd1        = false;
    uint32_t best_ccd1_llc = lp0_llc;
    std::size_t best_count = 0;
    for (const auto& [llc, list] : by_llc) {
        if (llc == lp0_llc) continue;
        if (!found_ccd1 || list.size() > best_count) {
            found_ccd1    = true;
            best_ccd1_llc = llc;
            best_count    = list.size();
        }
    }

    if (found_ccd1) {
        topo.has_dual_ccd   = true;
        topo.ccd1_llc_index = best_ccd1_llc;
        auto& ccd1_list     = by_llc[best_ccd1_llc];
        std::sort(ccd1_list.begin(), ccd1_list.end(), [](const LogicalCpuInfo& a, const LogicalCpuInfo& b) {
            return (a.core_idx != b.core_idx) ? (a.core_idx < b.core_idx) : (a.os_id < b.os_id);
        });
        for (const auto& c : ccd1_list) {
            if (c.is_primary) {
                topo.ccd1_smt0_physical_ids.push_back(c.os_id);
            } else {
                topo.ccd1_smt1_worker_ids.push_back(c.os_id);
            }
        }
        std::sort(topo.ccd1_smt0_physical_ids.begin(), topo.ccd1_smt0_physical_ids.end());
        std::sort(topo.ccd1_smt1_worker_ids.begin(), topo.ccd1_smt1_worker_ids.end());
    } else {
        // Single-CCD fallback (e.g., 8-core Ryzen / Intel): partition upper half of physical cores
        topo.has_dual_ccd   = false;
        topo.ccd1_llc_index = lp0_llc;
        const std::size_t split = topo.ccd0_primary_ids.size() / 2;
        for (std::size_t i = split; i < topo.ccd0_primary_ids.size(); ++i) {
            topo.ccd1_smt0_physical_ids.push_back(topo.ccd0_primary_ids[i]);
        }
        if (topo.ccd1_smt0_physical_ids.empty() && !topo.ccd0_primary_ids.empty()) {
            topo.ccd1_smt0_physical_ids.push_back(topo.ccd0_primary_ids.back());
        }
        const std::size_t smt_split = topo.ccd0_smt_ids.size() / 2;
        for (std::size_t i = smt_split; i < topo.ccd0_smt_ids.size(); ++i) {
            topo.ccd1_smt1_worker_ids.push_back(topo.ccd0_smt_ids[i]);
        }
    }

    return topo;
}

bool PinCurrentProcessToCcd0(const CcdTopology& topo) {
    if (topo.ccd0_all_logical_ids.empty()) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (uint32_t cpu : topo.ccd0_all_logical_ids) {
        if (cpu < CPU_SETSIZE) CPU_SET(cpu, &set);
    }
    return sched_setaffinity(0, sizeof(set), &set) == 0;
}

bool PinCurrentThreadToCpuIds(const std::vector<uint32_t>& os_cpu_ids) {
    if (os_cpu_ids.empty()) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    bool any = false;
    for (uint32_t cpu : os_cpu_ids) {
        if (cpu < CPU_SETSIZE) {
            CPU_SET(cpu, &set);
            any = true;
        }
    }
    if (!any) return false;
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
}

int32_t GetCurrentLogicalCpu() noexcept {
    return static_cast<int32_t>(sched_getcpu());
}

#elif defined(_WIN32)

CcdTopology DiscoverDualCcdTopology() {
    CcdTopology topo{};
    topo.isa = DetectCpuIsaFeatures();

    ULONG bufBytes = 0;
    GetSystemCpuSetInformation(nullptr, 0, &bufBytes, GetCurrentProcess(), 0);
    if (bufBytes == 0) return topo;

    std::vector<uint8_t> raw(bufBytes);
    auto* base = reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(raw.data());
    if (!GetSystemCpuSetInformation(base, bufBytes, &bufBytes, GetCurrentProcess(), 0)) {
        return topo;
    }

    std::map<uint32_t, std::vector<LogicalCpuInfo>> by_llc;
    uint32_t lp0_llc = 0;

    std::size_t offset = 0;
    while (offset + sizeof(DWORD) <= bufBytes) {
        const auto* cur = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(raw.data() + offset);
        if (cur->Size == 0) break;
        if (cur->Type == CpuSetInformation && cur->CpuSet.Group == 0) {
            LogicalCpuInfo info{};
            info.os_id       = static_cast<uint32_t>(cur->CpuSet.Id);
            info.logical_idx = static_cast<uint32_t>(cur->CpuSet.LogicalProcessorIndex);
            info.core_idx    = static_cast<uint32_t>(cur->CpuSet.CoreIndex);
            info.llc_idx     = static_cast<uint32_t>(cur->CpuSet.LastLevelCacheIndex);
            if (info.logical_idx == 0) lp0_llc = info.llc_idx;
            by_llc[info.llc_idx].push_back(info);
        }
        offset += cur->Size;
    }

    // Determine primary vs. SMT sibling per CoreIndex within each LLC domain
    for (auto& [llc, list] : by_llc) {
        std::sort(list.begin(), list.end(), [](const LogicalCpuInfo& a, const LogicalCpuInfo& b) {
            return (a.core_idx != b.core_idx) ? (a.core_idx < b.core_idx) : (a.logical_idx < b.logical_idx);
        });
        uint32_t last_core = 0xFFFFFFFFu;
        for (auto& c : list) {
            c.is_primary = (c.core_idx != last_core);
            last_core    = c.core_idx;
            topo.all_cpus.push_back(c);
            if (c.is_primary) topo.total_physical_cores++;
        }
    }
    topo.total_logical_cpus = static_cast<uint32_t>(topo.all_cpus.size());

    topo.ccd0_llc_index = lp0_llc;
    for (const auto& c : by_llc[lp0_llc]) {
        topo.ccd0_all_logical_ids.push_back(c.os_id);
        if (c.is_primary) topo.ccd0_primary_ids.push_back(c.os_id);
        else              topo.ccd0_smt_ids.push_back(c.os_id);
    }

    bool found_ccd1        = false;
    uint32_t best_ccd1_llc = lp0_llc;
    std::size_t best_count = 0;
    for (const auto& [llc, list] : by_llc) {
        if (llc == lp0_llc) continue;
        if (!found_ccd1 || list.size() > best_count) {
            found_ccd1    = true;
            best_ccd1_llc = llc;
            best_count    = list.size();
        }
    }

    if (found_ccd1) {
        topo.has_dual_ccd   = true;
        topo.ccd1_llc_index = best_ccd1_llc;
        for (const auto& c : by_llc[best_ccd1_llc]) {
            if (c.is_primary) topo.ccd1_smt0_physical_ids.push_back(c.os_id);
            else              topo.ccd1_smt1_worker_ids.push_back(c.os_id);
        }
    } else {
        topo.has_dual_ccd   = false;
        topo.ccd1_llc_index = lp0_llc;
        const std::size_t split = topo.ccd0_primary_ids.size() / 2;
        for (std::size_t i = split; i < topo.ccd0_primary_ids.size(); ++i) {
            topo.ccd1_smt0_physical_ids.push_back(topo.ccd0_primary_ids[i]);
        }
        const std::size_t smt_split = topo.ccd0_smt_ids.size() / 2;
        for (std::size_t i = smt_split; i < topo.ccd0_smt_ids.size(); ++i) {
            topo.ccd1_smt1_worker_ids.push_back(topo.ccd0_smt_ids[i]);
        }
    }

    return topo;
}

bool PinCurrentProcessToCcd0(const CcdTopology& topo) {
    if (topo.ccd0_all_logical_ids.empty()) return false;
    std::vector<ULONG> ids(topo.ccd0_all_logical_ids.begin(), topo.ccd0_all_logical_ids.end());
    return SetProcessDefaultCpuSets(GetCurrentProcess(), ids.data(), static_cast<ULONG>(ids.size())) != FALSE;
}

bool PinCurrentThreadToCpuIds(const std::vector<uint32_t>& os_cpu_ids) {
    if (os_cpu_ids.empty()) return false;
    std::vector<ULONG> ids(os_cpu_ids.begin(), os_cpu_ids.end());
    return SetThreadSelectedCpuSets(GetCurrentThread(), ids.data(), static_cast<ULONG>(ids.size())) != FALSE;
}

int32_t GetCurrentLogicalCpu() noexcept {
    return static_cast<int32_t>(GetCurrentProcessorNumber());
}

#else

CcdTopology DiscoverDualCcdTopology() {
    CcdTopology topo{};
    topo.isa = DetectCpuIsaFeatures();
    return topo;
}

bool PinCurrentProcessToCcd0(const CcdTopology&) { return false; }
bool PinCurrentThreadToCpuIds(const std::vector<uint32_t>&) { return false; }
int32_t GetCurrentLogicalCpu() noexcept { return -1; }

#endif

// =============================================================================
// Common Role Mapping, Pinning & Diagnostics
// =============================================================================
std::vector<uint32_t> ResolveRoleCpuIds(Ccd1Role role, const CcdTopology& topo) {
    const auto& primaries = topo.ccd1_smt0_physical_ids;
    const auto& siblings  = topo.ccd1_smt1_worker_ids;
    if (primaries.empty()) return {};

    auto pick_primary = [&](std::size_t idx) -> uint32_t {
        return primaries[idx % primaries.size()];
    };

    switch (role) {
        case Ccd1Role::MasterHilCore8:
            return {pick_primary(0)};
        case Ccd1Role::FirmwareElrsCore9:
            return {pick_primary(1)};
        case Ccd1Role::JoltSweptCcdCore10:
            return {pick_primary(2)};
        case Ccd1Role::MeshSdfWorkerPool: {
            std::vector<uint32_t> pool;
            if (primaries.size() >= 6) {
                auto find_smt_sibling = [&](uint32_t primary_os_id, std::size_t fallback_idx) -> int64_t {
                    uint32_t target_core = 0xFFFFFFFFu;
                    uint32_t target_llc  = topo.ccd1_llc_index;
                    for (const auto& c : topo.all_cpus) {
                        if (c.os_id == primary_os_id) {
                            target_core = c.core_idx;
                            target_llc  = c.llc_idx;
                            break;
                        }
                    }
                    if (target_core != 0xFFFFFFFFu) {
                        for (const auto& c : topo.all_cpus) {
                            if (!c.is_primary && c.llc_idx == target_llc && c.core_idx == target_core &&
                                c.os_id != primary_os_id) {
                                return static_cast<int64_t>(c.os_id);
                            }
                        }
                        return -1;
                    }
                    return (fallback_idx < siblings.size()) ? static_cast<int64_t>(siblings[fallback_idx]) : -1;
                };
                for (std::size_t i = 3; i <= 5; ++i) {
                    pool.push_back(primaries[i]);
                    const int64_t sib = find_smt_sibling(primaries[i], i);
                    if (sib >= 0) {
                        pool.push_back(static_cast<uint32_t>(sib));
                    }
                }
            } else {
                // Fewer than 6 CCD1 cores: assign remaining upper cores cleanly
                for (std::size_t i = primaries.size() / 2; i < primaries.size(); ++i) {
                    pool.push_back(primaries[i]);
                }
            }
            return pool;
        }
        case Ccd1Role::FarassatAudioCore14:
            return {pick_primary(6)};
        case Ccd1Role::GpuDispatcherCore15:
            return {pick_primary(7)};
        default:
            return {pick_primary(0)};
    }
}

bool PinCurrentThreadToCpuId(uint32_t os_cpu_id) {
    return PinCurrentThreadToCpuIds({os_cpu_id});
}

bool PinRealtimeThreadToCcd1Role(Ccd1Role role, const CcdTopology& topo,
                                 RealtimeThreadGuard* out_guard) {
    const auto cpu_ids = ResolveRoleCpuIds(role, topo);
    if (!PinCurrentThreadToCpuIds(cpu_ids)) return false;

    const bool is_hard_rt = (role == Ccd1Role::MasterHilCore8 ||
                             role == Ccd1Role::FirmwareElrsCore9 ||
                             role == Ccd1Role::JoltSweptCcdCore10 ||
                             role == Ccd1Role::FarassatAudioCore14);

    if (out_guard) {
#if defined(_WIN32)
        if (is_hard_rt) {
            DWORD task_idx = 0;
            HANDLE hMmcss  = AvSetMmThreadCharacteristicsW(L"Pro Audio", &task_idx);
            bool rt_ok     = false;
            if (hMmcss) {
                rt_ok = (AvSetMmThreadPriority(hMmcss, AVRT_PRIORITY_CRITICAL) != FALSE);
            }
            out_guard->setNativeState(hMmcss, static_cast<uint32_t>(task_idx), rt_ok);
        } else {
            out_guard->setNativeState(nullptr, 0u, false);
        }
#elif defined(__linux__)
        bool rt_ok = false;
        if (is_hard_rt) {
            struct sched_param sp{};
            sp.sched_priority = (role == Ccd1Role::MasterHilCore8) ? 80 : 70;
            // Best-effort SCHED_FIFO (succeeds when rtprio limits configured, safely ignored otherwise)
            if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp) == 0) {
                rt_ok = true;
            }
        }
        out_guard->setNativeState(nullptr, 0u, rt_ok);
#else
        (void)is_hard_rt;
        out_guard->setNativeState(nullptr, 0u, false);
#endif
    }
    return true;
}

std::string FormatTopologySummary(const CcdTopology& topo) {
    auto join_ids = [](const std::vector<uint32_t>& ids) {
        std::ostringstream oss;
        oss << "[";
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (i > 0) oss << ",";
            oss << ids[i];
        }
        oss << "]";
        return oss.str();
    };

    std::ostringstream oss;
    oss << "DualCCD=" << (topo.has_dual_ccd ? "yes" : "no")
        << " Logical=" << topo.total_logical_cpus
        << " Physical=" << topo.total_physical_cores
        << " CCD0(L3=" << topo.ccd0_llc_index << ")=" << join_ids(topo.ccd0_all_logical_ids)
        << " CCD1(L3=" << topo.ccd1_llc_index << ")_SMT0=" << join_ids(topo.ccd1_smt0_physical_ids)
        << " CCD1_SMT1=" << join_ids(topo.ccd1_smt1_worker_ids)
        << " ISA=[AVX2:" << (topo.isa.avx2 ? 1 : 0)
        << " FMA:" << (topo.isa.fma ? 1 : 0)
        << " AVX512F:" << (topo.isa.avx512f ? 1 : 0)
        << " VBMI2:" << (topo.isa.avx512vbmi2 ? 1 : 0) << "]";
    return oss.str();
}

} // namespace fpv::sys
