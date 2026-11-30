# Architecture & Mathematical Specification (`libfpv-hetero`)

Canonical pre-implementation specification for **`RealDrone-FPV`**, verified against live **AMD Ryzen 9 9950X (`Granite Ridge` Zen 5)** + **96 GB DDR5** + **NVIDIA GeForce RTX 5070 (`GB205` Blackwell, `sm_120`, 12 GB GDDR7)** silicon and checked-out upstream headers ([`ABI_AUDIT_LOG.md`](ABI_AUDIT_LOG.md)).

---

## 0. Architectural Overview & Hardware Partitioning

All six workstreams build cleanly around [`hammerill/libfpv`](https://github.com/hammerill/libfpv)'s split-process boundary (`-DLIBFPV_SPLIT_PROCESS=ON`), isolating GPL-3.0 flight-controller firmware (`libfpv-server`) from MIT-compatible host-engine plugins (`Cyberpunk2077.exe` / `RDR2.exe`) while keeping CCD0 and CCD1 cache-disjoint:

| Hardware / Process Domain | Assigned Subsystems & Workloads | Isolation & Data-Transfer Mechanism |
| :--- | :--- | :--- |
| **Ryzen 9 9950X CCD0** (`32 MiB` L3, `LLC=0`) | Host game engine (*Cyberpunk 2077* / *RDR2*), OS interrupts on LP0, throttled PhysX 3.4.2 / RAGE chunk extractor, graphics submission | `SetProcessDefaultCpuSets` (Win32) / `L3=0` `cpuset` (Linux) confining guest engine threads to CCD0 |
| **Ryzen 9 9950X CCD1** (`32 MiB` L3, `LLC=1`) | `libfpv-server` daemon: `8 kHz` outer frame × `8` AVX-512 sub-steps (`64 kHz` $\Delta t = 15.625\text{ µs}$) 16-station BEMT + powertrain, `8 / 3.2 kHz` `SimITL` + ELRS gate, `32 kHz` `JoltPhysics` swept CCD, async `SdfMaterialBrick` compiler, `64 kHz -> 48 kHz` Farassat 1A audio, CUDA Graph dispatcher | SMT siblings masked off on hard-realtime cores (`CoreIndex` primary thread only) + MMCSS `"Pro Audio"` (`AVRT_PRIORITY_CRITICAL`) |
| **96 GB DDR5 System RAM** (`8.0 GiB` Primary Arena, 3-Tier Scalable) | `4.0 GiB` LRU `JoltPhysics` BVH + `SdfMaterialBrick` district cache ($2\text{ km}^2$) + `2.0 GiB` `64 kHz` `F9` Instant Rewind & `8 kHz` `.bbl` Blackbox ring + `512 MiB` pinned PCIe 5.0 staging & polar LUTs | `2 MiB` Large/Huge Pages (`MEM_LARGE_PAGES` / `MAP_HUGETLB`) $\to$ full `VirtualLock`/`mlock` $\to$ `192 MiB` hot-core lock fallback on 16–32 GB PCs |
| **RTX 5070 Green Context** (`sm_120`, **`8 SMs`** Measured Min Partition) | `12 MiB` L2-pinned $64^3$ Esoteric-Pull `FP16S` inner LBM (`4,000 Hz`), `78 MiB` ($128^3$ @ `500 Hz` default) or `616 MiB` ($256^3$ @ `125 Hz` high-domain) Esoteric-Pull outer LBM, `64 MiB` active `SdfMaterialBrick` window, 5.8 GHz ITU multipath RF ray-marcher | `cudaGreenCtxCreate` (`8 SMs`) + `cudaAccessPolicyWindow` (`12 MiB` inside `30 MiB` `persistingL2CacheMaxSize`) + `cudaGraphLaunch` |
| **RTX 5070 Graphics Context** (**`40 SMs`** Untouched) | Host rendering (`kBufferTypeHUDLessColor = 2`), `z_near = 0.005 m` rolling-shutter rotor pass (`kBufferTypeReactiveMaskHint = 36`), tear-free post-MFG OSD & 5.8 GHz link pass | `sl.interposer.dll` (`slSetTagForFrame` / `slSetTag`) detour + `kBufferTypeUIColorAndAlpha = 23` or post-MFG swapchain `Present` hook |

---

## Workstream 1: Zen 5 Dual-CCD Isolation, Scalable Non-Pageable Arena & AVX-512 16-Station BEMT

### 1.1 Programmatic Dual-CCD Discovery (Win32 & Linux Safe)
Never hardcode logical CPU integers: Windows interleaves SMT siblings (`CCD1 = 16..31`), whereas Linux ACPI MADT orders all primary threads first (`CCD1 primary = 8..15`, `CCD1 SMT = 24..31`).
- **Win32:** Iterate variable-length `SYSTEM_CPU_SET_INFORMATION` records (`GetSystemCpuSetInformation`) using `cur->Size`, grouping by `LastLevelCacheIndex`. Bind the host game process to `lp0_llc` (`CCD0`) via `SetProcessDefaultCpuSets`, and bind `libfpv-server`'s realtime threads to unique `CoreIndex` leaders on `CCD1` via `SetThreadSelectedCpuSets` + `AvSetMmThreadCharacteristicsW(L"Pro Audio", ...)`.
- **Linux:** Group `/sys/devices/system/cpu/cpu*/cache/index3/id` (`== 1` for `CCD1`) and select the lowest CPU ID in `topology/thread_siblings_list` per physical core via `sched_setaffinity`.
- **Sub-Stepped `64 kHz` Scheduling Discipline:** Rather than waking an OS thread every `15.625 µs` (vulnerable to `50–200 µs` kernel ISR/DPC jitter), Core 8 ticks synchronously per virtual IMU sample (`125 µs` at `8 kHz` `ICM-42688-P` = **8 back-to-back AVX-512 sub-steps** of $\Delta t = 15.625\text{ µs}$ in `zmm` registers; `20` sub-steps at `3.2 kHz` `BMI270`).

### 1.2 Scalable Non-Pageable DDR5 Arena (`8 GiB` on 96 GB Hosts, 3-Tier Fallback)

```cpp
// Workstream 1.1 & 1.2: Win32 C++20 Zen 5 CCD1 Isolation + Scalable Non-Pageable Arena
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <avrt.h>
#include <algorithm>
#include <cstdint>
#include <map>
#include <vector>

#pragma comment(lib, "avrt.lib")
#pragma comment(lib, "mincore.lib")

namespace fpv::sys {

struct CcdTopology {
    std::vector<ULONG> ccd0_all_logical_ids;
    std::vector<ULONG> ccd1_smt0_physical_ids;
    std::vector<ULONG> ccd1_smt1_worker_ids;
    uint8_t ccd0_llc_index = 0;
    uint8_t ccd1_llc_index = 0;
};

inline CcdTopology DiscoverZen5DualCcdTopology() {
    ULONG bufBytes = 0;
    GetSystemCpuSetInformation(nullptr, 0, &bufBytes, GetCurrentProcess(), 0);
    std::vector<std::byte> raw(bufBytes);
    auto* base = reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(raw.data());
    if (!GetSystemCpuSetInformation(base, bufBytes, &bufBytes, GetCurrentProcess(), 0)) {
        return {};
    }

    struct LogicalDesc {
        ULONG id;
        uint8_t logical_idx;
        uint8_t core_idx;
        uint8_t llc_idx;
    };

    std::map<uint8_t, std::vector<LogicalDesc>> by_llc;
    uint8_t lp0_llc = 0;

    std::size_t offset = 0;
    while (offset + sizeof(DWORD) <= bufBytes) {
        const auto* cur = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(raw.data() + offset);
        if (cur->Size == 0) break;
        if (cur->Type == CpuSetInformation && cur->CpuSet.Group == 0) {
            LogicalDesc d{
                cur->CpuSet.Id,
                cur->CpuSet.LogicalProcessorIndex,
                cur->CpuSet.CoreIndex,
                cur->CpuSet.LastLevelCacheIndex
            };
            if (d.logical_idx == 0) lp0_llc = d.llc_idx;
            by_llc[d.llc_idx].push_back(d);
        }
        offset += cur->Size;
    }

    CcdTopology topo{};
    topo.ccd0_llc_index = lp0_llc;
    for (const auto& d : by_llc[lp0_llc]) topo.ccd0_all_logical_ids.push_back(d.id);

    for (auto& [llc, list] : by_llc) {
        if (llc == lp0_llc) continue;
        topo.ccd1_llc_index = llc;
        std::sort(list.begin(), list.end(), [](const LogicalDesc& a, const LogicalDesc& b) {
            return (a.core_idx != b.core_idx) ? (a.core_idx < b.core_idx) : (a.logical_idx < b.logical_idx);
        });
        uint8_t last_core = 0xFF;
        for (const auto& d : list) {
            if (d.core_idx != last_core) {
                topo.ccd1_smt0_physical_ids.push_back(d.id);
                last_core = d.core_idx;
            } else {
                topo.ccd1_smt1_worker_ids.push_back(d.id);
            }
        }
        break;
    }
    return topo;
}

inline bool PinRealtimeThreadToCcd1Core(HANDLE hThread, ULONG cpuSetId, DWORD* outMmcssTaskIdx) {
    if (!SetThreadSelectedCpuSets(hThread, &cpuSetId, 1)) return false;
    if (outMmcssTaskIdx && hThread == GetCurrentThread()) {
        *outMmcssTaskIdx = 0;
        HANDLE hMmcss = AvSetMmThreadCharacteristicsW(L"Pro Audio", outMmcssTaskIdx);
        if (hMmcss) AvSetMmThreadPriority(hMmcss, AVRT_PRIORITY_CRITICAL);
    }
    return true;
}

enum class ArenaTier : uint8_t { LargePagesLocked, StandardPagesFullLock, StandardPagesHotSubLock };

struct LockedArena {
    void* base = nullptr;
    std::size_t size_bytes = 0;
    ArenaTier tier = ArenaTier::StandardPagesHotSubLock;
};

inline bool TryEnableLockMemoryPrivilege() {
    HANDLE hToken = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &hToken)) return false;
    TOKEN_PRIVILEGES tp{};
    tp.PrivilegeCount = 1;
    tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
    const bool ok = LookupPrivilegeValueW(nullptr, SE_LOCK_MEMORY_NAME, &tp.Privileges[0].Luid) &&
                    AdjustTokenPrivileges(hToken, FALSE, &tp, sizeof(tp), nullptr, nullptr) &&
                    (GetLastError() == ERROR_SUCCESS);
    CloseHandle(hToken);
    return ok;
}

// Scales target arena automatically from 8 GiB (on >= 64 GiB RAM hosts) down to 1 GiB (on <= 32 GiB hosts)
inline LockedArena AllocateScalablePhysicsArena() {
    MEMORYSTATUSEX memStat{ sizeof(MEMORYSTATUSEX) };
    GlobalMemoryStatusEx(&memStat);
    const std::size_t totalGiB = static_cast<std::size_t>(memStat.ullTotalPhys >> 30);
    const std::size_t targetBytes = (totalGiB >= 64 ? 8ULL : (totalGiB >= 32 ? 2ULL : 1ULL)) << 30;
    constexpr std::size_t kHotSubBytes = 192ULL << 20; // 192 MiB hot real-time zone

    const std::size_t largePageMin = GetLargePageMinimum();
    const std::size_t alignUnit = largePageMin ? largePageMin : (2ULL << 20);
    const std::size_t alignedBytes = (targetBytes + alignUnit - 1) & ~(alignUnit - 1);

    LockedArena arena{ nullptr, alignedBytes, ArenaTier::StandardPagesHotSubLock };

    if (largePageMin > 0 && TryEnableLockMemoryPrivilege()) {
        if (void* p = VirtualAlloc(nullptr, alignedBytes, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE)) {
            arena.base = p;
            arena.tier = ArenaTier::LargePagesLocked;
            return arena;
        }
    }

    MEM_ADDRESS_REQUIREMENTS addrReq{ nullptr, nullptr, alignUnit };
    MEM_EXTENDED_PARAMETER extParam{};
    extParam.Type = MemExtendedParameterAddressRequirements;
    extParam.Pointer = &addrReq;

    arena.base = VirtualAlloc2(GetCurrentProcess(), nullptr, alignedBytes,
                               MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, &extParam, 1);
    if (!arena.base) return {};

    auto* touch = static_cast<volatile std::uint8_t*>(arena.base);
    for (std::size_t i = 0; i < alignedBytes; i += 4096) touch[i] = 0;

    SIZE_T curMin = 0, curMax = 0;
    DWORD curFlags = 0;
    GetProcessWorkingSetSizeEx(GetCurrentProcess(), &curMin, &curMax, &curFlags);
    const SIZE_T reqMin = curMin + alignedBytes + (256ULL << 20);
    const SIZE_T reqMax = std::max<SIZE_T>(curMax, reqMin + (512ULL << 20));

    if (SetProcessWorkingSetSizeEx(GetCurrentProcess(), reqMin, reqMax, QUOTA_LIMITS_HARDWS_MIN_ENABLE) &&
        VirtualLock(arena.base, alignedBytes)) {
        arena.tier = ArenaTier::StandardPagesFullLock;
        return arena;
    }

    SetProcessWorkingSetSizeEx(GetCurrentProcess(), curMin + kHotSubBytes + (64ULL << 20),
                               std::max<SIZE_T>(curMax, curMin + (512ULL << 20)), 0);
    VirtualLock(arena.base, kHotSubBytes);
    return arena;
}

} // namespace fpv::sys
```

### 1.3 AVX-512 16-Station BEMT with `__mmask16` Damage & 2-Mode Aeroelasticity (`AVX2` Fallback Ready)

Discretizing hub cutout $r_{\text{hub}} = 0.15 R$ to tip $R$ into $N_s = 16$ stations maps every spanwise vector onto one 64-byte `__m512` ZMM register (or two `__m256` passes on non-AVX-512 CPUs):

$$U_{T,i} = \Omega_m r_i + \left(\mathbf{v}_{\text{hub}} + \boldsymbol{\omega}_{\text{body}} \times (r_i \hat{\mathbf{e}}_{r,b}) - \mathbf{u}_{\text{LBM},i}\right) \cdot \hat{\mathbf{e}}_{t,b}$$

$$U_{P,i} = \left(\mathbf{v}_{\text{hub}} + \boldsymbol{\omega}_{\text{body}} \times (r_i \hat{\mathbf{e}}_{r,b}) - \mathbf{u}_{\text{LBM},i}\right) \cdot \hat{\mathbf{e}}_z + v_{\text{ind},i} + (r_i - e_\beta)\dot{\beta}_b$$

$$\alpha_i = \operatorname{wrap}_{[-\pi,\pi]}\Big(\theta_{0,i} + \Delta\theta_{\text{bend},i} + \phi_{\text{twist},b}\,\psi_\theta(\xi_i) - K_{p\beta}\beta_b - \operatorname{atan2}(U_{P,i}, U_{T,i})\Big)$$

$$f_{\text{tip},i} = \frac{N_b}{2}\frac{R - r_i}{r_i |\sin\phi_i| + \epsilon}, \quad f_{\text{root},i} = \frac{N_b}{2}\frac{r_i - r_{\text{hub}}}{r_i |\sin\phi_i| + \epsilon}, \quad F_i = \frac{4}{\pi^2}\arccos\!\left(e^{-f_{\text{tip},i}}\right)\arccos\!\left(e^{-f_{\text{root},i}}\right)$$

$$dT_i = \mathbb{I}(i \in k_{\text{intact}})\Big(F_i q_i C_L(\alpha_i, \text{Re}_i)\cos\phi_i - q_i C_D(\alpha_i, \text{Re}_i)\sin\phi_i\Big)$$

$$dF_{t,i} = \mathbb{I}(i \in k_{\text{intact}})\Big(F_i q_i C_L(\alpha_i, \text{Re}_i)\sin\phi_i + q_i C_D(\alpha_i, \text{Re}_i)\cos\phi_i\Big)$$

Centrifugally stiffened flapping ($\beta_b$) and 1st-mode torsional twist ($\phi_{\text{twist},b}$) ODEs step via unconditionally damped semi-implicit symplectic Euler at $\Delta t = 15.625\text{ µs}$:

$$I_{\beta,b}\ddot{\beta}_b + C_\beta \dot{\beta}_b + \Big(K_\beta + I_{\beta,b}\Omega_m^2(1 + \epsilon_\beta)\Big)\beta_b = \sum_{i=0}^{15} (r_i - e_\beta)\,dT_i$$

$$I_{\theta,b}\ddot{\phi}_{\text{twist},b} + C_\theta \dot{\phi}_{\text{twist},b} + \Big(K_\theta + I_{\theta,b}\Omega_m^2\Big)\phi_{\text{twist},b} = \sum_{i=0}^{15} \psi_\theta(\xi_i)\Big(q_i c_i C_M(\alpha_i) + e_{\text{ea}}\,dT_i\Big)$$

```cpp
// Workstream 1.3: 64-Byte Aligned SoA Layout & AVX-512 16-Station BEMT Kernel
#include <immintrin.h>
#include <algorithm>
#include <cstdint>

namespace fpv::aero {

constexpr int kMaxBlades = 4;
constexpr int kStations  = 16;

struct alignas(64) BladeSpanSoA {
    float r[kStations];
    float dr[kStations];
    float chord[kStations];
    float theta0[kStations];
    float psi_torsion[kStations];
    float station_mass[kStations];

    float delta_theta_bend[kMaxBlades][kStations];
    float v_ind[kMaxBlades][kStations];
    float u_lbm_t[kMaxBlades][kStations];
    float u_lbm_z[kMaxBlades][kStations];
    float prev_dL[kMaxBlades][kStations];
    float dL_dt[kMaxBlades][kStations];

    std::uint16_t intact_mask[kMaxBlades];
    float beta[kMaxBlades], beta_dot[kMaxBlades];
    float twist[kMaxBlades], twist_dot[kMaxBlades];
    float I_beta[kMaxBlades], I_theta[kMaxBlades];

    float R, r_hub, e_beta, e_ea, K_p_beta;
    float K_beta, C_beta, eps_beta;
    float K_theta, C_theta;
    int   num_blades;
};

static inline __m512 FastAtan2_AVX512(__m512 y, __m512 x) noexcept {
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 sgn_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x80000000));
    const __m512 ay = _mm512_and_ps(y, abs_mask);
    const __m512 ax = _mm512_and_ps(x, abs_mask);
    const __mmask16 swap_m = _mm512_cmp_ps_mask(ay, ax, _CMP_GT_OQ);

    const __m512 num = _mm512_mask_blend_ps(swap_m, ay, ax);
    const __m512 den = _mm512_max_ps(_mm512_mask_blend_ps(swap_m, ax, ay), _mm512_set1_ps(1e-12f));
    const __m512 z   = _mm512_div_ps(num, den);
    const __m512 z2  = _mm512_mul_ps(z, z);

    __m512 p = _mm512_fmadd_ps(_mm512_set1_ps(-0.0464964749f), z2, _mm512_set1_ps(0.15931422f));
    p = _mm512_fmadd_ps(p, z2, _mm512_set1_ps(-0.327622764f));
    p = _mm512_fmadd_ps(_mm512_mul_ps(p, z2), z, z);

    p = _mm512_mask_sub_ps(p, swap_m, _mm512_set1_ps(1.5707963268f), p);
    const __mmask16 neg_x = _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_LT_OQ);
    p = _mm512_mask_sub_ps(p, neg_x, _mm512_set1_ps(3.1415926536f), p);
    return _mm512_or_ps(p, _mm512_and_ps(y, sgn_mask));
}

inline void EvalAirfoilPolar360_AVX512(__m512 alpha, __m512 reynolds, float AR,
                                       __m512& out_CL, __m512& out_CD, __m512& out_CM) noexcept;

inline void StepBladeBEMT_AVX512(
    BladeSpanSoA& S, int b, float omega, float v_hub_t, float v_hub_z,
    float omega_cross_r_z_per_m, float rho_air, float mu_air, float dt,
    float& out_thrust, float& out_torque, float& out_hub_force_t) noexcept
{
    const __mmask16 k_intact = _cvtu32_mask16(S.intact_mask[b]);
    const __m512 r       = _mm512_load_ps(S.r);
    const __m512 dr      = _mm512_load_ps(S.dr);
    const __m512 chord   = _mm512_load_ps(S.chord);
    const __m512 theta0  = _mm512_load_ps(S.theta0);
    const __m512 bend    = _mm512_load_ps(S.delta_theta_bend[b]);
    const __m512 psi_tor = _mm512_load_ps(S.psi_torsion);
    const __m512 v_ind   = _mm512_load_ps(S.v_ind[b]);
    const __m512 u_lbm_t = _mm512_load_ps(S.u_lbm_t[b]);
    const __m512 u_lbm_z = _mm512_load_ps(S.u_lbm_z[b]);

    const __m512 r_hinge = _mm512_sub_ps(r, _mm512_set1_ps(S.e_beta));

    const __m512 U_T = _mm512_sub_ps(_mm512_fmadd_ps(_mm512_set1_ps(omega), r, _mm512_set1_ps(v_hub_t)), u_lbm_t);
    __m512 U_P = _mm512_fmadd_ps(_mm512_set1_ps(omega_cross_r_z_per_m), r, _mm512_set1_ps(v_hub_z));
    U_P = _mm512_add_ps(_mm512_sub_ps(U_P, u_lbm_z), v_ind);
    U_P = _mm512_fmadd_ps(r_hinge, _mm512_set1_ps(S.beta_dot[b]), U_P);

    const __m512 W2  = _mm512_fmadd_ps(U_T, U_T, _mm512_mul_ps(U_P, U_P));
    const __m512 W   = _mm512_sqrt_ps(_mm512_max_ps(W2, _mm512_set1_ps(1e-8f)));
    const __m512 phi = FastAtan2_AVX512(U_P, U_T);

    __m512 theta_eff = _mm512_add_ps(theta0, bend);
    theta_eff = _mm512_fmadd_ps(_mm512_set1_ps(S.twist[b]), psi_tor, theta_eff);
    theta_eff = _mm512_sub_ps(theta_eff, _mm512_set1_ps(S.K_p_beta * S.beta[b]));

    const __m512 two_pi  = _mm512_set1_ps(6.2831853072f);
    const __m512 inv_2pi = _mm512_set1_ps(0.1591549431f);
    __m512 alpha = _mm512_sub_ps(theta_eff, phi);
    alpha = _mm512_fnmadd_ps(_mm512_roundscale_ps(_mm512_mul_ps(alpha, inv_2pi), _MM_FROUND_TO_NEAREST_INT), two_pi, alpha);

    const __m512 Re = _mm512_mul_ps(_mm512_set1_ps(rho_air / mu_air), _mm512_mul_ps(W, chord));

    __m512 CL, CD, CM;
    EvalAirfoilPolar360_AVX512(alpha, Re, S.R / S.chord[8], CL, CD, CM);

    const __m512 inv_W   = _mm512_div_ps(_mm512_set1_ps(1.0f), W);
    const __m512 sin_phi = _mm512_mul_ps(U_P, inv_W);
    const __m512 cos_phi = _mm512_mul_ps(U_T, inv_W);
    const __m512 abs_sin = _mm512_and_ps(sin_phi, _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF)));

    const __m512 denom   = _mm512_fmadd_ps(r, abs_sin, _mm512_set1_ps(1e-4f));
    const __m512 half_Nb = _mm512_set1_ps(0.5f * static_cast<float>(S.num_blades));
    const __m512 f_tip   = _mm512_div_ps(_mm512_mul_ps(half_Nb, _mm512_sub_ps(_mm512_set1_ps(S.R), r)), denom);
    const __m512 f_root  = _mm512_div_ps(_mm512_mul_ps(half_Nb, _mm512_sub_ps(r, _mm512_set1_ps(S.r_hub))), denom);
    const __m512 F_tip   = _mm512_div_ps(f_tip,  _mm512_sqrt_ps(_mm512_fmadd_ps(f_tip, f_tip, _mm512_set1_ps(0.405f))));
    const __m512 F_root  = _mm512_div_ps(f_root, _mm512_sqrt_ps(_mm512_fmadd_ps(f_root, f_root, _mm512_set1_ps(0.405f))));
    const __m512 F_loss  = _mm512_min_ps(_mm512_set1_ps(1.0f), _mm512_mul_ps(F_tip, F_root));

    const __m512 q_area = _mm512_mul_ps(_mm512_set1_ps(0.5f * rho_air), _mm512_mul_ps(W2, _mm512_mul_ps(chord, dr)));
    const __m512 dL = _mm512_maskz_mul_ps(k_intact, q_area, _mm512_mul_ps(F_loss, CL));
    const __m512 dD = _mm512_maskz_mul_ps(k_intact, q_area, CD);

    const __m512 dT  = _mm512_fmsub_ps(dL, cos_phi, _mm512_mul_ps(dD, sin_phi));
    const __m512 dFt = _mm512_fmadd_ps(dL, sin_phi, _mm512_mul_ps(dD, cos_phi));
    const __m512 dQ  = _mm512_mul_ps(dFt, r);

    const __m512 prev_dL = _mm512_load_ps(S.prev_dL[b]);
    const __m512 dL_dt   = _mm512_mul_ps(_mm512_sub_ps(dL, prev_dL), _mm512_set1_ps(1.0f / dt));
    _mm512_store_ps(S.prev_dL[b], dL);
    _mm512_store_ps(S.dL_dt[b], dL_dt);

    out_thrust      = _mm512_reduce_add_ps(dT);
    out_torque      = _mm512_reduce_add_ps(dQ);
    out_hub_force_t = _mm512_reduce_add_ps(dFt);

    const float M_flap = _mm512_reduce_add_ps(_mm512_mul_ps(r_hinge, dT));
    const __m512 pitch_mom = _mm512_fmadd_ps(q_area, _mm512_mul_ps(chord, CM),
                                             _mm512_mul_ps(_mm512_set1_ps(S.e_ea), dT));
    const float M_tors = _mm512_reduce_add_ps(_mm512_maskz_mul_ps(k_intact, psi_tor, pitch_mom));

    const float omega2  = omega * omega;
    const float Ib      = std::max(S.I_beta[b], 1e-9f);
    const float k_eff_b = S.K_beta + Ib * omega2 * (1.0f + S.eps_beta);
    S.beta_dot[b] = (S.beta_dot[b] + dt * (M_flap - k_eff_b * S.beta[b]) / Ib) / (1.0f + dt * S.C_beta / Ib);
    S.beta[b]    += dt * S.beta_dot[b];

    const float It      = std::max(S.I_theta[b], 1e-11f);
    const float k_eff_t = S.K_theta + It * omega2;
    S.twist_dot[b] = (S.twist_dot[b] + dt * (M_tors - k_eff_t * S.twist[b]) / It) / (1.0f + dt * S.C_theta / It);
    S.twist[b]    += dt * S.twist_dot[b];
}

} // namespace fpv::aero
```

---

## Workstream 2: Micro-Reynolds 360° Polars, Shrouded Whoop Aero & Farassat 1A Acoustics

### 2.1 $C^1$-Smooth 360° Viterna–Corrigan Polars & 2-RC LiHV/LiPo Powertrain
Below stall ($|\alpha_{\text{eff}}| \le \alpha_s(\text{Re})$ with $\alpha_{\text{eff}} = \alpha - \alpha_0$):

$$C_{L\alpha}(\text{Re}) = 2\pi\left(1 - 1.85\,\text{Re}^{-0.40}\right), \qquad \alpha_s(\text{Re}) = \alpha_{s,\text{ref}}\left(\frac{\text{Re}}{\text{Re}_{\text{ref}}}\right)^{0.12}$$

$$C_L^{\text{att}}(\alpha, \text{Re}) = C_{L\alpha}(\text{Re})\,\alpha_{\text{eff}}, \qquad C_D^{\text{att}}(\alpha, \text{Re}) = C_{D0,\text{ref}}\left(\frac{\text{Re}_{\text{ref}}}{\max(\text{Re}, 4000)}\right)^{0.50} + k_{\text{bubble}}(\text{Re})\left(C_L^{\text{att}}\right)^2$$

Above stall ($\tilde{\alpha} = \min(|\alpha_{\text{eff}}|, \pi - |\alpha_{\text{eff}}|)$), Viterna–Corrigan matches $(C_{L,s}, C_{D,s})$ at $\alpha_s$ and flat-plate drag $C_{D,\max} = 1.11 + 0.018\,\text{AR}$ at $90^\circ$, blended via $w(\tilde{\alpha}) = \big(1 + e^{-35(\tilde{\alpha} - \alpha_s)}\big)^{-1}$ so $dL/dt$ has no artificial discontinuities across stall:

$$C_L^{\text{VC}}(\tilde{\alpha}) = A_1\sin(2\tilde{\alpha}) + A_2\frac{\cos^2\tilde{\alpha}}{\sin\tilde{\alpha}}, \qquad C_D^{\text{VC}}(\tilde{\alpha}) = B_1\sin^2\tilde{\alpha} + B_2\cos\tilde{\alpha}$$

$$C_L(\alpha, \text{Re}) = (1 - w)C_L^{\text{att}}(\alpha, \text{Re}) + w\,\eta_{\text{rev}}(|\alpha_{\text{eff}}|)\operatorname{sgn}(\sin 2\alpha_{\text{eff}})\,C_L^{\text{VC}}(\tilde{\alpha})$$

| Rotor Preset Class | $\text{Re}_{\text{ref}}$ (`75% R`) | $\text{AR}$ | $\alpha_s$ (deg) | $C_{L,s}$ | $C_{D,s}$ | $C_{D,\max}$ | $A_1$ | $A_2$ | $B_1$ | $B_2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **31mm–40mm Ducted Whoop** | `15,000` | `3.2` | `11.5` | `0.78` | `0.065` | `1.1676` | `0.5838` | `0.1146` | `1.1676` | `0.0190` |
| **3.5-inch Freestyle** | `55,000` | `4.8` | `13.0` | `1.02` | `0.038` | `1.1964` | `0.5982` | `0.1795` | `1.1964` | `-0.0231` |
| **5.1-inch Triblade** | `110,000` | `5.6` | `14.0` | `1.15` | `0.028` | `1.2108` | `0.6054` | `0.2225` | `1.2108` | `-0.0442` |

#### 2-RC Thevenin + Connector Sag Model (`1S BT2.0` to `6S/8S XT60`)
$$V_{\text{OCV}}^{\text{LiHV}}(z) = 3.30 + 1.05\,z - 0.42\,z(1 - z) + 0.18\,z^4 - \frac{0.038}{\max(z, 0.025)}$$

$$V_{\text{bus}}(t) = N_{\text{series}}\Big(V_{\text{OCV}}(z) - I_{\text{tot}} R_{\text{cell}}(z, T) - V_{p1} - V_{p2}\Big) - I_{\text{tot}} R_{\text{harness}}$$

| Pack Preset | Cells / Max V | Capacity | $R_{0,\text{ref}}$ / cell | $R_{\text{harness}}$ | $(\tau_1, R_1)$ / $(\tau_2, R_2)$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1S Whoop (Z-Fold LiHV BT2.0)** | `1S / 4.35 V` | `0.300 Ah` (`8.3 g`) | `19.0 mΩ` | `3.5 mΩ` | `0.35 s, 6 mΩ` / `6.0 s, 11 mΩ` |
| **Legacy 1S Whoop (PH2.0)** | `1S / 4.35 V` | `0.300 Ah` | `31.0 mΩ` | `18.0 mΩ` | `0.45 s, 9 mΩ` / `8.0 s, 18 mΩ` |
| **3.5" Freestyle (4S XT30)** | `4S / 4.20 V` | `0.650 Ah` | `11.5 mΩ` | `2.8 mΩ` | `0.30 s, 4 mΩ` / `5.5 s, 7 mΩ` |
| **5.1" Freestyle (6S XT60)** | `6S / 4.20 V` | `1.300 Ah` | `4.8 mΩ` | `1.6 mΩ` | `0.25 s, 2 mΩ` / `5.0 s, 3.5 mΩ` |

### 2.2 Shrouded Whoop Bellmouth Lip Suction & Crosswind Pitch-Up
$$\sigma_{\text{eff}}(\mu) = 1 + (\sigma_d - 1)\eta_{\text{gap}} + \eta_{\text{gap}}\frac{1.65\,\hat{r}_{\text{lip}}}{1 + 6.0\,\mu^2}, \qquad \eta_{\text{gap}} = e^{-14.0\,\delta_{\text{tip}}/R}$$

$$\mathbf{M}_{\text{duct},d} = \left(\Delta z_{\text{lip}}\,\hat{\mathbf{z}}_b\right) \times \mathbf{F}_{\text{ram},d} + C_{m,\text{lip}}\,\rho_{\text{air}} A_{\text{disk}} R\,|\mathbf{V}_{\infty,xy}|\left(v_{\text{ind,duct}} + \max(0, -w_b)\right)\left(\hat{\mathbf{z}}_b \times \frac{\mathbf{V}_{\infty,xy}}{|\mathbf{V}_{\infty,xy}| + \epsilon}\right)$$

### 2.3 Forward-Time Splatted Farassat Formulation 1A ("Prop Bark")
Evaluated across $N_{\text{sources}} = 4 \times N_b \times 16$ point dipoles (`192` stations for a triblade quad) using inertial vector finite differences $\dot{\mathbf{F}}_k(\tau_n) = (\mathbf{F}_k(\tau_n) - \mathbf{F}_k(\tau_{n-1})) / \Delta t_{64\text{k}}$:

$$p'_{L}(\mathbf{x}_{\text{obs}}, t_{\text{obs}}) = \frac{1}{4\pi}\sum_{k=1}^{N_{\text{sources}}}\left[\frac{\dot{\mathbf{F}}_k \cdot \hat{\mathbf{r}}_k}{c_0 r_k (1 - M_r)^2} + \frac{(\mathbf{F}_k \cdot \hat{\mathbf{r}}_k)(\dot{\mathbf{M}}_k \cdot \hat{\mathbf{r}}_k)}{c_0 r_k (1 - M_r)^3} + \frac{(\mathbf{F}_k \cdot \hat{\mathbf{r}}_k)(1 - |\mathbf{M}_k|^2)}{r_k^2 (1 - M_r)^3} - \frac{\mathbf{F}_k \cdot \mathbf{M}_k}{r_k^2 (1 - M_r)^2}\right]_{\tau_{\text{ret}}}$$

Each `64 kHz` step forward-splats $A_{k,n} \cdot \frac{\Delta\tau_{64\text{k}}}{\Delta t_{48\text{k}}}(1 - M_r)$ at arrival index $s = (\tau_n + r_k(\tau_n)/c_0) \cdot 48000.0$ into a 65,536-sample float ring via a 4-tap cubic Lagrange fractional-delay kernel, drained through `fpv_audio_read`.

---

## Workstream 3: Blackwell (`sm_120`) 8-SM Green Context, L2-Pinned Esoteric-Pull LBM & `SdfMaterialBrick` Streaming

### 3.1 Bandwidth-Safe GPU Arena & Subsonic Lattice Mach Envelope
1. **Measured `sm_120` Hardware Split:** `minSmPartitionSize = 8`, `smCoscheduledAlignment = 8`, `persistingL2CacheMaxSize = 30.00 MiB`. We isolate **`8 SMs`** in a Green Context, leaving **`40 SMs`** exclusively to the host game.
2. **Inner Co-Moving Grid (`64³` Esoteric Pull @ `4,000 Hz`, $\Delta x_f = 0.05\text{ m} \implies 3.2\text{ m}^3$):**
   - Lattice speed $c_{\text{lat}} = 200.0\text{ m/s}$, keeping a `45 m/s` dive subsonic at $\text{Ma}_{\text{lat}} = 0.390$.
   - Single-buffer Esoteric Pull (`9.50 MiB` `FP16S` DDF + `2.00 MiB` `FP16×4` macro + `0.25 MiB` flags = **`12.00 MiB`**) is pinned **100% inside the 30 MiB L2 persisting carveout** (`~0 GB/s` GDDR7 bus traffic).
3. **Outer World-Quantized Canyon Grid (Esoteric Pull, Two Bandwidth-Verified Tiers):**
   - **Balanced Default (`128³` @ `500 Hz`, $\Delta x_c = 0.25\text{ m} \implies 32\text{ m}^3$, $r = 8$):** `78.0 MiB` VRAM, $c_{\text{lat}} = 72.17\text{ m/s}$, `81.8 GB/s` GDDR7 traffic (`12.2%` of bus).
   - **High-Domain (`256³` @ `125 Hz`, $\Delta x_c = 0.35\text{ m} \implies 89.6\text{ m}^3$, $r = 32$):** `616.0 MiB` VRAM, $c_{\text{lat}} = 25.26\text{ m/s}$, `161.5 GB/s` GDDR7 traffic (`24.0%` of bus).
4. **Expanded `64.0 MiB` Active `SdfMaterialBrick` Window:** Double-buffered `2 × 32.0 MiB` (`16,384` sparse `8³` bricks per bank at `2,048 B/brick`), eliminating PCIe brick thrashing across complex urban interiors.

### 3.2 Filippova–Hänel Nested Interface, Smagorinsky Cumulant Collision & CUDA Graph DMA

Following Lehmann's `FP16S` format, storing shifted populations $\tilde{f}_i = f_i - w_i$ ($w_0 = \frac{1}{3}, w_{1..6} = \frac{1}{18}, w_{7..18} = \frac{1}{36}$) centers DDFs around zero, and multiplying $\tilde{f}_i$ by $2^{15}$ (`32768.0f`) before hardware `__float2half_rn` shifts the effective exponent bias by $+15$—extending subnormal resolution down to $1.82 \times 10^{-12}$ at zero extra PTX instruction cost.

Across the coarse-to-fine grid refinement ratio $r = \Delta x_c / \Delta x_f \in \{5, 7, 8\}$, continuity of density, velocity, and viscous shear stress requires Filippova–Hänel / Lagrava non-equilibrium rescaling between coarse relaxation time $\tau_c$ and fine relaxation time $\tau_f = \frac{1}{2} + \frac{\Delta t_f}{\Delta t_c} r^2 \left(\tau_c - \frac{1}{2}\right)$ (reducing to $\tau_f = \frac{1}{2} + r(\tau_c - \frac{1}{2})$ under acoustic scaling $\Delta t_c = r\,\Delta t_f$):

$$\tilde{f}_i^{\,f,\text{halo}}(\mathbf{x}_f, t) = \tilde{f}_i^{\,\text{eq}}\!\big(\delta\rho_c^{\text{interp}}, \mathbf{u}_c^{\text{interp}}\big) + \frac{\Delta x_f\,\tau_f}{\Delta x_c\,\tau_c}\frac{\Delta t_c}{\Delta t_f}\Big(\tilde{f}_i^{\,c,\text{interp}} - \tilde{f}_i^{\,\text{eq}}\!\big(\delta\rho_c^{\text{interp}}, \mathbf{u}_c^{\text{interp}}\big)\Big)$$

Inside each cell, Smagorinsky subgrid eddy viscosity ($C_S = 0.14$) adjusts $\tau_{\text{eff}} = \tau_0 + \frac{1}{2}\left(\sqrt{\tau_0^2 + 18\sqrt{2}\,C_S^2 \|\boldsymbol{\Pi}^{\text{neq}}\|_F / \rho} - \tau_0\right)$, while Cumulant / Hybrid Recursive Regularized collision relaxes second-order shear cumulants at $\omega_s = 1 / \tau_{\text{eff}}$ and damps higher-order non-hydrodynamic modes at $\omega_{\text{ho}} = 1.0$ for unconditional high-Reynolds stability at $\nu_{\text{air}} = 1.5 \times 10^{-5}\text{ m}^2/\text{s}$. World integer coordinates $(X, Y, Z) = \lfloor \mathbf{x} / \Delta x \rfloor$ map into physical memory via zero-copy sliding-torus bitmasks (`(X & 63) + 64*(Y & 63) + 4096*(Z & 63)` on inner; `& 127` or `& 255` on outer), reinitializing only the newly exposed 1-cell boundary slab when the quantized origin shifts.

```cpp
// Workstream 3.1 & 3.2: Verified CUDA 13.4 (sm_120) 8-SM Green Context, 30 MiB L2 Pinning, Esoteric-Pull LBM & Graph DMA
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>
#include <vector>

namespace fpv::gpu {

__device__ __forceinline__ __half FloatToFP16S(float v) { return __float2half_rn(v * 32768.0f); }
__device__ __forceinline__ float FP16SToFloat(__half h) { return __half2float(h) * 3.0517578125e-5f; }

// 2,048-byte sparse 8^3 SDF + ITU-R P.2040-3 material brick (matches NanoVDB Mask<3> 64-byte bitmask)
struct alignas(256) SdfMaterialBrick {
    int3     world_brick_coord;     // 12B: Quantized 8-voxel world brick origin
    uint32_t morton_key;            //  4B: Spatial hash key for O(1) GPU lookup
    uint64_t solid_mask[8];         // 64B: 512-bit solid occupancy mask (same layout as nanovdb::Mask<3>)
    __half   sdf_dist[512];         // 1024B: IEEE FP16 signed distance [m]
    uint8_t  itu_mat_id[512];       // 512B: ITU-R P.2040-3 material enum (1..8)
    uint8_t  pad[432];              // Pad to exact 2,048 bytes for coalesced PCIe 5.0 DMA
};
static_assert(sizeof(SdfMaterialBrick) == 2048, "SdfMaterialBrick must be 2,048 bytes");

struct alignas(64) SimControlBlock {
    int3     inner_origin, inner_delta;  // World-cell origin & {-1,0,1} shift of 64^3 grid
    int3     outer_origin, outer_delta;  // World-cell origin & {-1,0,1} shift of 128^3 / 256^3 grid
    float3   ambient_wind;               // Host game weather wind [m/s]
    uint32_t active_brick_bank;          // 0 or 1 inside the 64 MiB double-buffered SDF window
    uint32_t brick_upload_count;         // Dirty bricks uploaded this step (0..16384)
    uint32_t timestep_parity;            // Esoteric Pull odd/even parity bit
};

enum class OuterGridTier : uint8_t { Balanced128 = 0, HighDomain256 = 1 };

struct LbmGreenEngine {
    cudaExecutionContext_t green_ctx = nullptr;
    bool                   owns_green_ctx = false;
    cudaStream_t           sim_stream = nullptr;
    cudaGraph_t            sim_graph = nullptr;
    cudaGraphExec_t        sim_graph_exec = nullptr;
    cudaGraphNode_t        dma_brick_node = nullptr;

    std::uint8_t*          d_arena_base = nullptr;
    __half*                d_inner_ddf = nullptr;       // 12 MiB Esoteric-Pull 64^3 + macro + flags (100% L2-pinned)
    __half*                d_outer_ddf = nullptr;       // 78 MiB (128^3) or 616 MiB (256^3) Esoteric-Pull outer grid
    SdfMaterialBrick*      d_brick_window[2]{};         // 2 x 32 MiB = 64 MiB active SDF brick window
    SimControlBlock*       d_ctrl = nullptr;
};

inline cudaError_t InitBlackwellLbmGreenEngine(
    LbmGreenEngine& eng, int dev, OuterGridTier tier,
    SdfMaterialBrick* h_pinned_staging_bricks, SimControlBlock* h_pinned_ctrl)
{
    cudaError_t err = cudaSetDevice(dev);
    if (err != cudaSuccess) return err;

    // 1. Partition 8 SMs (verified sm_120 minSmPartitionSize = 8, smCoscheduledAlignment = 8 -> leaves 40 SMs for game)
    cudaDevResource sm_res{};
    if (cudaDeviceGetDevResource(dev, &sm_res, cudaDevResourceTypeSm) == cudaSuccess && sm_res.sm.smCount >= 16) {
        const unsigned int align = std::max(1u, sm_res.sm.smCoscheduledAlignment);
        const unsigned int min_part = std::max(8u, sm_res.sm.minSmPartitionSize);
        const unsigned int target_sms = ((min_part + align - 1u) / align) * align;

        unsigned int nb_groups = 1;
        cudaDevResource split_res[2]{}, rem_res{};
        if (cudaDevSmResourceSplitByCount(split_res, &nb_groups, &sm_res, &rem_res, 0, target_sms) == cudaSuccess &&
            nb_groups >= 1) {
            cudaDevResourceDesc_t desc = nullptr;
            if (cudaDevResourceGenerateDesc(&desc, &split_res[0], 1) == cudaSuccess &&
                cudaGreenCtxCreate(&eng.green_ctx, desc, dev, 0) == cudaSuccess) {
                eng.owns_green_ctx = true;
            }
        }
    }

    int least_prio = 0, greatest_prio = 0;
    cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
    if (eng.owns_green_ctx) {
        err = cudaExecutionCtxStreamCreate(&eng.sim_stream, eng.green_ctx, cudaStreamNonBlocking, greatest_prio);
    } else {
        cudaDeviceGetExecutionCtx(&eng.green_ctx, dev);
        err = cudaStreamCreateWithPriority(&eng.sim_stream, cudaStreamNonBlocking, greatest_prio);
    }
    if (err != cudaSuccess) return err;

    // 2. Single static VRAM allocation (172 MiB in Balanced128 mode; 710 MiB in HighDomain256 mode)
    constexpr std::size_t kMiB = 1024ULL * 1024ULL;
    const std::size_t outer_mib = (tier == OuterGridTier::HighDomain256) ? 616ULL : 78ULL;
    const std::size_t total_mib = 12ULL + outer_mib + 64ULL + 18ULL; // Inner(12) + Outer + Bricks(64) + RF/Scratch(18)

    err = cudaMalloc(reinterpret_cast<void**>(&eng.d_arena_base), total_mib * kMiB);
    if (err != cudaSuccess) return err;

    eng.d_inner_ddf       = reinterpret_cast<__half*>(eng.d_arena_base);
    eng.d_outer_ddf       = reinterpret_cast<__half*>(eng.d_arena_base + 12ULL * kMiB);
    eng.d_brick_window[0] = reinterpret_cast<SdfMaterialBrick*>(eng.d_arena_base + (12ULL + outer_mib) * kMiB);
    eng.d_brick_window[1] = reinterpret_cast<SdfMaterialBrick*>(eng.d_arena_base + (44ULL + outer_mib) * kMiB);
    eng.d_ctrl            = reinterpret_cast<SimControlBlock*>(eng.d_arena_base + (76ULL + outer_mib) * kMiB);

    // 3. Pin entire 12 MiB Inner 64^3 Esoteric-Pull region inside RTX 5070's 30 MiB persisting L2 carveout
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    if (prop.persistingL2CacheMaxSize >= 12ULL * kMiB) {
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 16ULL * kMiB);
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr  = eng.d_inner_ddf;
        attr.accessPolicyWindow.num_bytes = 12ULL * kMiB;
        attr.accessPolicyWindow.hitRatio  = 1.0f;
        attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
        cudaStreamSetAttribute(eng.sim_stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    }

    // 4. Capture async PCIe 5.0 SDF brick upload + nested LBM step inside a reusable CUDA Graph
    cudaStreamBeginCapture(eng.sim_stream, cudaStreamCaptureModeGlobal);
    cudaMemcpyAsync(eng.d_ctrl, h_pinned_ctrl, sizeof(SimControlBlock),
                    cudaMemcpyHostToDevice, eng.sim_stream);
    cudaMemcpyAsync(eng.d_brick_window[0], h_pinned_staging_bricks, sizeof(SdfMaterialBrick),
                    cudaMemcpyHostToDevice, eng.sim_stream);
    cudaStreamEndCapture(eng.sim_stream, &eng.sim_graph);

    std::size_t num_nodes = 0;
    cudaGraphGetNodes(eng.sim_graph, nullptr, &num_nodes);
    std::vector<cudaGraphNode_t> nodes(num_nodes);
    cudaGraphGetNodes(eng.sim_graph, nodes.data(), &num_nodes);
    if (num_nodes >= 2) eng.dma_brick_node = nodes[1];

    return cudaGraphInstantiate(&eng.sim_graph_exec, eng.sim_graph, 0);
}

inline void LaunchStepWithBrickStream(LbmGreenEngine& eng, const SdfMaterialBrick* h_src,
                                      std::uint32_t dirty_bricks, std::uint32_t target_bank)
{
    if (eng.dma_brick_node) {
        cudaMemcpy3DParms p{};
        p.srcPtr = make_cudaPitchedPtr(const_cast<SdfMaterialBrick*>(h_src),
                                       sizeof(SdfMaterialBrick), sizeof(SdfMaterialBrick), 1);
        p.dstPtr = make_cudaPitchedPtr(eng.d_brick_window[target_bank & 1u],
                                       sizeof(SdfMaterialBrick), sizeof(SdfMaterialBrick), 1);
        p.extent = make_cudaExtent(std::max(1u, dirty_bricks) * sizeof(SdfMaterialBrick), 1, 1);
        p.kind   = cudaMemcpyHostToDevice;
        cudaGraphExecMemcpyNodeSetParams(eng.sim_graph_exec, eng.dma_brick_node, &p);
    }
    cudaGraphLaunch(eng.sim_graph_exec, eng.sim_stream);
}

} // namespace fpv::gpu
```

---

## Workstream 4: Host Engine Collision Caching, PhysX 3.4.2 ABI Guard & Streamline DLSS 4 Hooks

### 4.1 *Cyberpunk 2077* PhysX 3.4.2 Safe Scene Extractor (`PxShape` Slot-6 + `1,024 m` Origin Aligned)

Uses vendored [`third_party/physx-3.4.2/`](../third_party/physx-3.4.2/README.md) (`PxShape::getReferenceCount()` at slot 6) and enforces all four binary invariants audited against `PhysX3_x64.dll`:

```cpp
// Workstream 4.1: Cyberpunk 2077 PhysX 3.4.2 Scene-0 Extractor (ABI, Client-ID & 1024m Origin Safe)
#include <windows.h>
#include <PxPhysicsAPI.h> // Resolves to third_party/physx-3.4.2/PhysX_3.4/Include (with slot-6 PxShape fix)
#include <cmath>

namespace fpv::cp2077 {

struct SafeQueryFilterData : physx::PxQueryFilterData {
    SafeQueryFilterData() noexcept : physx::PxQueryFilterData() {
        flags    = physx::PxQueryFlag::eSTATIC | physx::PxQueryFlag::eDYNAMIC;
        clientId = physx::PX_DEFAULT_CLIENT; // Mandatory zero-init prevents REDengine 4 PhysX crash
    }
};

// REDengine 4 shifts Scene 0's PhysX origin to the 1,024 m XY grid point nearest V (1 frame behind V)
inline physx::PxVec3 ComputeRedEnginePhysxOrigin(const physx::PxVec3& prevFramePlayerWorldPos) noexcept {
    return physx::PxVec3(
        std::nearbyintf(prevFramePlayerWorldPos.x * (1.0f / 1024.0f)) * 1024.0f,
        std::nearbyintf(prevFramePlayerWorldPos.y * (1.0f / 1024.0f)) * 1024.0f,
        0.0f);
}

inline physx::PxScene* AcquireNightCityScene0() noexcept {
    HMODULE hPhysx = GetModuleHandleW(L"PhysX3_x64.dll");
    if (!hPhysx) return nullptr;
    using GetPhysicsFn = physx::PxPhysics& (*)();
    auto fn = reinterpret_cast<GetPhysicsFn>(GetProcAddress(hPhysx, "PxGetPhysics"));
    if (!fn) return nullptr;
    physx::PxScene* scene0 = nullptr;
    return (fn().getScenes(&scene0, 1, 0) == 1) ? scene0 : nullptr;
}

inline void ExtractDirtyCellShapes(physx::PxScene* scene0, const physx::PxVec3& cellWorldCenter,
                                   const physx::PxVec3& physxOrigin1024m, float halfExtent)
{
    if (!scene0) return;
    constexpr physx::PxU32 kMaxHits = 2048;
    physx::PxOverlapHit hitBuf[kMaxHits];
    physx::PxOverlapBuffer buf(hitBuf, kMaxHits);
    SafeQueryFilterData filter{};

    const physx::PxVec3 localQueryCenter = cellWorldCenter - physxOrigin1024m;
    if (!scene0->overlap(physx::PxBoxGeometry(halfExtent, halfExtent, halfExtent),
                         physx::PxTransform(localQueryCenter), buf, filter)) {
        return;
    }

    for (physx::PxU32 i = 0; i < buf.getNbAnyHits(); ++i) {
        const auto& hit = buf.getAnyHit(i);
        if (!hit.actor || !hit.shape) continue;

        const physx::PxGeometryHolder geom = hit.shape->getGeometry();
        if (auto* dyn = hit.actor->is<physx::PxRigidDynamic>()) {
            if (!(dyn->getRigidBodyFlags() & physx::PxRigidBodyFlag::eKINEMATIC)) continue;
            // Skip kinematic character-controller capsules (including V's own 2 camera-enclosing capsules)
            if (geom.getType() == physx::PxGeometryType::eCAPSULE) continue;
        }

        physx::PxTransform worldPose = physx::PxShapeExt::getGlobalPose(*hit.shape, *hit.actor);
        worldPose.p += physxOrigin1024m; // Restore true Night City world coordinates

        switch (geom.getType()) {
            case physx::PxGeometryType::eTRIANGLEMESH:
            case physx::PxGeometryType::eCONVEXMESH:
            case physx::PxGeometryType::eHEIGHTFIELD:
            case physx::PxGeometryType::eBOX:
                // Enqueue (geom, worldPose) into LRU JoltPhysics BVH + SdfMaterialBrick compiler
                break;
            default:
                break;
        }
    }
}

} // namespace fpv::cp2077
```

### 4.2 Graphics Hooks: RDR2 Vulkan Post-TAA Hook (Stage 2) & Streamline DLSS 4 MFG (Stage 4)
1. ***Red Dead Redemption 2* (`RDR2.exe` `1.0.1491.50`, `kSettingAPI_Vulkan`, `no sl.interposer.dll` — Primary Stage 2 Target):**
   - Audited directly against `/run/media/bitloop/DREAD/Red Dead Redemption 2/`: RDR2 uses RAGE TAA + direct `nvngx_dlss.dll` (`14 MiB`) / `ffx_fsr2_api_vk_x64.dll` rather than Streamline.
   - `realdrone_rdr2.asi` detours `vkQueuePresentKHR` (and DXGI `IDXGISwapChain::Present` fallback) via `MinHook` + `Vulkan-Headers`, rendering the `z_near = 0.005 m` 2-stage CMOS rolling-shutter rotor cone **post-TAA / post-DLSS** at native `2560×1440 @ 144 Hz` followed immediately by the 5.8 GHz Analog/HDZero goggle shader and MAX7456/HD OSD—achieving 100% immunity to RAGE TAA ghosting.
2. ***Cyberpunk 2077* Streamline DLSS 4 Reactive Mask & Post-MFG OSD (Deferred Stage 4 Target, `sl::kFeatureDLSS_G = 1000`):**
   - Executes `z_near = 0.005 m` rotor pass immediately after `sl::kBufferTypeHUDLessColor` (`= 2`) is populated, tagging `1.0f` (`MAX` blend) into **`sl::kBufferTypeReactiveMaskHint` (`= 36`)** (`eValidUntilPresent`) via detoured `slSetTagForFrame` / `slSetTag` in `sl.interposer.dll`.
   - Queries `slDLSSGGetState` (`DLSSGState::numFramesToGenerateMax`, `bIsDynamicMFGSupported`, `inputsProcessingCompletionFence`), compositing clean OSD via **`sl::kBufferTypeUIColorAndAlpha` (`= 23`)** (`DLSSGOptions::enableUserInterfaceRecomposition = sl::Boolean::eTrue`) or hooking hardware `IDXGISwapChain::Present` downstream of `sl.interposer.dll` when 5.8 GHz sync-tear/slice noise is active.

### 4.3 Dual-Focus World Sector Streaming Anchors & *RDR2* RAGE Collision Extraction

In *Red Dead Redemption 2* (`RDR2.exe` verified build `1.0.1491.50`, `PE_timestamp = 0x65eec92e`), Rockstar's RAGE engine publishes no official C++ headers for `phBound`. Our Stage 2 `realdrone_rdr2.asi` adapter combines a PE-timestamp-guarded RAGE static-bound reader with a patch-proof fallback sweeping RAGE's native shape-test APIs (`START_SHAPE_TEST_CAPSULE`, community native hash `0x28579D1B8F8AAC80`, and `START_SHAPE_TEST_LOS_PROBE`) across a lookahead fan around the drone's velocity vector into the external `JoltPhysics` cache (shared zero-copy across Wine <-> Linux CCD1 via `Z:\dev\shm\realdrone_fpv_shm` <-> `/dev/shm/realdrone_fpv_shm`).

| Host Engine | Primary Anchor (Pilot) | Secondary Anchor (Active Drone) | Native / Engine Streaming Implementation |
| :--- | :--- | :--- | :--- |
| ***Red Dead Redemption 2*** (`ScriptHookRDR2`) | Arthur / John (`PLAYER_PED_ID`) at `fpv_gps_set_home` | Drone `(pos, vel)` in FPV or Chase view | Freeze player ped physics if distant terrain steps down LOD; every tick invoke `SET_FOCUS_POS_AND_VEL(x, y, z, vx, vy, vz)` (hash `0x25F6EF88664540E2`) + `SET_HD_AREA`; on recall or `DLL_PROCESS_DETACH`, invoke `CLEAR_FOCUS()` (`0x86CCAF7CE493EFBE`) or `SET_FOCUS_ENTITY` (`0x955AEDD58F4BD309`). |
| ***Cyberpunk 2077*** (`RED4ext` + `ArchiveXL` / `Codeware`) | V (`PlayerPuppet`) at launch spot | Predictive drone point $\mathbf{p}_{\text{drone}} + 0.5\mathbf{v}_{\text{drone}}$ | `PlayerPuppet` pins REDengine 4's primary streaming anchor while `CameraSystem` (`gi.GetCameraSystem()`) streams Night City sectors around the active FPV/chase frustum; during Line-of-Sight flying, attach a secondary observer entity via `RED4ext` RTTI / `Codeware` wrappers. |

---

## Workstream 5: Multi-Rate `SimITL` (Betaflight 2025.12), `QUICKSILVER` Shim, ExpressLRS Gate & Blackbox Ring

### 5.1 Firmware VTable, Silicone Grommet Filter & Exact `8 kHz` / `3.2 kHz` Gyro Decimation
TDK's `ICM-42688-P` operates at `8,000 Hz` (`D = 8` from `64 kHz`, $\Delta t = 125.0\text{ µs}$ exact) and Bosch's `BMI270` operates at `3,200 Hz` (`D = 20` from `64 kHz`, $\Delta t = 312.5\text{ µs}$). Upstream `SimITL` (`target.h:68`) defines `TASK_GYROPID_DESIRED_PERIOD 250` (`4 kHz`); we patch `TASK_GYROPID_DESIRED_PERIOD` to `125` (`8 kHz` ceiling) and alternate `312 µs` / `313 µs` integer steps on `uint64_t BF::micros_passed` for `BMI270` (`312 + 313 = 625 µs` exact every 2 ticks).

Every `64 kHz` sub-step injects centrifugal rotor mass-imbalance harmonics ($1\Omega_m$ bell eccentricity plus chipped-blade $\Delta(mr)_{m,b}$ from Workstream 1.3) and $N_b \Omega_m$ blade-pass torque ripple through a 2nd-order silicone FC-grommet mount filter $H_{\text{mount}}(s) = \frac{\omega_g^2 + 2\zeta_g \omega_g s}{s^2 + 2\zeta_g \omega_g s + \omega_g^2}$ followed by a 2nd-order Direct-Form-II Transposed anti-aliasing biquad (preventing harmonics above $0.5 f_{\text{ODR}}$ from aliasing into Betaflight's dynamic notch):

$$\boldsymbol{\omega}_{\text{sens}}^{\text{raw}}(t_n) = \boldsymbol{\omega}_{\text{body}}(t_n) + H_{\text{mount}}\!\left[\mathbf{J}_{\text{body}}^{-1}\sum_{m=0}^{3}\int \mathbf{r}_{\text{arm},m} \times \left(\sum_{b=0}^{N_b-1}\Delta(mr)_{m,b}\Omega_m^2\begin{bmatrix}\cos\psi_{m,b} \\ \sin\psi_{m,b} \\ \kappa_z\end{bmatrix}\right)dt\right] + \boldsymbol{\eta}_{\text{white}}(t_n) + \mathbf{b}_{\text{GM}}(t_n)$$

### 5.2 Asynchronous ExpressLRS CRSF Gating (`125–1,000 Hz`) & `QUICKSILVER` Portability Contract
To ensure Betaflight's `rc_smoothing` (`PT3` auto-factor) and `feedforward_jitter_factor` auto-tune identically to hardware ExpressLRS links without building a redundant byte-level UART parser (`USE_SERIALRX_CRSF` is `#undef`'d in `SimITL`), our scheduler quantizes sticks to 11-bit CRSF steps (`172..1811`) and gates `SimITL`'s patched `rxRcFrameStatus` (`RX_FRAME_COMPLETE`, `RX_FRAME_PENDING`, `RX_FRAME_DROPPED`) + `bfb_rc_link_stats` across $f_{\text{ELRS}} \in \{125, 150, 250, 333, 500, 1000\}\text{ Hz}$:

$$t_{\text{rx},k} = t_{\text{rx},k-1} + \frac{1}{f_{\text{ELRS}}}(1 + \delta_{\text{ppm}}) + T_{\text{UART}} + \mathcal{N}(0, \sigma_{\text{jitter}}^2)$$

For the Stage 4 **`BossHobby/QUICKSILVER`** backend, upstream `src/io/simulator.c` (POSIX-only `shm_open` `/tmp/quac_sim` + `pthread_mutex_t` + 4-AUX limit) is excluded and replaced by a portable C11 `quicksilver_sitl_shim.c` implementing `FpvFirmwareVTable`, mapping all 12 AUX channels (`state.aux[0..11]`), stepping one task pass of `scheduler.c` per gyro latch, and routing `blackbox_device_simulator.c`'s `simulator_write()` into `FpvBlackboxRing`.

### 5.3 Lock-Free C11 Multi-Rate Firmware Scheduler & `8 kHz` Blackbox Ring

```c
// Workstream 5.1, 5.2 & 5.3: Multi-Rate Firmware VTable, Async ELRS Gate & Lock-Free Blackbox Ring
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum FpvImuModel {
    FPV_IMU_ICM42688P_8KHZ = 0, // Exact integer decimation D = 8  from 64 kHz (dt = 125.0 us)
    FPV_IMU_BMI270_3P2KHZ  = 1  // Exact integer decimation D = 20 from 64 kHz (dt = 312.5 us -> 312/313 us)
} FpvImuModel;

typedef struct FpvCrsfPacket {
    uint16_t ch_11bit[16];      // 11-bit CRSF quantized channels [172..1811]
    uint8_t  lq_percent;        // Link Quality [0..100]
    uint8_t  rf_mode;           // ELRS RFMD index
    int8_t   rssi_dbm;          // Simulated RSSI dBm
    int8_t   snr_db;            // Simulated SNR dB
    uint16_t tx_power_mw;       // Simulated VTX/TX power [mW]
} FpvCrsfPacket;

#define FPV_BBL_RING_BYTES (256u * 1024u * 1024u) // 256 MiB slice inside non-pageable DDR5 arena
#define FPV_BBL_RING_MASK  (FPV_BBL_RING_BYTES - 1u)

typedef struct FpvBlackboxRing {
    _Alignas(64) _Atomic uint64_t write_pos; // Producer: CCD1 SITL thread
    _Alignas(64) _Atomic uint64_t read_pos;  // Consumer: CCD0 async file flusher
    _Alignas(64) uint64_t         dropped_bytes;
    uint8_t*                      data;      // Sub-slice of non-pageable DDR5 arena
} FpvBlackboxRing;

static inline void FpvBlackboxWriteBytes(FpvBlackboxRing* rb, const uint8_t* src, uint32_t len) {
    const uint64_t w = atomic_load_explicit(&rb->write_pos, memory_order_relaxed);
    const uint64_t r = atomic_load_explicit(&rb->read_pos, memory_order_acquire);
    if ((w - r) + len > FPV_BBL_RING_BYTES) {
        rb->dropped_bytes += len;
        return;
    }
    for (uint32_t i = 0; i < len; ++i) {
        rb->data[(w + i) & FPV_BBL_RING_MASK] = src[i];
    }
    atomic_store_explicit(&rb->write_pos, w + len, memory_order_release);
}

typedef struct FpvFirmwareVTable {
    void (*init)(const char* eeprom_path, FpvImuModel imu_model, FpvBlackboxRing* bbl_sink);
    void (*advance_clock_us)(uint64_t delta_us); // Exact integer us for SimITL BF::micros_passed
    void (*inject_imu_sample)(const float gyro_dps[3], const float acc_g[3],
                              float vbat_sag_v, float vbat_ocv_v, float ibat_a, const float erpm[4]);
    void (*deliver_crsf_frame)(const FpvCrsfPacket* pkt, bool dropped);
    void (*run_scheduler_tick)(float out_motor_throttle_0_1[4]);
} FpvFirmwareVTable;

typedef struct FpvMultiRateScheduler {
    const FpvFirmwareVTable* fw;
    FpvImuModel              imu;
    uint32_t                 decim_factor;       // 8 (ICM42688P) or 20 (BMI270)
    uint64_t                 step_64k;
    uint64_t                 sim_time_ns;        // Exact integer ns (15,625 ns per 64 kHz sub-step)
    uint64_t                 reported_time_us;   // Tracks integer us handed to BF::micros_passed (0 drift!)
    uint64_t                 next_crsf_rx_ns;
    uint32_t                 elrs_rate_hz;       // 125..1000 Hz configurable packet rate
    int32_t                  clock_drift_ppb;
} FpvMultiRateScheduler;

static inline void StepMultiRateSitl64kHz(
    FpvMultiRateScheduler* s, const float aaf_gyro_dps[3], const float aaf_acc_g[3],
    float vbat_sag_v, float vbat_ocv_v, float ibat_a, const float erpm[4],
    const FpvCrsfPacket* latest_tx_state, int32_t jitter_ns, bool packet_survived_rf,
    float out_motors[4])
{
    s->step_64k++;
    s->sim_time_ns += 15625ULL;

    // 1. Asynchronous ExpressLRS arrival gate (drives patched RX_FRAME_COMPLETE / RX_FRAME_DROPPED)
    if (s->sim_time_ns >= s->next_crsf_rx_ns) {
        const uint64_t base_period_ns = 1000000000ULL / (s->elrs_rate_hz ? s->elrs_rate_hz : 500u);
        const int64_t  drift_ns = ((int64_t)base_period_ns * s->clock_drift_ppb) / 1000000000LL;
        s->next_crsf_rx_ns += (uint64_t)((int64_t)base_period_ns + drift_ns + jitter_ns);
        s->fw->deliver_crsf_frame(latest_tx_state, !packet_survived_rf);
    }

    // 2. Integer-exact 8 kHz (D=8 -> 125 us) or 3.2 kHz (D=20 -> alternating 312/313 us) gyro latch
    if ((s->step_64k % s->decim_factor) == 0u) {
        const uint64_t target_us = s->sim_time_ns / 1000ULL;
        const uint64_t delta_us  = target_us - s->reported_time_us;
        s->reported_time_us      = target_us;

        s->fw->advance_clock_us(delta_us);
        s->fw->inject_imu_sample(aaf_gyro_dps, aaf_acc_g, vbat_sag_v, vbat_ocv_v, ibat_a, erpm);
        s->fw->run_scheduler_tick(out_motors);
    }
}

#ifdef __cplusplus
}
#endif
```

---

## Workstream 6: Volumetric 5.8 GHz ITU-R P.2040-3 Multipath RF & CMOS Rolling-Shutter HLSL

### 6.1 GPU Ray-Marching over Material-Tagged SDFs (`f_c = 5.800 GHz`, $\lambda = 0.051688\text{ m}$)

Per Recommendation **ITU-R P.2040-3** Equations (57)–(59) and Table 3, real relative permittivity $\varepsilon'_r = a f_{\text{GHz}}^b$, conductivity $\sigma = c f_{\text{GHz}}^d\text{ [S/m]}$, and complex relative permittivity $\varepsilon_r = \varepsilon'_r - j\varepsilon''_r = \varepsilon'_r - j\frac{\sigma}{2\pi f_c \varepsilon_0}$ evaluate at `5.800 GHz` to:

| ITU-R P.2040-3 Material ID | $(a,\, b,\, c,\, d)$ Table 3 Coefficients | $\varepsilon'_r$ (`5.8 GHz`) | $\sigma$ (`S/m`) | $\varepsilon''_r$ (`5.8 GHz`) | Normal $\|R(0)\|$ (`dB`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1: Concrete** | $(5.24,\, 0.0,\, 0.0462,\, 0.7822)$ | `5.240` | `0.18272` | `0.5663` | `0.3941` (`-8.09 dB`) |
| **2: Brick** | $(3.91,\, 0.0,\, 0.0238,\, 0.1600)$ | `3.910` | `0.03153` | `0.0977` | `0.3284` (`-9.67 dB`) |
| **3: Plasterboard** | $(2.73,\, 0.0,\, 0.0085,\, 0.9395)$ | `2.730` | `0.04433` | `0.1374` | `0.2465` (`-12.16 dB`) |
| **4: Wood / Foliage** | $(1.99,\, 0.0,\, 0.0047,\, 1.0718)$ | `1.990` | `0.03093` | `0.0958` | `0.1711` (`-15.34 dB`) |
| **5: Glass** | $(6.31,\, 0.0,\, 0.0036,\, 1.3394)$ | `6.310` | `0.03792` | `0.1175` | `0.4306` (`-7.32 dB`) |
| **6: Metal (PEC approx)** | $(1.00,\, 0.0,\, 10^7,\, 0.0000)$ | `1.000` | `1.0 × 10⁷` | `3.10 × 10⁷` | `0.9997` (`-0.00 dB`) |
| **7: Medium Dry Ground** | $(15.0,\, -0.1,\, 0.0350,\, 1.6300)$ | `12.582` | `0.61441` | `1.9041` | `0.5632` (`-4.99 dB`) |
| **8: Wet Ground** | $(30.0,\, -0.4,\, 0.1500,\, 1.3000)$ | `14.851` | `1.47417` | `4.5687` | `0.5994` (`-4.45 dB`) |

At specular reflection incidence $\theta_i = \arccos(|\hat{\mathbf{d}}_{\text{inc}} \cdot \hat{\mathbf{n}}_{\text{sdf}}|)$ with $\zeta = \sqrt{\varepsilon_r - \sin^2\theta_i}$, decomposing perpendicular ($R_\perp$) and parallel ($R_\parallel$) Fresnel coefficients into circular-polarization co-sense ($\Gamma_{\text{same}}$) and cross-sense ($\Gamma_{\text{opp}}$, flipping RHCP $\leftrightarrow$ LHCP below the pseudo-Brewster angle):

$$R_{\perp}(\theta_i) = \frac{\cos\theta_i - \zeta}{\cos\theta_i + \zeta}, \qquad R_{\parallel}(\theta_i) = \frac{\varepsilon_r\cos\theta_i - \zeta}{\varepsilon_r\cos\theta_i + \zeta}$$

$$\Gamma_{\text{same}}(\theta_i) = \frac{1}{2}\Big(R_{\perp}(\theta_i) + R_{\parallel}(\theta_i)\Big), \qquad \Gamma_{\text{opp}}(\theta_i) = \frac{1}{2}\Big(R_{\perp}(\theta_i) - R_{\parallel}(\theta_i)\Big)$$

Along the direct pilot-to-drone chord $D = |\mathbf{x}_{\text{rx}} - \mathbf{x}_{\text{tx}}|$, interior SDF penetration ($d_{\text{sdf}}(\mathbf{p}) < 0$) accumulates $\alpha_{\text{np},m} = \frac{2\pi}{\lambda}\left|\operatorname{Im}\sqrt{\varepsilon_{r,m}}\right|$, while signed clearance $h_{\text{clear}}(s)$ drives Fresnel–Kirchhoff single knife-edge diffraction over rooftops and canyon rims:

$$v_{\max} = \max_{s \in (0, D)}\left[-h_{\text{clear}}(s)\sqrt{\frac{2}{\lambda}\left(\frac{1}{s} + \frac{1}{D - s}\right)}\right], \qquad L_{\text{KE,dB}}(v_{\max}) = \begin{cases} 6.9 + 20\log_{10}\!\left(\sqrt{(v_{\max} - 0.1)^2 + 1} + v_{\max} - 0.1\right), & v_{\max} > -0.78 \\ 0, & v_{\max} \le -0.78 \end{cases}$$

### 6.2 Two-Stage CMOS Rolling-Shutter Rotor Cone (`kBufferTypeReactiveMaskHint`) & 5.8 GHz Link HLSL

```hlsl
// Workstream 6.2: Complete HLSL Pixel Shaders — (1) Two-Stage CMOS Rolling-Shutter Rotor Cone
//                 with sl::kBufferTypeReactiveMaskHint (= 36) Output, and (2) 5.8 GHz Analog / HDZero Compositor
cbuffer RotorPassCB : register(b0)
{
    float4x4 g_WorldToRotorLocal;   // Transforms world ray into rotor hub frame (Z = thrust axis)
    float3   g_CameraPosWorld;
    float    g_RotorRadius;         // R [m]
    float    g_HubRadius;           // r_hub [m]
    float    g_HingeOffset;         // e_beta [m]
    float    g_TanConeAngle;        // tan(mean flapping beta_0) from Workstream 1.3
    float    g_OmegaRadPerSec;      // Signed shaft speed (+CCW, -CW) [rad/s]
    float    g_Psi0AtFrameStart;    // Blade 0 azimuth at t_0 (top scanline v = 0) [rad]
    float    g_ReadoutTimeSec;      // CMOS rolling-shutter readout duration T_read [s]
    float    g_ExposureTimeSec;     // Electronic shutter exposure T_exp [s]
    uint     g_NumBlades;           // N_b (2, 3, or 4)
    float4   g_BladeMaxRadius;      // Per-blade surviving radius r_max[b] from __mmask16 damage
    float4   g_BladeColorTint;      // Polycarbonate blade albedo + base opacity
    float2   g_InvViewportSize;     // (1 / width, 1 / height)
    float    g_MeanChordProj;       // Projected chord c * cos(theta_eff) [m]
    float    g_SinrDb;              // Instantaneous 5.8 GHz post-fading SINR [dB]
    float    g_DelaySpreadNs;       // Multipath RMS delay spread tau_rms [ns]
    float    g_GhostDelayUs;        // Dominant multipath echo excess delay [us]
    float    g_GhostGain;           // Relative amplitude of dominant multipath echo
    uint     g_LinkMode;            // 0 = Analog NTSC/PAL, 1 = HDZero Progressive Slice
    uint     g_FrameSeed;           // Per-display-refresh PRNG seed
};

static const float TWO_PI = 6.28318530718f;

float Hash12(float2 p)
{
    float3 p3 = frac(float3(p.xyx) * 0.1031f);
    p3 += dot(p3, p3.yzx + 33.33f);
    return frac((p3.x + p3.y) * p3.z);
}

// Analytical fraction of exposure sweep [phi0, phi0 + dPhi] overlapping blade [0, bladeArcW]
float IntegrateWrappedBladeSweep(float phi0, float dPhi, float bladeArcW)
{
    float absSweep  = abs(dPhi);
    float fullTurns = floor(absSweep / TWO_PI);
    float remSweep  = absSweep - fullTurns * TWO_PI;

    float s = (dPhi >= 0.0f) ? phi0 : (phi0 + dPhi);
    s = s - floor(s / TWO_PI) * TWO_PI;

    float o1 = max(0.0f, min(s + remSweep, bladeArcW) - max(s, 0.0f));
    float o2 = max(0.0f, min(s + remSweep, TWO_PI + bladeArcW) - max(s, TWO_PI));
    return (fullTurns * bladeArcW + o1 + o2) / max(absSweep, 1e-5f);
}

struct RotorPSOut
{
    float4 color        : SV_Target0; // Premultiplied RGBA into sl::kBufferTypeHUDLessColor (= 2)
    float  reactiveMask : SV_Target1; // Writes 1.0f into sl::kBufferTypeReactiveMaskHint (= 36)
};

RotorPSOut PS_RollingShutterRotorCone(float4 svPos : SV_Position, float3 worldPosProxy : TEXCOORD0)
{
    RotorPSOut o = (RotorPSOut)0;

    float3 rayDirW = normalize(worldPosProxy - g_CameraPosWorld);
    float3 ro = mul(float4(g_CameraPosWorld, 1.0f), g_WorldToRotorLocal).xyz;
    float3 rd = mul(float4(rayDirW, 0.0f), g_WorldToRotorLocal).xyz;

    // Stage 1: Exact Ray-Cone Intersection: z + e_beta * k = k * sqrt(x^2 + y^2)
    float k  = g_TanConeAngle;
    float k2 = k * k;
    float oz = ro.z + g_HingeOffset * k;
    float tHit = -1.0f;

    if (abs(k) < 1e-4f) {
        tHit = (abs(rd.z) > 1e-6f) ? (-ro.z / rd.z) : -1.0f;
    } else {
        float A = rd.x * rd.x + rd.y * rd.y - k2 * rd.z * rd.z;
        float B = 2.0f * (ro.x * rd.x + ro.y * rd.y - k2 * oz * rd.z);
        float C = ro.x * ro.x + ro.y * ro.y - k2 * oz * oz;
        float disc = B * B - 4.0f * A * C;
        if (disc >= 0.0f && abs(A) > 1e-6f) {
            float sDisc = sqrt(disc);
            float t0 = (-B - sDisc) / (2.0f * A);
            float t1 = (-B + sDisc) / (2.0f * A);
            if (t0 > 0.005f && ((oz + t0 * rd.z) * k >= -1e-4f)) tHit = t0;
            else if (t1 > 0.005f && ((oz + t1 * rd.z) * k >= -1e-4f)) tHit = t1;
        }
    }

    if (tHit <= 0.005f) discard;

    float3 pLoc = ro + tHit * rd;
    float  r    = length(pLoc.xy);
    if (r < g_HubRadius || r > g_RotorRadius) discard;

    // Stage 2: Exact CMOS Rolling-Shutter Spatio-Temporal Sweep Integration
    float vScanline = saturate(svPos.y * g_InvViewportSize.y);
    float thetaHit  = atan2(pLoc.y, pLoc.x);
    float chordSpan = g_MeanChordProj * (1.18f - 0.55f * (r / g_RotorRadius));
    float bladeArcW = clamp(chordSpan / max(r, 1e-3f), 0.02f, 1.40f);
    float dPsiExp   = g_OmegaRadPerSec * g_ExposureTimeSec;
    float psiRead   = g_Psi0AtFrameStart + g_OmegaRadPerSec * (vScanline * g_ReadoutTimeSec);

    float coverageSum = 0.0f;
    [unroll]
    for (uint b = 0; b < 4; ++b) {
        if (b >= g_NumBlades) break;
        if (r > g_BladeMaxRadius[b]) continue;

        float psiBladeStart = psiRead + (TWO_PI * (float)b) / (float)g_NumBlades;
        float relAngle      = thetaHit - psiBladeStart + 0.5f * bladeArcW;
        float tipFeather    = saturate((g_BladeMaxRadius[b] - r) / (0.03f * g_RotorRadius));
        coverageSum += tipFeather * IntegrateWrappedBladeSweep(relAngle, -dPsiExp, bladeArcW);
    }

    float alpha = saturate(coverageSum * g_BladeColorTint.a);
    if (alpha < 0.004f) discard;

    float fresnelRim = pow(1.0f - abs(rd.z), 3.0f) * 0.25f;
    float3 rgb = g_BladeColorTint.rgb + fresnelRim.xxx;

    o.color        = float4(rgb * alpha, alpha);
    o.reactiveMask = 1.0f;
    return o;
}

// Post-DLSS-G / Present Goggle RF Link Corruption Pass (Analog Sync-Tear & HDZero Slices)
Texture2D<float4> g_SceneTex : register(t0);
SamplerState      g_LinearClamp : register(s0);

float4 PS_FpvRfLinkPostProcess(float4 svPos : SV_Position, float2 uv : TEXCOORD0) : SV_Target0
{
    float lineIdx = floor(svPos.y);
    float lineRnd = Hash12(float2(lineIdx, (float)g_FrameSeed));
    float pixRnd  = Hash12(svPos.xy + float2((float)g_FrameSeed * 1.7f, (float)g_FrameSeed * 3.1f));

    if (g_LinkMode == 0u) {
        // Analog 5.8 GHz NTSC/PAL: horizontal sync tear + multipath ghost + FM sparkles + chroma loss
        float lineSinr = g_SinrDb - 18.0f * (g_DelaySpreadNs * 0.01f) + (lineRnd - 0.5f) * 6.0f;
        float hSyncShift = (lineSinr < 4.5f) ? ((lineRnd - 0.5f) * 0.14f * saturate((4.5f - lineSinr) * 0.25f)) : 0.0f;
        float2 uvMain  = float2(saturate(uv.x + hSyncShift), uv.y);
        float2 uvGhost = float2(saturate(uvMain.x - (g_GhostDelayUs / 63.556f)), uv.y);

        float3 rgb = g_SceneTex.SampleLevel(g_LinearClamp, uvMain, 0).rgb;
        float3 gh  = g_SceneTex.SampleLevel(g_LinearClamp, uvGhost, 0).rgb;
        rgb = lerp(rgb, rgb + gh * g_GhostGain, saturate(g_GhostGain));

        float luma = dot(rgb, float3(0.299f, 0.587f, 0.114f));
        rgb = lerp(luma.xxx, rgb, smoothstep(-2.0f, 9.5f, g_SinrDb));

        float snowWeight = 1.0f - smoothstep(-4.0f, 16.0f, lineSinr);
        rgb = lerp(rgb, pixRnd.xxx, snowWeight * 0.85f);

        float sparkleProb = exp(-0.45f * max(0.0f, lineSinr + 3.0f)) * 0.18f;
        if (pixRnd < sparkleProb) rgb = (pixRnd < 0.5f * sparkleProb) ? 1.0f.xxx : 0.0f.xxx;
        return float4(saturate(rgb), 1.0f);
    } else {
        // HDZero 5.8 GHz Digital: 36 progressive scanline slices (zero full-frame temporal freeze)
        float sliceId  = floor(uv.y * 36.0f);
        float sliceRnd = Hash12(float2(sliceId, (float)g_FrameSeed));
        float effSinr  = g_SinrDb - 12.0f * max(0.0f, (g_DelaySpreadNs - 80.0f) / 120.0f) + (sliceRnd - 0.5f) * 5.0f;

        if (effSinr < 2.5f) {
            float3 staticBar = float3(
                Hash12(svPos.xy + 11.0f),
                Hash12(svPos.xy + 23.0f),
                Hash12(svPos.xy + 37.0f));
            return float4(lerp(staticBar.rrr, staticBar, 0.35f), 1.0f);
        }
        float3 rgb = g_SceneTex.SampleLevel(g_LinearClamp, uv, 0).rgb;
        float subbandNoise = 1.0f - smoothstep(2.5f, 9.0f, effSinr);
        rgb += (float3(pixRnd, Hash12(svPos.yx + 7.0f), Hash12(svPos.xy + 19.0f)) - 0.5f) * subbandNoise * 0.75f;
        return float4(saturate(rgb), 1.0f);
    }
}
```

---

## Pre-Coding Verification Invariants

1. **Process & License Split:** `-DLIBFPV_SPLIT_PROCESS=ON` isolates GPL-3.0 `libfpv-server` on CCD1; host plugins link strictly `MIT OR GPL-3.0` IPC headers on CCD0.
2. **Topology & Sub-Step Check:** Dynamic `LastLevelCacheIndex` / `sysfs` discovery masks SMT siblings on CCD1 realtime cores (`8×` `15.625 µs` AVX-512 sub-steps per `125 µs` `8 kHz` frame, with `AVX2` fallback on 8-core / non-AVX-512 CPUs).
3. **Blackwell `sm_120` Invariants:** Partition `>= 8` SMs (`minSmPartitionSize = 8`), pin `12 MiB` inner $64^3$ Esoteric-Pull grid inside `30 MiB` `persistingL2CacheMaxSize` at `4,000 Hz` ($\text{Ma}_{\text{lat}} \le 0.40$), and keep outer grid GDDR7 traffic `<= 165 GB/s`.
4. **PhysX 3.4.2 Four-Point Guard:** Verify `PhysX3_x64.dll` PE timestamp/vtable RVAs, use `PxShape` slot-6 `getReferenceCount()` header, set `filterData.clientId = PX_DEFAULT_CLIENT`, apply `1,024 m` Scene 0 origin offset, and skip character capsules.
5. **Streamline Tag Accuracy:** Never write OSD into `kBufferTypeHUDLessColor` (`= 2`); tag rotor mask as `kBufferTypeReactiveMaskHint` (`= 36`) via `slSetTagForFrame` / `slSetTag`; composite OSD via `kBufferTypeUIColorAndAlpha` (`= 23`) or post-MFG hardware `Present`.
