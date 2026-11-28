# Reference Hardware Topology & OS Kernel Gotchas

Verified directly on the primary development workstation (`Ryzen 9 9950X` + `96 GB DDR5` + `RTX 5070 12 GB`) via [`verify_host_topology.sh`](../scripts/verify_host_topology.sh) and compiled CUDA 13.4 silicon probes ([`ABI_AUDIT_LOG.md`](ABI_AUDIT_LOG.md)).

---

## 1. Measured Silicon Baseline

| Component | Detected Hardware | Verified Microarchitectural Capabilities & Limits |
| :--- | :--- | :--- |
| **CPU** | AMD Ryzen 9 9950X (`Granite Ridge` Zen 5) | 16 Cores / 32 Threads @ up to `5,803 MHz` (`5.80 GHz` Fmax); Dual CCDs; `16×1 MiB` L2 (`16 MiB`); `2×32 MiB` L3 (`64 MiB` non-shared); Native single-cycle 512-bit `AVX-512F/DQ/BW/VL/BF16/VNNI/VBMI2` + `cat_l3` |
| **Memory** | `96 GB` (`2×48 GB` Dual-Channel DDR5, ~`91 GiB` usable) | Supports `2 MiB` Large/Huge Pages + non-paged locking (`VirtualLock` / `mlock`). Primary target on `>=64 GiB` hosts is an **`8.0 GiB` (`4,096 × 2 MiB`)** non-pageable arena (scaling down automatically to `2 GiB` / `1 GiB` / `192 MiB` hot-lock on 16–32 GB PCs). *Linux note:* Default `ulimit -l` is `8,192 KB` and `HugePages_Total = 0`; run `sudo ./scripts/configure_linux_rt_arena.sh --apply` to reserve `2 MiB` HugePages and raise `memlock`. |
| **GPU** | NVIDIA GeForce RTX 5070 (`GB205` Blackwell, `12,227 MiB` GDDR7) | Compute Capability `12.0` (`sm_120`), CUDA `13.4` (`V13.4.92`), Driver `620.70.06`, `48` SMs (`minSmPartitionSize = 8`, `smCoscheduledAlignment = 8` $\implies$ **`8 SMs` Green Context + `40 SMs` Host Game**), `48.00 MiB` L2 Cache with **`30.00 MiB` (`31,457,280 B`) `persistingL2CacheMaxSize`** and `128.00 MiB` `accessPolicyMaxWindowSize`. |

---

## 2. CRITICAL GOTCHA: Linux vs. Windows Logical CPU Ordering on Dual-CCD Zen 5

Do **NOT** hardcode logical processor indices (`16..31`) across OS boundaries. The ACPI MADT table and OS schedulers enumerate SMT threads differently:

- **Windows NT Kernel (`Interleaved SMT`):** Enumerates both threads of each physical core consecutively (`Core c` -> Logical `2c` and `2c + 1`). Thus **CCD1 (`L3=1`, Cores 8–15)** maps to **Logical Processors `16–31`**.
- **Linux Kernel (`Primary-First ACPI MADT`, verified via `lscpu -e`):** Enumerates all 16 primary hardware threads first (`CPU 0–15`), followed by all 16 SMT sibling threads (`CPU 16–31`)!
  - **If you naively pin "Threads 16–23" on Linux**, you land on **CCD0's SMT siblings (`Cores 0–7`, `L3=0`)**, directly thrashing the host game's L1/L2/FPU pipelines instead of isolating onto CCD1!

### Exact Verified Mapping Table (`lscpu -e` vs. Win32)

| CCD / L3 Group | Physical Core | Linux Primary CPU | Linux SMT Sibling | Win32 Primary Thread | Win32 SMT Sibling | Assigned Role in `libfpv-hetero` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CCD0 (`L3=0`)** | Cores `0–7` | `CPU 0–7` | `CPU 16–23` | `Even 0..14` | `Odd 1..15` | **100% Host Game Engine** (*CP2077* / *RDR2*) + Throttled Cell Extractor |
| **CCD1 (`L3=1`)** | **Core 8** | **`CPU 8`** | `CPU 24` *(Parked)* | **`Thread 16`** | `Thread 17` *(Parked)* | **Master HIL Loop:** `8×` sub-stepped `64 kHz` (`15.625 µs`) AVX-512 BEMT + Powertrain |
| **CCD1 (`L3=1`)** | **Core 9** | **`CPU 9`** | `CPU 25` *(Parked)* | **`Thread 18`** | `Thread 19` *(Parked)* | **`8 / 3.2 kHz` Firmware (`SimITL`)** + `1 kHz` USB HID + 11-bit ELRS Gate |
| **CCD1 (`L3=1`)** | **Core 10** | **`CPU 10`** | `CPU 26` *(Parked)* | **`Thread 20`** | `Thread 21` *(Parked)* | **`16–32 kHz` `JoltPhysics` Swept Blade/Duct CCD** |
| **CCD1 (`L3=1`)** | **Cores 11–13** | **`CPU 11–13`** | **`CPU 27–29`** | **`Threads 22,24,26`** | **`Threads 23,25,27`** | **Async Worker Pool:** `Jolt` Mesh & `2,048 B` `SdfMaterialBrick` Compiler |
| **CCD1 (`L3=1`)** | **Core 14** | **`CPU 14`** | **`CPU 30`** | **`Thread 28`** | **`Thread 29`** | **`64 kHz -> 48 kHz` Farassat Formulation 1A Aeroacoustics DSP** |
| **CCD1 (`L3=1`)** | **Core 15** | **`CPU 15`** | **`CPU 31`** | **`Thread 30`** | **`Thread 31`** | **CUDA 8-SM Green Context Dispatcher** + PCIe 5.0 DMA + `.bbl` & `:5761` WS |

### Mandatory Runtime Discovery & Sub-Stepping Rules
1. **Dynamic Cache-Domain Discovery:**
   - **Win32:** `GetSystemCpuSetInformation` grouped by `LastLevelCacheIndex` + `CoreIndex` (`SetProcessDefaultCpuSets` for CCD0 game; `SetThreadSelectedCpuSets` + `AvSetMmThreadCharacteristicsW(L"Pro Audio", ...)` for CCD1 `libfpv-server`).
   - **Linux:** `/sys/devices/system/cpu/cpu*/cache/index3/id` (`== 1` for CCD1) intersected with lowest CPU ID in `topology/thread_siblings_list`.
2. **Sub-Stepped `64 kHz` Execution:** Core 8 wakes at the virtual IMU rate (`8.0 kHz` / `125 µs` or `3.2 kHz` / `312.5 µs`) and executes `8` (or `20`) tight register-resident $\Delta t = 15.625\text{ µs}$ sub-steps back-to-back, eliminating `15 µs` OS timer-interrupt jitter while preserving exact `64 kHz` stiff integration stability.

---

## 3. Native Windows vs. Linux + Proton/Wine Execution Topologies

Because [`hammerill/libfpv`](https://github.com/hammerill/libfpv) natively supports `-DLIBFPV_SPLIT_PROCESS=ON`, `RealDrone-FPV` supports both execution environments cleanly:

1. **Native Win64 Mode (Windows 11):**
   - `RED4ext` `.dll` / `ScriptHookRDR2` `.asi` connects via `wire.h` control sockets + Win32 Named Shared Memory (`MEM_LARGE_PAGES` / `VirtualLock`) to `libfpv-server.exe` + Windows CUDA 13.x `8-SM` Green Context + DX12/Vulkan external shared texture.
2. **Linux Host + Proton/Wine Hybrid Mode:**
   - *Cyberpunk 2077* or *RDR2* runs inside Proton/Wine pinned to **CCD0 (`taskset -c 0-7,16-23`)**, loading only the lightweight Win64 `.dll`/`.asi` client shim.
   - `libfpv-server` runs **natively as a Linux ELF64 binary on CCD1 (`cpus 8-15,24-31`)**, talking directly to `/dev/shm` (`MAP_HUGETLB` + `mlock`), raw `/dev/hidraw*` (`1,000 Hz` EdgeTX radio with zero Wine HID latency), and native Linux NVIDIA Driver `620.70+` / CUDA `13.4` (`OPAQUE_FD` Vulkan/VKD3D-Proton interop).
