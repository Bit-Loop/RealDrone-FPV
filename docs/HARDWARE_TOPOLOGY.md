# Reference Hardware Topology & OS Kernel Gotchas

Verified directly on the primary development workstation (`Ryzen 9 9950X` + `96 GB DDR5` + `RTX 5070 12 GB`).

## 1. Measured Silicon Baseline

| Component | Detected Hardware | Key Microarchitectural Capabilities |
| :--- | :--- | :--- |
| **CPU** | AMD Ryzen 9 9950X (`Granite Ridge` Zen 5) | 16 Cores / 32 Threads @ up to `5,803 MHz` (`5.80 GHz` Fmax); Dual CCDs; `16×1 MiB` L2 (`16 MiB`); `2×32 MiB` L3 (`64 MiB` non-shared across Infinity Fabric); Native 512-bit single-cycle `AVX-512F/DQ/BW/VL/BF16/VNNI/VBMI2` + `cat_l3` |
| **Memory** | `96 GB` (`2×48 GB` Dual-Channel DDR5, ~`91 GiB` usable) | Supports `2 MiB` Large/Huge Pages (`pdpe1gb` + `2 MiB` PMD entries) + non-paged memory locking (`VirtualLock` / `mlock`). *Audit note:* Default Linux PAM `RLIMIT_MEMLOCK` on this host is `8,192 KB` (`ulimit -l`) and `HugePages_Total = 0`; reserving the `4,096 MB` arena requires `vm.nr_hugepages >= 2048` (`2048 × 2 MiB = 4 GiB`) and `memlock >= 4194304 KB` (see `scripts/configure_linux_rt_arena.sh`). |
| **GPU** | NVIDIA GeForce RTX 5070 (`GB205` Blackwell, `12,227 MiB` GDDR7) | Compute Capability `12.0` (`sm_120`), CUDA Toolkit `13.4` (`V13.4.92`), Driver `620.70.06`, `48 MB` L2 Cache (`cudaAccessPropertyPersisting`), CUDA Green Contexts (`cuGreenCtxCreate`) |

---

## 2. CRITICAL GOTCHA: Linux vs. Windows Logical CPU Ordering on Dual-CCD Zen 5

Do **NOT** hardcode logical processor indices (`16..31`) across OS boundaries. The ACPI MADT table and OS schedulers enumerate SMT threads differently:

- **Windows NT Kernel (`Interleaved SMT`):** Enumerates both threads of each physical core consecutively (`Core c` -> Logical `2c` and `2c + 1`). Thus **CCD1 (`L3=1`, Cores 8–15)** maps to **Logical Processors `16–31`**.
- **Linux Kernel (`Primary-First ACPI MADT`, verified via `lscpu -e`):** Enumerates all 16 primary hardware threads first (`CPU 0–15`), followed by all 16 SMT sibling threads (`CPU 16–31`)!
  - **If you naively pin "Threads 16–23" on Linux**, you land on **CCD0's SMT siblings (`Cores 0–7`, `L3=0`)**, directly thrashing the host game's L1/L2/FPU pipelines instead of isolating onto CCD1!

### Exact Verified Mapping Table (`lscpu -e` vs. Win32)

| CCD / L3 Group | Physical Core | Linux Primary CPU | Linux SMT Sibling | Win32 Primary Thread | Win32 SMT Sibling | Assigned Role in `libfpv-hetero` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CCD0 (`L3=0`)** | Cores `0–7` | `CPU 0–7` | `CPU 16–23` | `Even 0..14` | `Odd 1..15` | **100% Host Game Engine** (*CP2077* / *RDR2*) + Lock-Free Pose/Mesh Extractor |
| **CCD1 (`L3=1`)** | **Core 8** | **`CPU 8`** | `CPU 24` *(Parked)* | **`Thread 16`** | `Thread 17` *(Parked)* | **`64 kHz` Master HIL Loop** (`fp64` 6-DOF + AVX-512 16-station BEMT + Powertrain) |
| **CCD1 (`L3=1`)** | **Core 9** | **`CPU 9`** | `CPU 25` *(Parked)* | **`Thread 18`** | `Thread 19` *(Parked)* | **`2–8 kHz` Firmware (`SimITL`/`Quicksilver`)** + `1 kHz` USB HID + CRSF Gate |
| **CCD1 (`L3=1`)** | **Core 10** | **`CPU 10`** | `CPU 26` *(Parked)* | **`Thread 20`** | `Thread 21` *(Parked)* | **`16–32 kHz` `JoltPhysics` Swept Blade/Duct CCD** |
| **CCD1 (`L3=1`)** | **Cores 11–13** | **`CPU 11–13`** | **`CPU 27–29`** | **`Threads 22,24,26`** | **`Threads 23,25,27`** | **Async Worker Pool:** AVX-512 Triangle Voxelizer & `NanoVDB` SDF Brick Compiler |
| **CCD1 (`L3=1`)** | **Core 14** | **`CPU 14`** | **`CPU 30`** | **`Thread 28`** | **`Thread 29`** | **`48 kHz` Physical Aeroacoustics DSP** (Gutin Prop-Bark + Vortex Shedding + Stator Whine) |
| **CCD1 (`L3=1`)** | **Core 15** | **`CPU 15`** | **`CPU 31`** | **`Thread 30`** | **`Thread 31`** | **`1 kHz` CUDA Green Context Dispatcher** + PCIe 5.0 DMA + `8 kHz` RAM `.bbl` Recorder |

### Mandatory Runtime Discovery Rule
Always resolve physical cores dynamically at startup:
- **Linux:** Parse `/sys/devices/system/cpu/cpu*/cache/index3/id` (`== 1` for CCD1) and `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list` (lowest CPU ID in sibling pair = primary thread; higher ID = SMT sibling).
- **Windows:** Call `GetLogicalProcessorInformationEx(RelationCache, ...)` (filter `Cache.Level == 3` second group) intersected with `GetLogicalProcessorInformationEx(RelationProcessorCore, ...)`.

---

## 3. Native Windows vs. Linux + Proton/Wine Execution Topologies

Because [`hammerill/libfpv`](https://github.com/hammerill/libfpv) natively supports `LIBFPV_SPLIT_PROCESS` (separating the lightweight game-side C ABI shim from the heavy simulation server), `RealDrone-FPV` naturally supports **both** execution environments on this rig:

1. **Native Win64 Mode (Dual-Boot Windows 11):**
   - `RED4ext` `.dll` / `ScriptHookRDR2` `.asi` connects via Win32 Named File Mapping (`SEC_LARGE_PAGES`) to `libfpv-hetero-daemon.exe` + Windows CUDA `sm_120` Green Context + DX12/Vulkan `HANDLE` external shared texture.
2. **Linux Host + Proton/Wine Hybrid Mode (Zero-Translation Bare-Metal Compute):**
   - *Cyberpunk 2077* or *RDR2* runs inside Proton/Wine pinned to **CCD0 (`taskset -c 0-7,16-23`)**, loading only the tiny MinGW-w64 Win64 `.dll`/`.asi` shim.
   - `libfpv-hetero-daemon` runs **natively as a Linux ELF64 binary on CCD1 (`cpus 8-15,24-31`)**, talking directly to Linux `/dev/shm` (`MAP_HUGETLB` + `mlock`), raw `/dev/hidraw*` (`1,000 Hz` EdgeTX radio with zero Wine HID latency), and native Linux NVIDIA Driver `620.70+` / CUDA `13.4` (`OPAQUE_FD` Vulkan/VKD3D-Proton interop)!
