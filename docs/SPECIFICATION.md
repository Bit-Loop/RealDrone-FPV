# Master Technical Specification: `libfpv-hetero` (Zen 5 + Blackwell HIL/CFD Integration)

**Project Repository:** `RealDrone-FPV` (`libfpv-hetero` Core Runtime)  
**Target Host Engines:** *Cyberpunk 2077* (REDengine 4 / DX12) & *Red Dead Redemption 2* (RAGE / Vulkan & DX12)  
**Target Reference CPU:** AMD Ryzen 9 9950X (`Granite Ridge` Zen 5, 16C/32T across Dual CCDs @ up to 5.7–5.8 GHz, 16 MB L2 + 64 MB L3 [2×32 MB], Native 512-bit AVX-512)  
**Target System Memory:** 96 GB Dual-Channel DDR5 (`2×48 GB`, `4.0 GB` `VirtualLock` / HugePage Arena Reserved for Zero-Pagefault World Caching & Blackbox Ring)  
**Target Reference GPU:** NVIDIA GeForce RTX 5070 (`GB205` Blackwell, `sm_120`, 48 SMs / 6,144 CUDA Cores, 48 MB L2 Cache, 12 GB GDDR7 @ 672 GB/s, PCIe 5.0 x16)  
**Hard VRAM Allocation Cap:** `1,024 MB` (1.0 GB Static Cap; Active Heterogeneous Allocation = **`648 MB`**, leaving `376 MB` safety headroom)  
**Core Upstream Base:** [`hammerill/libfpv`](https://github.com/hammerill/libfpv) (Betaflight 2025.12 `SimITL` + C ABI + MAX7456 OSD + 5.8 GHz Link Shader)

---

## 1. System Vision & Asymmetric Hardware Partitioning

1. **Dual-CCD Asymmetric Silicon Isolation (9950X Superpower):**
   - **CCD0 (Physical Cores 0–7 | 32 MB L3):** Reserved 100% for the Host Game (*Cyberpunk 2077* / *RDR2* render, script, audio, and asset streaming threads) + lightweight lock-free `RED4ext` / `ScriptHookRDR2` pose reader. Zero cache pollution from drone physics.
   - **CCD1 (Physical Cores 8–15 | Isolated 32 MB L3):** Pinned exclusively to `libfpv-hetero` via OS topology-aware CPU sets (`SetThreadSelectedCpuSets` on Win32 / `sched_setaffinity` via L3 cache topology on Linux; `SMT Siblings Masked Off` on realtime cores to guarantee dedicated L1/L2/AVX-512 execution units per thread).
2. **Native Zen 5 512-bit AVX-512 Vectorization:** Unlike older CPUs that double-pump 256-bit units or downclock heavily, Zen 5 executes full 512-bit `AVX-512F/DQ/BW/VL + FMA3` in a single cycle. One `zmm` register holds **16 `float`s or 8 `double`s**—allowing all **16 radial stations of a 2-blade whoop prop (or 16 stations across 4 rotors)** to evaluate trigonometric inflow, UIUC airfoil polars, Prandtl tip-loss, and viscoelastic blade flex in **one SIMD pass (`< 1.8 µs`)**, unlocking a **64 kHz (`15.625 µs`)** master mechanical/electrical integration rate.
3. **96 GB DDR5 `VirtualLock` World & Telemetry Cache (`4.0 GB` RAM Arena):** Offload massive spatial geometry caching from the RTX 5070's 12 GB VRAM into locked, non-pageable DDR5 RAM (`VirtualAlloc` + `VirtualLock` on Win32 / `mmap(MAP_HUGETLB)` + `mlock` on Linux):
   - Stream and retain **entire $1\text{ km} \times 1\text{ km}$ Night City / Saint Denis collision districts (`JoltPhysics` BVH + pre-built `NanoVDB` tiles)** in system RAM so flying back through an alley never re-queries the game engine.
   - Hold **30 minutes of uncompressed `64 kHz` raw physics + `8 kHz` Blackbox `.bbl` telemetry** in a RAM ring buffer with zero SSD write stutters during flight.
4. **RTX 5070 Blackwell (`sm_120`) Pure-Field Acceleration:** With CCD1 handling `64 kHz` rigid-body, BEMT, powertrain, Jolt CCD, and background `NanoVDB` tile building in RAM, the RTX 5070 focuses strictly on what GPUs dominate: **Nested $64^3 + 256^3$ Lattice Boltzmann 3D Fluid Wakes** and **Volumetric 5.8 GHz Multipath RF Ray-Marching**, dropping VRAM consumption to **`648 MB`**.
5. **Firmware-in-the-Loop & Multi-Rate Realism:** Real Betaflight 2025.12 (`SimITL`) and optional `BossHobby/QUICKSILVER` SITL running against true $9.80665\text{ m/s}^2$ gravity, discrete `125 Hz – 1,000 Hz` ExpressLRS/CRSF control gating, and physicalized 3D "Props in View" with DLSS 4 Multi-Frame Generation immunity.

---

## 2. Ryzen 9 9950X CCD1 Core-Pinning Topology

Enforced programmatically at plugin/daemon startup by querying hardware cache/core topology (`GetSystemCpuSetInformation` / `GetLogicalProcessorInformationEx` on Win32, `/sys/devices/system/cpu/` L3 index `1` on Linux — see [HARDWARE_TOPOLOGY.md](HARDWARE_TOPOLOGY.md) for OS-specific logical ID ordering):

| CCD1 Physical Core | Win32 Logical (Primary / SMT) | Linux Logical (Primary / SMT) | Assigned Subsystem | Rate / Trigger | L3 / SIMD Profile |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Core 8** | Thread 16 / *17 Parked* | CPU 8 / *24 Parked* | **Master HIL Hard-Realtime Loop:** 6-DOF RK4/Symplectic, AVX-512 BEMT (16–32 radial stations/rotor), Duct Aero, 2-RC LiPo + ESC PWM/Back-EMF, Virtual IMU AA Filter. | **`64,000 Hz` (`15.625 µs`)** | `fp64` state + `fp32` AVX-512 (`zmm0–zmm31`); 100% L1D (`48 KB`) resident. |
| **Core 9** | Thread 18 / *19 Parked* | CPU 9 / *25 Parked* | **Firmware & Radio Bus Gate:** Steps `SimITL` (Betaflight 2025.12) or `Quicksilver` + `SDL3`/`hidapi` raw `1,000 Hz` USB radio polling + `125–1,000 Hz` CRSF packetizer. | **`2 / 4 / 8 kHz` FC** + **`1 kHz` USB** | Isolates branch-heavy firmware C code from Core 8's branch predictor; communicates via L3 SPSC cache line (`< 12 ns` intra-CCD). |
| **Core 10** | Thread 20 / *21 Parked* | CPU 10 / *26 Parked* | **High-Rate `JoltPhysics` Swept CCD & Structural Flex:** Continuous swept-blade/duct contact queries against the RAM-cached $1\text{ km}^2$ `Jolt` BVH + shattered prop fragment trajectories. | **`16 kHz – 32 kHz`** | Fits hot local BVH nodes directly inside CCD1's `32 MB` L3 cache. |
| **Cores 11–13** | Threads 22–27 (Active Pool) | CPUs 11–13, 27–29 (Active Pool) | **Async CPU `NanoVDB` Tile Compiler & Mesh Sanitizer:** Converts raw *Cyberpunk* PhysX / *RDR2* RAGE collision chunks into compressed `NanoVDB` SDF bricks in DDR5 RAM, pushing only active bricks over PCIe 5.0 to GPU. | **Async Job Queue (`60–250 Hz`)** | Eliminates GPU SDF build kernels completely; uses AVX-512 triangle-voxelizer. |
| **Core 14** | Threads 28–29 | CPUs 14, 30 | **3D Spatialized Aeroacoustics Synthesizer:** Real-time blade-pass harmonic + vortex-shedding + motor stator whine audio synthesis (`libfpv` audio upgrade) based on live per-blade $\alpha$ and RPM. | **`48 kHz` Audio Block** | Pure AVX-512 additive/wavetable DSP; zero game audio thread load. |
| **Core 15** | Threads 30–31 | CPUs 15, 31 | **CUDA Green Context Dispatcher & RAM Blackbox Recorder:** Triggers `cudaGraphLaunch`, manages PCIe 5.0 DMA staging, and writes `8 kHz` `.bbl` + `5761` WebSocket Betaflight Configurator bridge. | **`1,000 Hz` / Event** | Keeps OS/driver syscalls & NVIDIA kernel transitions off Core 8 & Core 9! |

---

## 3. Multi-Rate Clock Hierarchy & Timing Spec

| Clock Tier | Frequency | Period ($\Delta t$) | Hardware Executor | Exact Subsystem Operations |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 0: Master Mechanical & Electrical** | `64 kHz` | `15.625 µs` | **9950X Core 8 (AVX-512)** | `fp64` 6-DOF rigid-body state, 16-station azimuthal BEMT per blade, motor inductance/back-EMF/active braking, LiPo 2-RC sag, structural frame compliance, raw mechanical IMU synthesis. |
| **Tier 1: Swept Contact & Blade Damage** | `32 kHz` | `31.25 µs` | **9950X Core 10 (`Jolt`)** | Swept blade-tip arc & viscoelastic whoop-duct torus CCD against L3-cached `JoltPhysics` world triangles; updates per-blade span $s_{i,b}$ and bend $\Delta\beta_{i,b}$. |
| **Tier 2: Virtual MEMS IMU Bus** | `3.2 kHz` / `8.0 kHz` | `312.5` / `125 µs` | **9950X Core 8 -> Core 9** | Exact Bosch `BMI270` (`3.2 kHz`) or TDK `ICM42688P` (`8.0 kHz`) anti-aliasing biquad cascade + thermal bias walk + motor/chipped-blade $1\text{P}/B\text{P}$ vibration harmonics. |
| **Tier 3: Flight Controller & DShot** | `2 / 4 / 8 kHz` | `500 / 250 / 125 µs` | **9950X Core 9 (`SimITL`)** | Betaflight 2025.12 / Quicksilver PIDF, RPM Dynamic Notch filter, airmode mixer, quantized 11-bit DShot (`48–2047`), bidirectional eRPM + ESC temp/current telemetry. |
| **Tier 4: GPU Spatial CFD & RF Solver** | `1 kHz` (Inner) / `250 Hz` (Outer) | `1.0 ms` / `4.0 ms` | **RTX 5070 (4-SM Green Ctx)** | Steps L2-pinned $64^3$ near-body LBM wake (`1 kHz`), GDDR7 $256^3$ street/canyon eddy LBM (`250 Hz`), and 5.8 GHz multipath RF rays. Writes `256-byte` `AeroFeedbackPacket` via PCIe 5.0 zero-copy. |
| **Tier 5: RC Control Link Gate** | `125 Hz – 1,000 Hz` | `8.0 ms – 1.0 ms` | **9950X Core 9 (ELRS Gate)** | Latches `1,000 Hz` USB HID sticks into discrete CRSF packets (`150/250/333/500/F1000`) with configurable jitter & RF link drops to drive authentic Betaflight `rc_smoothing`. |
| **Tier 6: Host Render & World Sync** | `60 Hz – 240 Hz` | Variable | **9950X CCD0 + RTX 5070 (44 SMs)** | Renders foreground 3D drone chassis + 2-stage rotor shader with DLSS 4 Reactive Mask, post-MFG OSD, and pushes newly entered world chunks to CCD1's `4 GB` RAM cache. |

---

## 4. Exact Memory Budgets: `648 MB` VRAM + `4.0 GB` Locked DDR5 RAM

### 4.1 RTX 5070 (`sm_120`) Static VRAM Arena (`648 MB` Allocated / `1,024 MB` Hard Cap)

Allocated via **one single `cudaMalloc` at startup** (zero runtime `cudaMalloc`/`cudaFree` stalls on Blackwell):

| GPU Buffer Name | Dimensions & Precision | Purpose | Exact Size | Cache / Residency Policy |
| :--- | :--- | :--- | :--- | :--- |
| **1. Inner Near-Body LBM Wake (Ping-Pong)** | $2 \times 64^3 \times 19 \times \text{FP16S}$ | `1 kHz` local propwash, duct lip suction, wall/ceiling/ground cushion ($0.8\text{m}^3$–$2.5\text{m}^3$). | `20.0 MB` | **Pinned in 48 MB L2** (`cudaAccessPropertyPersisting`) |
| **2. Outer Street/Canyon LBM Grid (Ping-Pong)** | $2 \times 256^3 \times 19 \times \text{FP16S}$ | `250 Hz` macro urban/canyon turbulence, building downdrafts, train/AV wakes ($32\text{m}^3$–$64\text{m}^3$). | `598.0 MB` | Streaming GDDR7 (`672 GB/s`) |
| **3. Active Sparse `NanoVDB` Window** | Pre-built bricks DMA'd from 9950X RAM | Solid boundary bounce-back masks for LBM fluid + 5.8 GHz RF ray-marching (`64m` local active window). | `12.0 MB` | Read-Only L1/Texture Cache *(Saved `276 MB` VRAM via CPU RAM offload!)* |
| **4. 5.8 GHz Multipath RF + OSD Interop** | Ray state + $512 \times 512$ RGBA16F Shared Tex | Fresnel polarization reflections, knife-edge diffraction, analog snow/HDZero macroblock mask (`DX12`/`VK` interop). | `12.0 MB` | External Shared Memory |
| **5. CUDA Graph & DMA Staging Descriptors** | Double-buffered PCIe 5.0 upload + Graph state | Zero-CPU-overhead `cudaGraphLaunch` & async `NanoVDB` brick swaps from Core 15. | `6.0 MB` | L2 Resident |
| **6. Unallocated Safety Guard Below 1 GB Cap** | Reserved VRAM breathing room | Protects *Cyberpunk 2077* Path Tracing + DLSS 4 Multi-Frame Generation on 12 GB RTX 5070. | `376.0 MB` *(Free)* | N/A |
| **TOTAL GPU VRAM USED / CAP** | — | — | **`648.0 MB` / `1,024 MB`** | **5.3% of 12 GB Card** |

### 4.2 Ryzen 9 9950X Locked Non-Paged DDR5 Arena (`4,096 MB` / `4.2%` of 96 GB RAM)

Allocated via `VirtualAlloc(..., MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES)` + `VirtualLock` on Win32 or `mmap(..., MAP_HUGETLB)` + `mlock` on Linux (`2 MB` TLB Large Pages eliminate TLB misses across CCD1):

| System RAM Buffer Name | Allocation Size | Purpose |
| :--- | :--- | :--- |
| **1. Persistent District `JoltPhysics` BVH Cache** | `1,536 MB` | Caches full-resolution static + dynamic collision triangles across an entire $1.5\text{ km} \times 1.5\text{ km}$ Night City / RDR2 region—zero re-extraction when re-flying lines or resetting to spawn! |
| **2. Pre-Compiled `NanoVDB` World SDF Tile Atlas** | `1,536 MB` | Background-compiled (`Cores 11–13`) sparse SDF bricks with material/permittivity tags ready for instant PCIe 5.0 x16 (`64 GB/s`) DMA into the GPU's `12 MB` active window. |
| **3. In-Memory `64 kHz` Replay & `.bbl` Blackbox Ring** | `768 MB` | Stores 30+ minutes of lossless `8 kHz` Betaflight Blackbox logs + instant **rewind/ghost-drone replay telemetry** (`F9 Instant Rewind` after a crash without disk I/O!). |
| **4. UIUC Airfoil Polar LUTs + Wavetable Audio + IPC** | `256 MB` | High-density Reynolds/Mach/$\alpha$ bicubic spline tables (`[-180°, +180°]`), acoustic impulse responses, and `cudaHostAllocMapped` PCIe 5.0 zero-copy rings. |

---

## 5. Physics, Aeroacoustics & Electromechanical Spec

### 5.1 AVX-512 16-Station Azimuthal BEMT + Structural Blade Flex (`64 kHz`)
With Zen 5's native 512-bit FPU on Core 8, upgrade radial discretization from 8 coarse stations to **$N_r = 16$ radial stations per blade** packed natively into a single 16-float `__m512` register (`zmm`):
- **True 3D Local Velocity per Station:** Evaluates $\mathbf{U}_{i,b,k} = \mathbf{v}_{\text{body}}(\mathbf{r}_{i,b,k}) + \dot{w}_{\text{flap}}(r_k)\hat{\mathbf{n}} - \mathbf{v}_{\text{LBM}}(\mathbf{r}_{i,b,k})$ using trilinearly interpolated 3D velocity gradients from the RTX 5070's L2-pinned $64^3$ inner LBM wake grid.
- **Aeroelastic Torsional Twist & Flapping:** Models thin polycarbonate whoop props (`HQ Ultralight` / `Gemfan 31mm`) flattening pitch under high load (prop washout on punch-outs) vs. stiff glass-infused carbon/PC `5.1"` props via a 2-mode Euler-Bernoulli beam ODE per blade.
- **White-Box Blade Chipping, Bending & Gyro Harmonics:** Swept `32 kHz` `JoltPhysics` contacts on Core 10 truncate radial mask `k_active` (`__mmask16` AVX-512 predicate register!) and add permanent plastic bend $\Delta\beta_{i,b}$. Centrifugal mass imbalance $\mathbf{F}_{\text{imbalance}, i}(t)$ and asymmetric aerodynamic torque ripple feed directly into the 6-DOF frame compliance matrix, generating organic $1\times\text{RPM}$ and $B\times\text{RPM}$ gyro vibrations in `SimITL`.

### 5.2 Ducted Whoop & Cinewhoop Aerodynamics
- **Bellmouth Lip Suction & Shroud Thrust Augmentation:** $+12\%$ to $+22\%$ static thrust bonus decaying smoothly with advance ratio $\mu$.
- **Crossflow Momentum Drag & Nose-Up Pitch Moment:** Models inlet flow turning $90^\circ$ into vertical shrouds above the CG, producing authentic high-speed forward pitch-up resistance and ceiling/wall Venturi suction inside tight *Cyberpunk* vents and *RDR2* saloons.
- **Viscoelastic Guard Collisions:** Swept torus spring-damper contacts ($\mu_k \approx 0.18$) allow full-throttle wall-rides and gap ricochets without rigid-body snagging.

### 5.3 Coupled Powertrain (`64 kHz` `fp64` Stiff-Safe Integration)
- **2-RC LiPo / LiHV Equivalent Circuit:** Supports `1S 300mAh LiHV (4.35V)` folded-cell vs. `BT2.0` connector resistance (critical for 65mm whoop sag!) up to `6S 1300mAh / 8S LiPo` packs, modeling $V_{\text{OCV}}(SoC)$, internal resistance $R_0(T, SoC)$, and $R_1 C_1 / R_2 C_2$ polarization recovery.
- **ESC & Motor Winding Physics:** Models `Bluejay 48kHz/96kHz PWM` (whoops) vs. `BLHeli_32 / AM32` variable PWM, stator iron losses, winding copper heating $\dot{T}_{\text{coil}}$ (up to thermal demagnetization/smoke on jammed turtle-mode props!), and regenerative active braking.

### 5.4 Real-Time Physical Aeroacoustics (Core 14)
Replaces pitch-shifted static WAV loops with physical synthesis: mixes **Gutin rotational thickness/loading tone** (driven by instantaneous per-blade $dL/dt$ during snap rolls—producing that unmistakable FPV **"prop bark / rip"** when blades slap their own LBM wake vortices!), broadband trailing-edge vortex shedding, and ESC PWM/motor stator whine.

---

## 6. Visual Integration ("Props in View", DLSS 4 & Rewind)

1. **Two-Stage Rotor Shader:**
   - **`< 850 RPM`:** True 3D blade mesh rotated by integrated phase $\theta_{i,b}$, using vertex clip-planes and bend offsets from Core 10's per-blade damage mask $s_{i,b}$.
   - **`>= 850 RPM`:** Procedural curved rotor-cone blur shader integrating blade occupancy across CMOS rolling-shutter exposure time, preserving strobe harmonics and chipped-tip transparency arcs.
2. **DLSS 4 & TAA Immunity:** Writes `1.0` into REDengine 4's Streamline **DLSS Reactive Mask** and RAGE's **TAA Responsive Stencil** for frame standoffs, ducts, and rotor cones; hooks swapchain present **post-DLSS Multi-Frame Generation** for razor-sharp MAX7456 / HDZero / Walksnail OSD rendering.
3. **Foreground Near-Plane Pass (`z_near = 0.005m`):** Renders the local chassis (`18–55 mm` from lens) cleanly without clipping before applying camera lens distortion and RTX 5070 5.8 GHz multipath analog tear / digital macroblocking.
4. **Zero-Latency RAM Instant Rewind (`F9`):** Because `768 MB` of locked DDR5 RAM records state snapshots continuously, pressing `F9` after clipping a neon sign rewinds drone state + LBM wake seed 5–30 seconds instantly with zero loading screen.

---

## 7. Host Game Integration Matrix (*Cyberpunk 2077* vs. *RDR2*)

| Layer | *Cyberpunk 2077* (REDengine 4 / DX12) | *Red Dead Redemption 2* (RAGE / Vulkan & DX12) |
| :--- | :--- | :--- |
| **Plugin Stack** | Native C++20 **`RED4ext`** + **`ArchiveXL`** custom `.ent`/`.mesh` frames (bypasses *Night City FPV*'s CET Lua + RTTI overhead and render-coupled tick jitter). | Native **`ScriptHookRDR2` `.asi`** shim, wired via locked DDR5 shared memory to the `libfpv-hetero` CCD1/CUDA backend. |
| **World & AI Anchor** | Keep V anchored at a "field goggles rig" while piloting a native `entEntity` drone; maintains dual-bubble sector streaming, minimap, NCPD/turret detection, and Smart-weapon lock warnings. | Keep Arthur/John anchored while holding secondary RAGE streaming focus (`SET_FOCUS_POS_AND_VEL`) on the quad; integrates lawmen/NPC gunfire hitscan directly into per-blade/frame damage. |
| **Geometry Pipeline** | Extracts raw REDengine **PhysX 4** static/kinematic triangles on CCD0 once per entered `32m` spatial cell -> pushes to CCD1's **`3.0 GB` RAM `Jolt` + `NanoVDB` cache**. | Extracts RAGE static collision bounds + dynamic trains/wagons into CCD1's RAM cache; maps foliage material IDs to canopy drag + twig prop-strike probability. |
| **Environmental CFD** | Injects megabuilding street-canyon wind profiles, HVAC exhaust plumes, and passing AV/NCART velocity vectors into the RTX 5070's $256^3$ outer LBM grid. | Injects RAGE dynamic weather gusts, canyon thermal updrafts, waterfall/river boundary velocities, and steam-train exhaust plumes into the $256^3$ outer LBM grid. |

---

## 8. Open-Source Stack & License Compliance

- **GPL-3.0 Core (`libfpv-hetero-daemon` or GPL Plugin):** `hammerill/libfpv`, `AJ92/SimITL` (Betaflight 2025.12), `ExpressLRS/ExpressLRS` (`crsf_protocol`), plus MIT-licensed `BossHobby/QUICKSILVER` when linked into the daemon.
- **Permissive MIT / Apache-2.0 / BSD / Public Domain Modules:** `jrouwe/JoltPhysics` (MIT), `AcademySoftwareFoundation/openvdb` `NanoVDB` (Apache-2.0), `UIUC Propeller & Airfoil Databases` + `ramcdona/PropDBTools` (BSD-2-Clause) + `peterdsharpe/NeuralFoil` (MIT), `wopss/RED4ext.SDK`, `psiberx/cp2077-archive-xl`, `psiberx/cp2077-codeware`, `NVIDIA-RTX/Streamline` (MIT), `NVIDIA/warp` (Apache-2.0), plus clean-room CUDA `sm_120` D3Q19 `FP16S` LBM kernels based on published `Esoteric Pull` / Cumulant LBM papers.

---

## 9. Lock-Free Heterogeneous Dataflow Diagram

```text
┌────────────────────────────── AMD RYZEN 9 9950X (96 GB DDR5) ──────────────────────────────┐
│                                                                                            │
│  [CCD0: Cores 0-7 | 32MB L3]                 [CCD1: Cores 8-15 | Isolated 32MB L3]         │
│   ├─ Cyberpunk 2077 / RDR2 Engine             ├─ Core 8 (64kHz AVX-512): 6DOF + 16-St BEMT │
│   ├─ RED4ext / ScriptHook Pose Reader         ├─ Core 9 (2-8kHz): SimITL / Quicksilver FC  │
│   └─ New 32m Cell Extractor ──(Lock-Free)──►  ├─ Core 10 (32kHz): Jolt Swept Blade/Duct CCD│
│                                               ├─ Cores 11-13: Async AVX-512 NanoVDB Builder│
│  [4.0 GB VirtualLock Large-Page DDR5 Arena]   ├─ Core 14 (48kHz): Physical Prop Bark Audio │
│   ├─ 1.5 GB District Jolt BVH Cache           └─ Core 15 (1kHz): CUDA Dispatcher & .bbl    │
│   ├─ 1.5 GB Pre-Built NanoVDB Tile Atlas               │                     ▲             │
│   └─ 768 MB Instant Rewind + 8kHz Blackbox             │ (12MB Active Bricks)│ (256B Zero  │
└────────────────────────────────────────────────────────┼─────────────────────┼─ Copy Map) ─┘
                                                         ▼   PCIe 5.0 x16      │
┌─────────────────────────── NVIDIA RTX 5070 (12 GB GDDR7, sm_120) ──────────────────────────┐
│  [44 SMs + All Tensor/RT Cores: Host Game + DLSS 4 MFG + 2-Stage Rotor & Post-MFG OSD]     │
│  [4 SMs Green Context | 648 MB Static VRAM Arena (< 1 GB Cap)]:                            │
│   ├─ 20 MB Inner 64³ FP16S LBM Wake (1000 Hz, Pinned in 48 MB L2 Cache)                    │
│   ├─ 598 MB Outer 256³ FP16S Street/Canyon LBM (250 Hz, GDDR7 Streaming)                   │
│   └─ 12 MB Active NanoVDB Window + 12 MB 5.8 GHz Multipath RF DX12/VK Shared Texture       │
└────────────────────────────────────────────────────────────────────────────────────────────┘
```
