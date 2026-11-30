# Master Technical Specification: `libfpv-hetero` (Zen 5 + Blackwell HIL/CFD Integration)

**Project Repository:** `RealDrone-FPV` (`libfpv-hetero` Core Runtime)  
**Target Host Engines:** *Cyberpunk 2077* (REDengine 4 / DX12, PhysX 3.4.2) & *Red Dead Redemption 2* (RAGE / Vulkan & DX12)  
**Target Reference CPU:** AMD Ryzen 9 9950X (`Granite Ridge` Zen 5, 16C/32T across Dual CCDs @ up to 5.80 GHz, 16 MiB L2 + 64 MiB L3 [2×32 MiB], Native 512-bit AVX-512; `AVX2` fallback supported)  
**Target System Memory:** 96 GB Dual-Channel DDR5 (`2×48 GB`; **`8.0 GiB` Primary Non-Pageable Large-Page Arena** on `>=64 GiB` hosts, scaling down automatically via 3-tier allocator on 16–32 GB hosts)  
**Target Reference GPU:** NVIDIA GeForce RTX 5070 (`GB205` Blackwell, `sm_120`, 48 SMs / 6,144 CUDA Cores, 48 MiB L2 Cache [`30.00 MiB` max persisting], 12 GB GDDR7 @ 672 GB/s, PCIe 5.0 x16)  
**Static GPU Allocation:** **`172 MiB`** (`Balanced128` default, `81.8 GB/s` GDDR7) or **`710 MiB`** (`HighDomain256`, `161.5 GB/s` GDDR7) — unconstrained by artificial 1 GB caps, sized strictly by GDDR7 bus headroom and L2 residency  
**Core Upstream Base:** [`hammerill/libfpv`](https://github.com/hammerill/libfpv) (`-DLIBFPV_SPLIT_PROCESS=ON`, Betaflight 2025.12 `SimITL` + C ABI + MAX7456/HD OSD + WebSocket `5761`)

> [!NOTE]
> For full closed-form equations, C++20/C11/CUDA 13.4/HLSL implementations, and primary-source header/silicon verification, see [**`ARCHITECTURE_AND_MATH.md`**](ARCHITECTURE_AND_MATH.md) and [**`ABI_AUDIT_LOG.md`**](ABI_AUDIT_LOG.md).

---

## 1. System Vision & Asymmetric Hardware Partitioning

1. **Dual-CCD Asymmetric Silicon Isolation (`-DLIBFPV_SPLIT_PROCESS=ON`):**
   - **CCD0 (Physical Cores 0–7 | `32 MiB` L3, `LLC=0`):** Reserved 100% for the Host Game (*Cyberpunk 2077* / *RDR2* render, script, audio, and asset streaming threads) + throttled `RED4ext` / `ScriptHookRDR2` spatial chunk extractor. Confined via `SetProcessDefaultCpuSets` (Win32) / `L3=0` `cpuset` (Linux).
   - **CCD1 (Physical Cores 8–15 | Isolated `32 MiB` L3, `LLC=1`):** Pinned exclusively to `libfpv-server` via topology-queried `SetThreadSelectedCpuSets` + MMCSS `"Pro Audio"` (`AVRT_PRIORITY_CRITICAL`), with SMT siblings masked off on hard-realtime cores so Windows Game Mode never parks or throttles CCD1.
2. **Sub-Stepped Zen 5 512-bit AVX-512 Vectorization (`64 kHz` Physics inside `8 kHz` Frames):**
   - One `zmm` register holds **16 `float`s** (`64 B` cache line)—evaluating all **16 radial stations** of a rotor blade (inflow kinematics, 360° Re-scaled Viterna–Corrigan polars, Prandtl tip/root loss, `__mmask16` damage clipping, and 2-mode flap/twist aeroelasticity) in **one branchless SIMD pass**.
   - Rather than risking `15.625 µs` OS thread wakeup jitter, Core 8 runs **8 back-to-back AVX-512 sub-steps of $\Delta t = 15.625\text{ µs}$ (`64 kHz`)** per `125 µs` (`8 kHz` `ICM-42688-P`) virtual IMU frame (or `20` sub-steps per `312.5 µs` `BMI270` frame), with a clean `2×8` float `AVX2` fallback for single-CCD / Intel systems.
3. **Scalable `8.0 GiB` Non-Pageable DDR5 World, Rewind & Telemetry Arena (`96 GB` Host):**
   - Retains an entire **$2\text{ km} \times 2\text{ km}$ Night City / Saint Denis district (`4.0 GiB` LRU `JoltPhysics` BVH + pre-built `2,048 B` `SdfMaterialBrick` atlas)** in `2 MiB` Large/Huge Pages so re-flying lines never re-queries the host engine.
   - Dedicates **`2.0 GiB`** to lossless **`8 kHz` `.bbl` Blackbox telemetry** and rolling **`64 kHz` `F9` Instant Rewind** state/wake snapshots with zero SSD write stutters.
4. **RTX 5070 Blackwell (`sm_120`) 8-SM Green Context Acceleration:**
   - Live silicon verification on `GB205` confirms `minSmPartitionSize = 8`, `smCoscheduledAlignment = 8`, and `persistingL2CacheMaxSize = 30.00 MiB`.
   - Isolates **`8 SMs`** inside a CUDA 13.4 Green Context—leaving **`40 SMs` and `>11 GB` of GDDR7** untouched for Path Tracing + DLSS 4 Multi-Frame Generation—running an L2-pinned **`4,000 Hz` $64^3$ Esoteric-Pull inner wake (`12 MiB`)**, a bandwidth-safe **`500 Hz` $128^3$ (`78 MiB`) or `125 Hz` $256^3$ (`616 MiB`) Esoteric-Pull outer canyon solver**, a **`64 MiB` active `SdfMaterialBrick` window**, and **5.8 GHz ITU-R P.2040-3 multipath RF ray-marching**.
5. **Firmware-in-the-Loop & Physical Aeroacoustics:**
   - Real **Betaflight 2025.12 (`SimITL`)** (plus optional Stage 4 `BossHobby/QUICKSILVER`), asynchronous `125–1,000 Hz` ExpressLRS 11-bit gating, forward-splatted **Farassat Formulation 1A** "prop bark" synthesis, and 2-stage CMOS rolling-shutter rotors protected by `sl::kBufferTypeReactiveMaskHint` (`= 36`).

---

## 2. Ryzen 9 9950X CCD1 Core-Pinning Topology

Resolved dynamically at startup via `GetSystemCpuSetInformation` (`LastLevelCacheIndex` + `CoreIndex` on Win32) or `/sys/devices/system/cpu/cpu*/cache/index3/id` (Linux — see [`HARDWARE_TOPOLOGY.md`](HARDWARE_TOPOLOGY.md)):

| CCD1 Physical Core | Win32 Logical (Primary / SMT) | Linux Logical (Primary / SMT) | Assigned Subsystem | Rate / Trigger | L3 / SIMD Profile |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Core 8** | Thread 16 / *17 Parked* | CPU 8 / *24 Parked* | **Master HIL Loop:** `8×` sub-stepped `64 kHz` (`15.625 µs`) 6-DOF, AVX-512 16-station BEMT, 2-mode blade flex, whoop ducts, 2-RC LiHV/LiPo sag, silicone grommet + AAF virtual IMU. | **`8.0 / 3.2 kHz` Frame** (`64 kHz` $\Delta t$) | `fp64` rigid body + `fp32` AVX-512 (`zmm0–zmm31`); 100% `48 KB` L1D resident. |
| **Core 9** | Thread 18 / *19 Parked* | CPU 9 / *25 Parked* | **Firmware & ELRS Bus Gate:** Steps `SimITL` (Betaflight 2025.12, `TASK_GYROPID_DESIRED_PERIOD=125`) + `SDL3`/`hidapi` `1 kHz` USB polling + jittered `125–1,000 Hz` 11-bit CRSF gate. | **`8.0 / 3.2 kHz` FC** + **`1 kHz` USB** | Isolates branch-dense firmware C code from Core 8's predictor via L3 SPSC line (`< 12 ns`). |
| **Core 10** | Thread 20 / *21 Parked* | CPU 10 / *26 Parked* | **High-Rate `JoltPhysics` Swept CCD:** Swept blade-tip arc & viscoelastic whoop-duct torus (`μ_k ≈ 0.18`) queries vs. `4.0 GiB` LRU `Jolt` BVH; updates `__mmask16` intact span & plastic bend. | **`16 kHz – 32 kHz`** | Hot local BVH nodes stay resident inside CCD1's `32 MiB` L3 cache. |
| **Cores 11–13** | Threads 22–27 (Worker Pool) | CPUs 11–13, 27–29 (Worker Pool) | **Async `Jolt` Mesh & `SdfMaterialBrick` Compiler:** Voxelizes incoming PhysX 3.4.2 / RAGE `32m` chunks into immutable `JPH::MeshShape`s and `2,048 B` `8³` SDF + ITU material bricks. | **Async Queue (`60–250 Hz`)** | Eliminates GPU SDF build kernels; stages dirty bricks into pinned PCIe 5.0 memory. |
| **Core 14** | Threads 28–29 | CPUs 14, 30 | **Farassat Formulation 1A Aeroacoustics:** Evaluates `192` blade-station dipoles from `64 kHz` inertial $\dot{\mathbf{F}}_k$ and forward-splats via 4-tap Lagrange fractional delay to `48 kHz` stereo. | **`64 kHz -> 48 kHz` Ring** | Pure AVX-512 dipole + motor harmonic synthesis; drained via `fpv_audio_read`. |
| **Core 15** | Threads 30–31 | CPUs 15, 31 | **CUDA Graph Dispatcher, Blackbox & Configurator Bridge:** Updates `cudaGraphExecMemcpyNodeSetParams`, triggers `cudaGraphLaunch`, drains `.bbl` ring, and serves `ws://localhost:5761`. | **`500 / 1,000 Hz` / Event** | Keeps OS/driver syscalls and WDDM/kernel transitions completely off Cores 8–10. |

---

## 3. Multi-Rate Clock Hierarchy & Subsonic Stability Spec

| Clock Tier | Frequency | Period ($\Delta t$) | Executor | Exact Subsystem Operations |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 0: Master Mechanical & Electrical** | `64 kHz` *(sub-stepped)* | `15.625 µs` | **9950X Core 8 (`AVX-512`)** | `fp64` 6-DOF state, 16-station BEMT, 2-mode flap/twist ODEs, Bellmouth/crossflow duct forces, 2-RC LiHV/LiPo sag, grommet/AAF IMU synthesis, Farassat $\dot{\mathbf{F}}_k$ export. |
| **Tier 1: Swept Contact & Blade Damage** | `32 kHz` | `31.25 µs` | **9950X Core 10 (`Jolt`)** | Swept blade-tip & viscoelastic duct torus CCD; updates `intact_mask` (`__mmask16`), modal inertias $(I_\beta, I_\theta)$, and centrifugal imbalance $\Delta(mr)_{m,b}$. |
| **Tier 2: Virtual MEMS IMU & Flight Controller** | `8.0 kHz` / `3.2 kHz` | `125.0` / `312.5 µs` | **9950X Core 8 -> Core 9** | Exact `ICM-42688-P` ($D=8$, `125 µs`) or `BMI270` ($D=20$, alternating `312/313 µs` on `BF::micros_passed`) PIDF, RPM Dynamic Notch (`useDshotTelemetry`), `8 kHz` `.bbl` write. |
| **Tier 3: Inner Near-Body GPU LBM Wake** | **`4,000 Hz`** | **`0.25 ms`** | **RTX 5070 (`8-SM` Green Ctx)** | Steps `12 MiB` L2-pinned $64^3$ Esoteric-Pull `FP16S` wake ($\Delta x_f = 0.05\text{ m}$, $3.2\text{ m}^3$, $c_{\text{lat}} = 200\text{ m/s}$, subsonic $\text{Ma}_{\text{lat}} = 0.390$ @ `45 m/s`); zero GDDR7 traffic. |
| **Tier 4: Outer Canyon LBM & 5.8 GHz RF** | **`500 Hz`** *(or `125 Hz`)* | `2.0 ms` *(or `8.0 ms`)* | **RTX 5070 (`8-SM` Green Ctx)** | Steps world-quantized Esoteric-Pull outer canyon wake ($128^3$ `78 MiB` @ `500 Hz` default, or $256^3$ `616 MiB` @ `125 Hz`) + 33-ray 5.8 GHz ITU multipath RF solver. |
| **Tier 5: ExpressLRS Control Link Gate** | `125 – 1,000 Hz` | `8.0 – 1.0 ms` | **9950X Core 9 (ELRS Gate)** | Quantizes `1 kHz` USB HID sticks to 11-bit CRSF (`172..1811`) with crystal drift & jitter, gating `SimITL`'s `RX_FRAME_COMPLETE` / `RX_FRAME_DROPPED`. |
| **Tier 6: Host Render & World Sync** | `60 – 240 Hz` | Variable | **9950X CCD0 + RTX 5070 (`40 SMs`)** | `z_near = 0.005 m` CMOS rolling-shutter rotor pass (`kBufferTypeReactiveMaskHint = 36`), post-MFG OSD/RF composite, throttled `32m` world cell extraction. |

---

## 4. Memory Architecture (`12 GB` GDDR7 GPU + `96 GB` DDR5 Host)

### 4.1 RTX 5070 (`sm_120`) Static VRAM Arena (Single Startup `cudaMalloc`, Bandwidth-Governed)

| GPU Buffer Name | Dimensions & Precision | Exact Size | Residency & Bandwidth Policy |
| :--- | :--- | :--- | :--- |
| **1. Inner $64^3$ Esoteric-Pull Wake + Macro + Flags** | $1 \times 64^3 \times 19 \times \text{FP16S}$ + $64^3 \times 4\text{ FP16}$ + $64^3\text{ u8}$ | **`12.0 MiB`** | **100% Pinned in `30 MiB` Persisting L2** (`hitRatio = 1.0f`, `~0 GB/s` GDDR7 traffic @ `4 kHz`) |
| **2. Outer Canyon Esoteric-Pull Grid + Flags** | **`128³` Balanced (`500 Hz`)** *or* **`256³` High-Domain (`125 Hz`)** | **`78.0 MiB`** *or* **`616.0 MiB`** | `cudaAccessPropertyStreaming` (`81.8 GB/s` Balanced / `161.5 GB/s` High-Domain — preserves Path Tracing FPS) |
| **3. Active Sparse `SdfMaterialBrick` Window** | Double-buffered `2 × 32 MiB` (`16,384` `2,048 B` `8³` bricks/bank) | **`64.0 MiB`** | Async PCIe 5.0 DMA via `cudaGraphExecMemcpyNodeSetParams`; $O(1)$ Morton spatial hash |
| **4. 5.8 GHz ITU Multipath RF + Shared Link Tex** | 33-ray state + `512 × 512` `RGBA16F` DX12/VK external interop | **`12.0 MiB`** | External semaphore interop with post-MFG shader |
| **5. CUDA Graph, Actuator Splat & 64-Station Probe** | Control block + rotor force splat + wake trilinear probe | **`6.0 MiB`** | Device-resident persistent graph scratch |
| **TOTAL STATIC VRAM ALLOCATED** | **Single `cudaMalloc` (Zero Runtime Allocations)** | **`172.0 MiB`** *(Balanced)* / **`710.0 MiB`** *(High-Domain)* | **Leaves `11.3 – 11.8 GiB` Free on 12 GB RTX 5070** |

### 4.2 Ryzen 9 9950X Non-Pageable DDR5 Arena (`8.0 GiB` Primary on `>=64 GiB` Hosts; 3-Tier Scalable)

| Host DDR5 Sub-Arena | Primary Size (`96 GB` Host) | Fallback (`16–32 GB` Host) | Purpose |
| :--- | :---: | :---: | :--- |
| **1. District `JoltPhysics` BVH + `SdfMaterialBrick` LRU Cache** | `4,096 MiB` | `512 – 1,024 MiB` | Caches full static/kinematic `JPH::MeshShape`s and pre-built `8³` SDF + ITU material bricks across a $2\text{ km} \times 2\text{ km}$ Night City / RDR2 region. |
| **2. Lossless `64 kHz` `F9` Rewind + `8 kHz` `.bbl` Ring** | `2,048 MiB` | `256 MiB` | Instant zero-loading-screen crash rewind (`5–60 s`) + asynchronous lossless Betaflight Blackbox recording (`FpvBlackboxRing`). |
| **3. Pinned PCIe 5.0 Staging, Airfoil LUTs & IPC Rings** | `512 MiB` | `128 MiB` | `cudaHostRegister` DMA brick staging, 360° polar tables, Farassat 65,536-sample audio ring, and lock-free SPSC shared-memory fast-path. |
| **4. Reserved Headroom Inside `2 MiB` Large-Page Block** | `1,536 MiB` | `128 – 640 MiB` | Contiguous reserve for multi-preset switching and telemetry analysis without dynamic OS page faults. |

---

## 5. Host Game Integration Matrix (*Cyberpunk 2077* vs. *Red Dead Redemption 2*)

| Layer | *Cyberpunk 2077* (REDengine 4 / DX12) | *Red Dead Redemption 2* (RAGE / Vulkan & DX12) |
| :--- | :--- | :--- |
| **Plugin Stack** | Native C++20 **`RED4ext.SDK`** + **`ArchiveXL`** + **`Codeware`** client shim (`MIT` IPC boundary to `libfpv-server`). | Native **`ScriptHookRDR2` `.asi`** client shim (`MIT` IPC boundary to `libfpv-server`). |
| **World Streaming** | V (`PlayerPuppet`) anchors launch spot while `CameraSystem` + predictive observer entity ($\mathbf{p} + 0.5\mathbf{v}$) streams Night City sectors. | Arthur/John anchored at home while `SET_FOCUS_POS_AND_VEL` (`0x25F6EF88664540E2`) + `SET_HD_AREA` streams RAGE sectors (`CLEAR_FOCUS` `0x86CCAF7CE493EFBE` on exit). |
| **Collision Extraction** | Resolves `PxGetPhysics` (`PhysX3_x64.dll` 3.4.2) using ABI-aligned `PxShape.h` (slot 6 `getReferenceCount()`), `PX_DEFAULT_CLIENT`, and **`1,024 m` Scene 0 origin offset**; extracts `eTRIANGLEMESH`, `eBOX`, `eCONVEXMESH`, `eHEIGHTFIELD` while skipping character capsules. | Prologue-checked RAGE static bound reader paired with patch-proof `START_SHAPE_TEST_CAPSULE` (`0x28579D1B8F8AAC80`) lookahead sweep fan. |
| **DLSS 4 & OSD** | `z_near = 0.005 m` rotor pass tags `sl::kBufferTypeReactiveMaskHint` (`= 36`) via `slSetTagForFrame`; OSD uses `kBufferTypeUIColorAndAlpha` (`= 23`) or post-MFG swapchain `Present`. | `RDR2.exe` uses RAGE TAA + direct `nvngx_dlss.dll` (`no sl.interposer.dll`); `MinHook` `vkQueuePresentKHR` / `Present` hook renders `z_near = 5 mm` rolling-shutter rotors **post-TAA / post-DLSS** + OSD/RF with zero TAA ghosting. |

---

## 6. Lock-Free Heterogeneous Dataflow Diagram

```text
┌────────────────────────────── AMD RYZEN 9 9950X (96 GB DDR5) ──────────────────────────────┐
│                                                                                            │
│  [CCD0: Cores 0-7 | 32 MiB L3]                [CCD1: Cores 8-15 | Isolated 32 MiB L3]      │
│   ├─ Cyberpunk 2077 / RDR2 Engine              ├─ Core 8 (8kHz×8=64kHz): AVX-512 16-St BEMT│
│   ├─ RED4ext / ScriptHook SPSC Client          ├─ Core 9 (8/3.2kHz): SimITL + 11b ELRS Gate│
│   └─ PhysX 3.4.2 / RAGE Cell Extractor ─────►  ├─ Core 10 (32kHz): Jolt Swept Blade/Duct   │
│      (1024m Origin + Slot-6 Safe)              ├─ Cores 11-13: Jolt + 2KB SdfMaterialBrick │
│  [8.0 GiB Scalable Large-Page DDR5 Arena]      ├─ Core 14 (64k->48kHz): Farassat 1A Audio  │
│   ├─ 4.0 GiB 2km² Jolt BVH + SDF Brick LRU     └─ Core 15: CUDA Graph DMA, .bbl & :5761 WS │
│   └─ 2.0 GiB F9 Instant Rewind + 8kHz .bbl              │                     ▲            │
└─────────────────────────────────────────────────────────┼─────────────────────┼─ (64-St    │
                                                          ▼   PCIe 5.0 x16      │   Wake)    │
┌─────────────────────────── NVIDIA RTX 5070 (12 GB GDDR7, sm_120) ──────────────────────────┐
│  [40 SMs + All Tensor/RT Cores: Host Game + DLSS 4 MFG + z_near=5mm Rotor + Post-MFG OSD]  │
│  [8 SMs Green Context | 172 MiB Balanced / 710 MiB High-Domain Static VRAM Arena]:         │
│   ├─ 12 MiB Inner 64³ Esoteric-Pull FP16S Wake (4,000 Hz, 100% Pinned in 30 MiB L2)        │
│   ├─ 78 MiB (128³ @ 500 Hz) or 616 MiB (256³ @ 125 Hz) Outer Canyon Esoteric-Pull LBM      │
│   └─ 64 MiB Active SdfMaterialBrick Window + 12 MiB 5.8 GHz ITU Multipath RF Interop       │
└────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 7. Anti-Spec-Creep Execution Gates & Explicit Non-Goals

To ship cleanly without stalling inside closed-source game processes, implementation is gated across **four strict, testable stages**:

1. **Stage 1 — Standalone `libfpv-hetero` HIL + $64^3$ L2 LBM + Farassat 1A Testbed (`Zero Game Process Dependency`):**
   - Bring up CCD1 pinning, scalable DDR5 arena (`AVX-512` + `AVX2` fallback), `64 kHz` sub-stepped 16-station BEMT + 2-RC sag, `SimITL` (`8 kHz` / `3.2 kHz` + 11-bit ELRS gate + `.bbl` ring), RTX 5070 `8-SM` Green Context $64^3$ `4 kHz` L2 wake, `32 kHz` `JoltPhysics` swept blade chipping, and Farassat 1A "prop bark" inside a fast standalone test harness (<2 s iteration loop).
2. **Stage 2 — *Red Dead Redemption 2* Primary Integration (`RDR2.exe` `1.0.1491.50` @ `/run/media/bitloop/DREAD/Red Dead Redemption 2/`):**
   - Connect `realdrone_rdr2.asi` (`ScriptHookRDR2`) via zero-copy `Z:\dev\shm\realdrone_fpv_shm` SPSC shared memory to native Linux `libfpv-hetero-server` on CCD1, wire `SET_FOCUS_POS_AND_VEL` (`0x25F6EF88664540E2`) dual streaming + `START_SHAPE_TEST_CAPSULE` (`0x28579D1B8F8AAC80`)/static bound caching, and hook `vkQueuePresentKHR` (`MinHook` + `Vulkan-Headers`) for zero-TAA-ghosting `z_near = 0.005 m` CMOS rolling-shutter rotors & OSD at `2560×1440 @ 144 Hz`.
3. **Stage 3 — Outer Canyon LBM + Volumetric 5.8 GHz ITU Multipath RF:**
   - Enable the nested world-quantized outer canyon grid (`128³ @ 500 Hz` / `256³ @ 125 Hz` across Saint Denis alleys, saloons, river gorges, and steam-train wakes), Filippova–Hänel halo coupling, 33-ray 5.8 GHz RHCP/LHCP Fresnel + knife-edge diffraction ray-marcher, and Analog NTSC / HDZero 36-slice link shaders.
4. **Stage 4 *(Deferred until Cyberpunk install)* — *Cyberpunk 2077* (`RED4ext` + PhysX 3.4.2 + DLSS 4 MFG) & `QUICKSILVER` Backend:**
   - Bring up `cp2077_red4ext` (`PhysX3_x64.dll` Scene 0 `1,024 m`-origin / `PxShape` slot-6 extractor + `sl::kBufferTypeReactiveMaskHint = 36` + post-MFG OSD) and wire the portable C11 `quicksilver_sitl_shim.c` into `FpvFirmwareVTable`.

### Explicit Non-Goals (Cut Spec Creep)
- **No redundant byte-level UART CRSF serializer/parser:** `SimITL` `#undef`s `USE_SERIALRX_CRSF`; 11-bit quantization + `SimITL`'s patched `rxRcFrameStatus` achieves bit-identical Betaflight `rc_smoothing` behavior with zero dead protocol code.
- **No GPU triangle-to-SDF voxelizer kernels:** CPU Cores 11–13 compile `2,048 B` `SdfMaterialBrick`s asynchronously in DDR5, keeping the `8-SM` GPU Green Context 100% dedicated to LBM and RF ray-marching.
- **No warhead / combat / multiplayer scope bloat (`LIBFPV_KAMIKAZE` disabled):** Pure flight dynamics, aerodynamics, RF physics, and audiovisual fidelity.
