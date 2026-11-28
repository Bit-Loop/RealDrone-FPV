<div align="center">

# RealDrone-FPV

### **64 kHz Hardware-in-the-Loop FPV Drone & Real-Time GPU Lattice-Boltzmann CFD Engine for Open-World AAA Games**

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3%20%2F%20MIT%20Client-blue.svg)](LICENSE)
[![CPU: Zen 5 AVX-512](https://img.shields.io/badge/CPU-Zen%205%20512--bit%20AVX--512%20%40%2064%20kHz-ED1C24.svg)](docs/HARDWARE_TOPOLOGY.md)
[![GPU: CUDA Blackwell sm_120](https://img.shields.io/badge/GPU-CUDA%2013%20Blackwell%20%28648%20MB%20VRAM%29-76B900.svg)](docs/SPECIFICATION.md#4-exact-memory-budgets-648-mb-vram--40-gb-locked-ddr5-ram)
[![Firmware: Betaflight 2025.12 & Quicksilver](https://img.shields.io/badge/HIL-Betaflight%202025.12%20%7C%20Quicksilver-FF8C00.svg)](docs/SPECIFICATION.md#3-multi-rate-clock-hierarchy--timing-spec)
[![Targets: Cyberpunk 2077 & RDR2](https://img.shields.io/badge/Targets-Cyberpunk%202077%20%7C%20RDR2-FCEE0A.svg)](docs/SPECIFICATION.md#7-host-game-integration-matrix-cyberpunk-2077-vs-rdr2)

*Fly real Betaflight 2025.12 & Quicksilver firmware through Night City megabuildings and Saint Denis saloons—backed by 64 kHz 16-station azimuthal BEMT blade aeroelasticity, 32 kHz swept blade-chipping CCD, live GPU 3D Lattice-Boltzmann vortex wakes, physical "prop bark" aeroacoustics, and 5.8 GHz multipath RF ray-marching.*

[**Master Technical Spec**](docs/SPECIFICATION.md) · [**Hardware & CCD Topology**](docs/HARDWARE_TOPOLOGY.md) · [**Dependency & License Manifest**](docs/DEPENDENCY_MANIFEST.md) · [**Research Notes**](docs/RESEARCH_NOTES/README.md)

</div>

---

> [!IMPORTANT]
> **Project Status — Active Architecture & Deep Research Phase (`v0.1-prep`)**  
> All upstream firmware (`libfpv`, `SimITL`, `Betaflight 2025.12`, `Quicksilver`, `ExpressLRS`), physics/SDF engines (`JoltPhysics`, `OpenVDB/NanoVDB`, `Streamline`), game SDKs (`RED4ext.SDK`, `ArchiveXL`, `Codeware`, `ScriptHookRDR2-SDK`), and wind-tunnel datasets (`UIUC Propeller DB Vols 1–4` + `1,600+ Selig Airfoils`) are wired and bootstrapped. Deep-research validation of the mathematical kernels is underway prior to Phase 1 implementation.

---

## Why `RealDrone-FPV` Exists

Existing game drone mods couple simple rigid-body forces to jittery render-frame ticks (`60–120 Hz`), while standalone FPV simulators fly inside sterile, static arenas. **`RealDrone-FPV`** (powered by the **`libfpv-hetero`** runtime built atop [`hammerill/libfpv`](https://github.com/hammerill/libfpv)) turns living AAA worlds—***Cyberpunk 2077* (REDengine 4 / DX12)** and ***Red Dead Redemption 2* (RAGE / Vulkan & DX12)**—into uncompromising hardware-in-the-loop (HIL) aerodynamic testbeds **without starving the host game of CPU caches or VRAM**:

- **Zero Game-Thread Pollution (Dual-CCD Silicon Isolation):** On a 16-core **AMD Ryzen 9 9950X**, **CCD0 (`Cores 0–7`, `32 MB` L3)** belongs 100% to the game engine. **CCD1 (`Cores 8–15`, isolated `32 MB` L3)** is pinned exclusively to `libfpv-hetero` with SMT siblings parked on hard-realtime cores.
- **`64 kHz` (`15.625 µs`) Single-Cycle AVX-512 BEMT + Blade Flex:** Evaluates all **16 radial stations** of a rotor blade in a single 512-bit `zmm` SIMD pass (`< 1.8 µs`)—capturing UIUC Reynolds/Mach polars, polycarbonate whoop prop washout on punch-outs, bellmouth duct lip suction, and permanent `__mmask16` blade chipping/bending with organic $1\text{P}/B\text{P}$ gyro vibration harmonics.
- **`648 MB` Static VRAM GPU CFD & 5.8 GHz RF (`< 1 GB` Hard Cap):** Uses a **4-SM CUDA Green Context** on an **NVIDIA RTX 5070 (`sm_120`)**—leaving **44 of 48 SMs and >11 GB of GDDR7** untouched for Path Tracing + DLSS 4 Multi-Frame Generation—while running a **`1,000 Hz` L2-pinned $64^3$ near-body LBM wake**, a **`250 Hz` $256^3$ street-canyon LBM solver**, and **volumetric 5.8 GHz Fresnel multipath RF degradation**.
- **`4.0 GB` Non-Paged `2 MB` HugePage DDR5 World & Rewind Arena:** Caches entire $1.5\text{ km} \times 1.5\text{ km}$ Night City / RDR2 collision districts (`JoltPhysics` BVH + pre-built `NanoVDB` SDF bricks) in locked system RAM—saving `276 MB` of VRAM and powering **zero-loading-screen `F9` Instant Rewind** + 30 minutes of lossless `8 kHz` `.bbl` Blackbox telemetry.
- **Physical "Prop Bark" Aeroacoustics & DLSS 4 Immunity:** Synthesizes `48 kHz` Gutin rotational thickness/loading tones directly from per-blade $dL/dt$ wake-vortex slaps, renders 2-stage chipped/rolling-shutter "Props in View" protected by **DLSS 4 Reactive Masks**, and composites crisp MAX7456 / HDZero / Walksnail OSD **post-Multi-Frame Generation**.

---

## Lock-Free Heterogeneous Dataflow (`libfpv-hetero`)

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

---

## Multi-Rate Clock Hierarchy & Resource Budgets

| Clock Tier | Rate ($\Delta t$) | Executor | Responsibility |
| :--- | :--- | :--- | :--- |
| **Tier 0: Master Aero & Powertrain** | **`64 kHz`** (`15.625 µs`) | 9950X **Core 8** (`AVX-512`) | `fp64` 6-DOF, 16-station BEMT, blade twist/flap, whoop ducts, 2-RC LiPo sag, ESC back-EMF & thermal model |
| **Tier 1: Swept Contact & Damage** | **`32 kHz`** (`31.25 µs`) | 9950X **Core 10** (`JoltPhysics`) | Swept blade-arc & viscoelastic duct torus CCD vs. L3-hot BVH; updates `__mmask16` span & bend |
| **Tier 2: Virtual MEMS IMU** | **`3.2 / 8.0 kHz`** | 9950X **Core 8 -> 9** | Exact Bosch `BMI270` / TDK `ICM42688P` biquad AA filter, thermal bias walk, $1\text{P}/B\text{P}$ imbalance |
| **Tier 3: Flight Controller HIL** | **`2 / 4 / 8 kHz`** | 9950X **Core 9** (`SimITL`) | Real Betaflight 2025.12 / Quicksilver PIDF, RPM Dynamic Notch, 11-bit DShot + bidirectional eRPM |
| **Tier 4: GPU LBM Wake & 5.8 GHz RF** | **`1 kHz` / `250 Hz`** | RTX 5070 (**4-SM Green Ctx**) | $64^3$ L2-persisting inner wake (`20 MB`) + $256^3$ street/canyon LBM (`598 MB`) + 5.8 GHz RF multipath |
| **Tier 5: ExpressLRS RC Link Gate** | **`125 – 1,000 Hz`** | 9950X **Core 9** (`SDL3`/`hidapi`) | Latches `1 kHz` USB HID sticks into discrete CRSF packets (`150/250/500/F1000` Hz) with link jitter |
| **Tier 6: Host Render & World Sync** | **`60 – 240 Hz`** | 9950X **CCD0** + RTX 5070 (**44 SMs**) | 2-stage rotor shader, DLSS 4 Reactive Mask, post-MFG OSD, lock-free `32m` world chunk streaming |

---

## Repository Layout

```text
RealDrone-FPV/
├── docs/
│   ├── SPECIFICATION.md        # Complete Master Technical Specification (libfpv-hetero)
│   ├── HARDWARE_TOPOLOGY.md    # Verified 9950X + RTX 5070 profile & Linux/Win32 SMT APIC gotchas
│   ├── DEPENDENCY_MANIFEST.md  # Full submodule, SDK, dataset & GPLv3/MIT license map
│   └── RESEARCH_NOTES/         # Staged intake directory for deep-research kernel derivations
├── include/libfpv_hetero/      # Clean-room C ABI & lock-free shared-memory/PCIe packet contracts
├── src/
│   ├── daemon/                 # CCD1 topology pinning, 4.0 GB HugePage arena, F9 rewind & .bbl
│   ├── physics_bemt/           # Core 8: 64 kHz AVX-512 16-station BEMT, ducts & 2-RC powertrain
│   ├── collision_world/        # Core 10: 32 kHz Jolt swept CCD | Cores 11-13: AVX-512 NanoVDB
│   ├── firmware_hil/           # Core 9: Betaflight 2025.12 SimITL, Quicksilver & ELRS/CRSF gate
│   ├── audio_aero/             # Core 14: 48 kHz Gutin prop-bark & vortex-shedding synthesizer
│   ├── gpu_blackwell/          # Core 15 -> RTX 5070 4-SM Green Context FP16S LBM & 5.8 GHz RF
│   └── hosts/
│       ├── cp2077_red4ext/     # Cyberpunk 2077 native RED4ext + ArchiveXL + DLSS 4 shim
│       └── rdr2_rage/          # Red Dead Redemption 2 ScriptHookRDR2 .asi + RAGE shim
├── third_party/                # 14 pinned Git submodules (libfpv, Jolt, OpenVDB, Streamline, etc.)
├── data/                       # SHA-256 verified UIUC Propeller (Vols 1-4) & Selig Airfoil DBs
├── references/                 # Local untracked study clones of existing libfpv game ports
└── scripts/
    ├── bootstrap_all.sh        # One-command submodule + UIUC dataset + reference downloader
    └── verify_host_topology.sh # Audits CCD L3 groups, AVX-512, HugePages & CUDA sm_120
```

---

## Quick Bootstrap (Dependencies & Wind-Tunnel Datasets)

```bash
git clone https://github.com/Bit-Loop/RealDrone-FPV.git
cd RealDrone-FPV

# Pulls all 14 submodules + nested Betaflight/SimITL/SDL3 deps, downloads & verifies
# the UIUC Propeller & Airfoil databases (~88 MB compressed), and fetches reference ports:
./scripts/bootstrap_all.sh

# Audit your CPU CCD/L3 layout, AVX-512 flags, 2 MB HugePages, and NVIDIA GPU compute capability:
./scripts/verify_host_topology.sh
```

---

## Credits, Foundations & License

`RealDrone-FPV` stands on the shoulders of awesome open-source engineering across the FPV, VFX, physics, and modding communities:

- **[`hammerill/libfpv`](https://github.com/hammerill/libfpv)** by Kyril (*hammerill*) — Core drop-in FPV architecture, OSD pipeline, and C ABI foundation.
- **[`Betaflight`](https://github.com/betaflight/betaflight)**, **[`AJ92/SimITL`](https://github.com/AJ92/SimITL)**, **[`BossHobby/QUICKSILVER`](https://github.com/BossHobby/QUICKSILVER)** & **[`ExpressLRS`](https://github.com/ExpressLRS/ExpressLRS)** — Flight controller firmwares & RC link protocol.
- **[`jrouwe/JoltPhysics`](https://github.com/jrouwe/JoltPhysics)**, **[`AcademySoftwareFoundation/openvdb` (`NanoVDB`)](https://github.com/AcademySoftwareFoundation/openvdb)**, **[`NVIDIA/warp`](https://github.com/NVIDIA/warp)** & **[`NVIDIA-RTX/Streamline`](https://github.com/NVIDIA-RTX/Streamline)** — High-rate CCD, sparse SDF volumes, and DLSS 4 integration.
- **[UIUC Applied Aerodynamics Group](https://m-selig.ae.illinois.edu/props/propDB.html)** (Prof. Michael Selig et al.), **[`ramcdona/PropDBTools`](https://github.com/ramcdona/PropDBTools)** & **[`peterdsharpe/NeuralFoil`](https://github.com/peterdsharpe/NeuralFoil)** — Experimental wind-tunnel propeller & low-Reynolds airfoil datasets.
- **[`wopss/RED4ext.SDK`](https://github.com/wopss/RED4ext.SDK)**, **[`psiberx/cp2077-archive-xl`](https://github.com/psiberx/cp2077-archive-xl)**, **[`psiberx/cp2077-codeware`](https://github.com/psiberx/cp2077-codeware)** & **`ScriptHookRDR2`** — Host game modding ecosystems.

**License:** Distributed under **[GPL-3.0-or-later](LICENSE)** (matching `libfpv` and `Betaflight`). Clean-room IPC headers (`include/libfpv_hetero/`) and standalone host-shim interfaces are dual-licensed under **`GPL-3.0-or-later OR MIT`** ([`LICENSE-MIT`](LICENSE-MIT)) to support split-process (`LIBFPV_SPLIT_PROCESS`) deployments cleanly.

*Cyberpunk 2077® is a registered trademark of CD PROJEKT S.A. Red Dead Redemption 2® is a registered trademark of Take-Two Interactive Software, Inc. This project is an independent open-source simulation & research effort and is not affiliated with or endorsed by CD PROJEKT RED or Rockstar Games.*
