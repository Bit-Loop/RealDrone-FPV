<div align="center">

# RealDrone-FPV

### **64 kHz Hardware-in-the-Loop FPV Drone & Real-Time GPU Lattice-Boltzmann CFD Engine for Open-World AAA Games**

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3%20%2F%20MIT%20Client-blue.svg)](LICENSE)
[![CPU: Zen 5 AVX-512](https://img.shields.io/badge/CPU-Zen%205%20512--bit%20AVX--512%20%40%2064%20kHz-ED1C24.svg)](docs/HARDWARE_TOPOLOGY.md)
[![GPU: CUDA 13.4 Blackwell sm_120](https://img.shields.io/badge/GPU-RTX%205070%208--SM%20Green%20Ctx%20%284%20kHz%20L2%20LBM%29-76B900.svg)](docs/ARCHITECTURE_AND_MATH.md#workstream-3-blackwell-sm_120-8-sm-green-context-l2-pinned-esoteric-pull-lbm--sdfmaterialbrick-streaming)
[![Firmware: Betaflight 2025.12 & Quicksilver](https://img.shields.io/badge/HIL-Betaflight%202025.12%20%7C%20Quicksilver-FF8C00.svg)](docs/ARCHITECTURE_AND_MATH.md#workstream-5-multi-rate-simitl-betaflight-202512-quicksilver-shim-expresslrs-gate--blackbox-ring)
[![Targets: Cyberpunk 2077 & RDR2](https://img.shields.io/badge/Targets-Cyberpunk%202077%20%7C%20RDR2-FCEE0A.svg)](docs/SPECIFICATION.md#5-host-game-integration-matrix-cyberpunk-2077-vs-red-dead-redemption-2)

*Fly real Betaflight 2025.12 & Quicksilver firmware through Night City megabuildings and Saint Denis saloons—backed by 64 kHz 16-station azimuthal BEMT blade aeroelasticity, 32 kHz swept blade-chipping CCD, 4,000 Hz L2-pinned 3D Lattice-Boltzmann vortex wakes, Farassat Formulation 1A "prop bark" aeroacoustics, and 5.8 GHz ITU-R P.2040-3 multipath RF ray-marching.*

[**Architecture & Math Spec**](docs/ARCHITECTURE_AND_MATH.md) · [**Master System Spec**](docs/SPECIFICATION.md) · [**Primary-Source ABI & Silicon Audit**](docs/ABI_AUDIT_LOG.md) · [**Hardware Topology**](docs/HARDWARE_TOPOLOGY.md) · [**Dependency Manifest**](docs/DEPENDENCY_MANIFEST.md)

</div>

---

> [!IMPORTANT]
> **Project Status — Pre-Implementation Architecture & ABI Verification Complete (`v0.1-ready`)**  
> All equations, SIMD/CUDA/HLSL kernels, upstream SDK ABIs (`SimITL`, `Betaflight 2025.12`, `QUICKSILVER`, `NanoVDB.h`, `Streamline v2.14.16`, `Cyberpunk 2077 PhysX 3.4.2`), wind-tunnel datasets (`UIUC Propeller DB Vols 1–4` + `1,666 Selig Airfoils`), and live `Ryzen 9 9950X + RTX 5070 (sm_120)` hardware limits are verified and locked in for **Stage 1** bring-up.

---

## Why `RealDrone-FPV` Exists

Existing game drone mods couple simple empirical forces to render-frame ticks or synchronous script raycasts, while commercial standalone FPV sims fake propwash and whoop duct washout with heuristic multipliers inside static arenas. **`RealDrone-FPV`** (powered by the **`libfpv-hetero`** split-process runtime built atop [`hammerill/libfpv`](https://github.com/hammerill/libfpv)) brings uncompromising hardware-in-the-loop (HIL) aerodynamics into living AAA worlds—***Cyberpunk 2077* (REDengine 4 / DX12)** and ***Red Dead Redemption 2* (RAGE / Vulkan & DX12)**—without starving the host game of CPU caches or GDDR7 bandwidth:

- **Zero Game-Thread Pollution (`-DLIBFPV_SPLIT_PROCESS=ON` Dual-CCD Isolation):** On a 16-core **AMD Ryzen 9 9950X**, **CCD0 (`Cores 0–7`, `32 MiB` L3)** belongs 100% to the game engine. **CCD1 (`Cores 8–15`, isolated `32 MiB` L3)** runs `libfpv-server` with SMT siblings masked off on hard-realtime cores and MMCSS `"Pro Audio"` unparking.
- **`64 kHz` (`15.625 µs`) Sub-Stepped AVX-512 BEMT + 2-Mode Blade Aeroelasticity:** Evaluates all **16 radial stations** per blade in one branchless 512-bit `zmm` pass (`8` register-resident sub-steps per `125 µs` `8 kHz` IMU frame, with `AVX2` fallback)—modeling 360° Re-scaled Viterna–Corrigan polars, polycarbonate whoop washout, Bellmouth duct suction, and `__mmask16` blade chipping with physical $1\Omega_m / N_b\Omega_m$ gyro vibration harmonics.
- **RTX 5070 (`sm_120`) `8-SM` Green Context + `4,000 Hz` L2-Pinned LBM Wake:** Isolates **`8 SMs`** (`GB205`'s hardware minimum Green Context partition), leaving **`40 of 48 SMs` and `>11 GB` GDDR7** untouched for Path Tracing + DLSS 4 Multi-Frame Generation while stepping a **`12 MiB` $64^3$ Esoteric-Pull near-body wake at `4,000 Hz`** (`100%` pinned inside the `30 MiB` persisting L2 carveout $\implies$ `~0 GB/s` GDDR7 bus load, subsonic $\text{Ma}_{\text{lat}} = 0.390$ at `45 m/s`) nested inside a world-quantized canyon solver (`128³ @ 500 Hz` / `256³ @ 125 Hz`).
- **Scalable `8.0 GiB` Non-Pageable `2 MiB` Large-Page DDR5 Arena:** Caches **$2\text{ km} \times 2\text{ km}$** Night City / RDR2 collision districts (`4.0 GiB` LRU `JoltPhysics` BVH + `2,048 B` `SdfMaterialBrick`s) in locked DDR5 RAM alongside **`2.0 GiB` of lossless `8 kHz` `.bbl` Blackbox logs and instant zero-I/O `F9` crash rewind** (automatically scaling down on 16–32 GB PCs).
- **Farassat Formulation 1A "Prop Bark", ITU 5.8 GHz Multipath RF & DLSS 4 Immunity:** Forward-splats `192` unsteady blade-station acoustic dipoles (`64 kHz` $\dot{\mathbf{F}}_k \to 48\text{ kHz}$ stereo), traces 5.8 GHz RHCP/LHCP Fresnel + knife-edge diffraction into Analog NTSC sync-tear and HDZero 36-slice shaders, and renders `z_near = 0.005 m` CMOS rolling-shutter rotors tagged with `sl::kBufferTypeReactiveMaskHint` (`= 36`).

---

## Lock-Free Heterogeneous Dataflow (`libfpv-hetero`)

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

## Multi-Rate Clock Hierarchy

| Clock Tier | Rate ($\Delta t$) | Executor | Responsibility |
| :--- | :--- | :--- | :--- |
| **Tier 0: Master Aero & Powertrain** | **`64 kHz`** (`15.625 µs` sub-stepped) | 9950X **Core 8** (`AVX-512`) | `fp64` 6-DOF, 16-station BEMT, 2-mode flap/twist, whoop ducts, 2-RC LiHV/LiPo sag, grommet/AAF IMU |
| **Tier 1: Swept Contact & Damage** | **`32 kHz`** (`31.25 µs`) | 9950X **Core 10** (`JoltPhysics`) | Swept blade-arc & viscoelastic duct torus CCD vs. `4 GiB` LRU BVH; updates `__mmask16` span & bend |
| **Tier 2: Virtual IMU & FC HIL** | **`8.0 / 3.2 kHz`** (`125 / 312.5 µs`) | 9950X **Core 8 -> 9** (`SimITL`) | `ICM-42688-P` / `BMI270` decimation, Betaflight 2025.12 PIDF, RPM Dynamic Notch, `8 kHz` `.bbl` ring |
| **Tier 3: Inner Near-Body LBM** | **`4,000 Hz`** (`0.25 ms`) | RTX 5070 (**`8-SM` Green Ctx**) | `12 MiB` L2-pinned $64^3$ Esoteric-Pull `FP16S` wake ($\Delta x_f = 0.05\text{ m}$, subsonic $\text{Ma}_{\text{lat}} \le 0.39$) |
| **Tier 4: Outer Canyon LBM & RF** | **`500 Hz`** *(or `125 Hz`)* | RTX 5070 (**`8-SM` Green Ctx**) | $128^3$ (`78 MiB`) / $256^3$ (`616 MiB`) Esoteric-Pull canyon wake + 33-ray 5.8 GHz ITU multipath RF |
| **Tier 5: ExpressLRS RC Gate** | **`125 – 1,000 Hz`** | 9950X **Core 9** (`SDL3`/`hidapi`) | Quantizes `1 kHz` USB HID sticks into jittered 11-bit CRSF frames (`RX_FRAME_COMPLETE` / `DROPPED`) |
| **Tier 6: Host Render & World Sync** | **`60 – 240 Hz`** | 9950X **CCD0** + RTX 5070 (**`40 SMs`**) | `z_near = 5 mm` rolling-shutter rotor (`kBufferTypeReactiveMaskHint = 36`), post-MFG OSD, cell stream |

---

## Staged Implementation Roadmap (RDR2 First, Zero Spec Creep)

1. **Stage 1 — Standalone `libfpv-hetero` HIL + $64^3$ L2 LBM + Farassat 1A Testbed:** Bring up CCD1 scheduling, `64 kHz` BEMT + 2-RC sag, `SimITL` (`8 / 3.2 kHz` + ELRS gate + `.bbl`), `8-SM` Green Context $64^3$ `4 kHz` L2 wake, `32 kHz` `Jolt` blade chipping, and Farassat 1A "prop bark" with a `<2 s` standalone iteration loop.
2. **Stage 2 — *Red Dead Redemption 2* Primary Integration (`RDR2.exe` `1.0.1491.50` Vulkan):** Connect `realdrone_rdr2.asi` (`ScriptHookRDR2`) via zero-copy `Z:\dev\shm` SPSC shared memory to native Linux `libfpv-hetero-server` on CCD1, wire `SET_FOCUS_POS_AND_VEL` (`0x25F6EF88664540E2`) dual streaming + `START_SHAPE_TEST_CAPSULE` (`0x28579D1B8F8AAC80`)/static bound caching, and hook `vkQueuePresentKHR` (`MinHook`) for zero-TAA-ghosting `z_near = 5 mm` rolling-shutter rotors & OSD at `2560×1440 @ 144 Hz`.
3. **Stage 3 — Outer Canyon LBM + Volumetric 5.8 GHz ITU Multipath RF:** Enable Filippova–Hänel nested canyon wake coupling (Saint Denis alleys, river gorges, steam-train wakes), 33-ray ITU-R P.2040-3 RHCP/LHCP Fresnel + knife-edge diffraction, and Analog NTSC / HDZero 36-slice shaders.
4. **Stage 4 *(Deferred)* — *Cyberpunk 2077* (`RED4ext` + PhysX 3.4.2 + DLSS 4 MFG) & `QUICKSILVER` Backend:** Bring up `cp2077_red4ext` (`PhysX3_x64.dll` Scene 0 `1,024 m`-origin / `PxShape` slot-6 extractor + `sl::kBufferTypeReactiveMaskHint = 36`) once *Cyberpunk 2077* is installed, plus portable C11 `quicksilver_sitl_shim.c`.

---

## Repository Layout

```text
RealDrone-FPV/
├── docs/
│   ├── ARCHITECTURE_AND_MATH.md # Finalized equations, C++20/C11/CUDA/HLSL kernels & invariants
│   ├── SPECIFICATION.md         # System overview, memory/clock tables & 4-stage execution gates
│   ├── ABI_AUDIT_LOG.md         # Primary-source verification of RTX 5070, Streamline, PhysX 3.4.2 & SimITL
│   ├── HARDWARE_TOPOLOGY.md     # Verified 9950X + RTX 5070 profile & Linux/Win32 SMT APIC gotchas
│   └── DEPENDENCY_MANIFEST.md   # Submodule, vendored SDK, dataset & GPLv3/MIT license map
├── include/libfpv_hetero/       # Clean-room C ABI & lock-free shared-memory/PCIe packet contracts
├── src/
│   ├── daemon/                  # CCD1 pinning, scalable 8 GiB Large-Page arena, F9 rewind & .bbl
│   ├── physics_bemt/            # Core 8: 64 kHz AVX-512 (and AVX2) 16-station BEMT, ducts & 2-RC sag
│   ├── collision_world/         # Core 10: 32 kHz Jolt swept CCD | Cores 11-13: 2KB SdfMaterialBrick
│   ├── firmware_hil/            # Core 9: Betaflight 2025.12 SimITL, 11-bit ELRS gate & Quicksilver shim
│   ├── audio_aero/              # Core 14: 64 kHz -> 48 kHz Farassat Formulation 1A synthesis
│   ├── gpu_blackwell/           # Core 15 -> RTX 5070 8-SM Green Context FP16S LBM & 5.8 GHz ITU RF
│   └── hosts/
│       ├── cp2077_red4ext/      # Cyberpunk 2077 RED4ext + PhysX 3.4.2 (slot-6/1024m) + DLSS 4 shim
│       └── rdr2_rage/           # Red Dead Redemption 2 ScriptHookRDR2 .asi + RAGE focus/sweep shim
├── third_party/                 # 16 pinned submodules + vendored BSD-3-Clause physx-3.4.2 headers
├── data/                        # SHA-256 verified UIUC Propeller (Vols 1-4) & Selig Airfoil DBs
├── references/                  # Local untracked study clones (CyberCraft, cp2077-fpv, gtave-fpv, etc.)
└── scripts/
    ├── bootstrap_all.sh         # One-command IPv4 submodule + UIUC dataset + reference downloader
    ├── verify_host_topology.sh  # Audits CCD L3 groups, AVX-512, HugePages & CUDA sm_120 limits
    └── configure_linux_rt_arena.sh # Provisions 2 MiB HugePages & RLIMIT_MEMLOCK on Linux hosts
```

---

## Quick Bootstrap

```bash
git clone https://github.com/Bit-Loop/RealDrone-FPV.git
cd RealDrone-FPV

# Initializes all 14 submodules + nested Betaflight/SimITL/SDL3 deps, downloads & SHA-256 verifies
# the UIUC Propeller & Airfoil databases (~88 MiB compressed), and clones local study references:
./scripts/bootstrap_all.sh

# Audit your CPU CCD/L3 layout, AVX-512 flags, 2 MiB HugePages, and NVIDIA GPU compute capability:
./scripts/verify_host_topology.sh
```

---

## Credits, Foundations & License

- **[`hammerill/libfpv`](https://github.com/hammerill/libfpv)** by Kyril (*hammerill*) — Core drop-in FPV architecture, split-process `wire.h` contract, OSD pipeline, and C ABI foundation.
- **[`Betaflight`](https://github.com/betaflight/betaflight)**, **[`AJ92/SimITL`](https://github.com/AJ92/SimITL)**, **[`BossHobby/QUICKSILVER`](https://github.com/BossHobby/QUICKSILVER)** & **[`ExpressLRS`](https://github.com/ExpressLRS/ExpressLRS)** — Flight controller firmwares & RC link protocol.
- **[`jrouwe/JoltPhysics`](https://github.com/jrouwe/JoltPhysics)**, **[`AcademySoftwareFoundation/openvdb` (`NanoVDB`)](https://github.com/AcademySoftwareFoundation/openvdb)**, **[`NVIDIAGameWorks/PhysX-3.4`](https://github.com/NVIDIAGameWorks/PhysX-3.4)**, **[`NVIDIA/warp`](https://github.com/NVIDIA/warp)** & **[`NVIDIA-RTX/Streamline`](https://github.com/NVIDIA-RTX/Streamline)** — High-rate CCD, sparse SDFs, PhysX 3.4.2 headers, and DLSS 4 integration.
- **[UIUC Applied Aerodynamics Group](https://m-selig.ae.illinois.edu/props/propDB.html)** (Prof. Michael Selig et al.), **[`ramcdona/PropDBTools`](https://github.com/ramcdona/PropDBTools)** & **[`peterdsharpe/NeuralFoil`](https://github.com/peterdsharpe/NeuralFoil)** — Experimental wind-tunnel propeller & low-Reynolds airfoil datasets.
- **[`wopss/RED4ext.SDK`](https://github.com/wopss/RED4ext.SDK)**, **[`psiberx/cp2077-archive-xl`](https://github.com/psiberx/cp2077-archive-xl)**, **[`psiberx/cp2077-codeware`](https://github.com/psiberx/cp2077-codeware)**, **[`ItzBloxy/CyberCraft`](https://github.com/ItzBloxy/CyberCraft)** *(PhysX 3.4.2 ABI audit)* & **`ScriptHookRDR2`** — Host game modding ecosystems.

**License:** Distributed under **[GPL-3.0-or-later](LICENSE)** (matching `libfpv` and `Betaflight`). Clean-room IPC headers (`include/libfpv_hetero/`) and standalone host-shim interfaces are dual-licensed under **`GPL-3.0-or-later OR MIT`** ([`LICENSE-MIT`](LICENSE-MIT)) for split-process (`-DLIBFPV_SPLIT_PROCESS=ON`) deployments.

*Cyberpunk 2077® is a registered trademark of CD PROJEKT S.A. Red Dead Redemption 2® is a registered trademark of Take-Two Interactive Software, Inc. This project is an independent open-source simulation & research effort and is not affiliated with or endorsed by CD PROJEKT RED or Rockstar Games.*
