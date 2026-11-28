# Dependency, Dataset & License Compliance Manifest

`RealDrone-FPV` strictly separates **GPL-3.0 firmware/simulation daemon components** from **permissive (MIT / Apache-2.0 / BSD-2-Clause) game-engine shims, physics/SDF libraries, and clean-room IPC headers**, preserving full license compliance whether distributed as an open-source GPLv3 mod bundle or run via split-process IPC (`LIBFPV_SPLIT_PROCESS`).

---

## 1. Tracked Git Submodules (`third_party/`)

| Submodule Path | Upstream Repository | License | Architectural Role |
| :--- | :--- | :--- | :--- |
| `third_party/libfpv` | [`hammerill/libfpv`](https://github.com/hammerill/libfpv) | **GPL-3.0-or-later** *(Client/Shared dual `GPL-3.0 OR MIT`)* | Core FPV C ABI, MAX7456 OSD, presets, WebSocket `5761` Configurator bridge, plus nested submodules: `AJ92/SimITL`, `AJ92/betaflight` (2025.12), `libsdl-org/SDL` (SDL3), `warmcat/libwebsockets`, `fmtlib/fmt`, `ocornut/imgui`. |
| `third_party/quicksilver` | [`BossHobby/QUICKSILVER`](https://github.com/BossHobby/QUICKSILVER) | **MIT** | Optional SITL flight controller firmware (popular on 65mm/75mm Tiny Whoops & racing builds). |
| `third_party/ExpressLRS` | [`ExpressLRS/ExpressLRS`](https://github.com/ExpressLRS/ExpressLRS) | **GPL-3.0** | Reference `crsf_protocol` packet definitions, discrete `125–1000 Hz` packet rate timing, and link-quality/RSSI semantics. |
| `third_party/JoltPhysics` | [`jrouwe/JoltPhysics`](https://github.com/jrouwe/JoltPhysics) | **MIT** | `16–32 kHz` swept blade/duct continuous collision detection (CCD) & persistent $1.5\text{ km}^2$ DDR5 BVH world cache on Core 10. |
| `third_party/openvdb` | [`AcademySoftwareFoundation/openvdb`](https://github.com/AcademySoftwareFoundation/openvdb) | **Apache-2.0** | Supplies **`nanovdb/`** (sparse GPU-friendly SDF brick layout DMA'd into the `12 MB` Blackwell active boundary window). |
| `third_party/warp` | [`NVIDIA/warp`](https://github.com/NVIDIA/warp) | **Apache-2.0** | Reference spatial simulation, BVH/mesh query, and sparse volume GPU patterns. |
| `third_party/Streamline` | [`NVIDIA-RTX/Streamline`](https://github.com/NVIDIA-RTX/Streamline) | **MIT** | NVIDIA DLSS 4 Multi-Frame Generation interposer hooks & **DLSS Reactive Mask** integration headers. |
| `third_party/hidapi` | [`libusb/hidapi`](https://github.com/libusb/hidapi) | **BSD / GPL-3.0 / HIDAPI** | Direct `1,000 Hz` raw USB HID polling for EdgeTX / ExpressLRS radios on Core 9. |
| `third_party/PropDBTools` | [`ramcdona/PropDBTools`](https://github.com/ramcdona/PropDBTools) | **BSD-2-Clause** | Parsers and normalization utilities for the UIUC Propeller Wind-Tunnel Database. |
| `third_party/NeuralFoil` | [`peterdsharpe/NeuralFoil`](https://github.com/peterdsharpe/NeuralFoil) | **MIT** | Physics-informed low-Reynolds airfoil solver for compiling UIUC Selig `.dat` coordinates into smooth `[-180°, +180°]` Reynolds/Mach bicubic spline LUTs. |
| `third_party/RED4ext.SDK` | [`wopss/RED4ext.SDK`](https://github.com/wopss/RED4ext.SDK) | **MIT** | Native C++20 plugin SDK for *Cyberpunk 2077* (REDengine 4 RTTI & engine systems). |
| `third_party/cp2077-archive-xl` | [`psiberx/cp2077-archive-xl`](https://github.com/psiberx/cp2077-archive-xl) | **MIT** | Conflict-free custom `.ent` / `.mesh` drone chassis & rotor asset registration in *Cyberpunk 2077*. |
| `third_party/cp2077-codeware` | [`psiberx/cp2077-codeware`](https://github.com/psiberx/cp2077-codeware) | **MIT** | `DynamicEntitySystem`, camera lifecycle, and spatial query C++ wrappers for REDengine 4. |
| `third_party/ScriptHookRDR2-SDK` | [`Evasion3356/ScriptHookRDR2-SDK`](https://github.com/Evasion3356/ScriptHookRDR2-SDK) | **Permissive SDK** | Native `.asi` headers (`natives.h`, `types.h`, `main.h`) and import definitions for *Red Dead Redemption 2* (RAGE). |

---

## 2. Local Aerodynamic Datasets (`data/` — Git-Ignored Raw Blobs, SHA-256 Verified)

Fetched automatically by [`scripts/bootstrap_all.sh`](../scripts/bootstrap_all.sh) and verified against [`data/SHA256SUMS.manifest`](../data/SHA256SUMS.manifest):

| Local Directory | Upstream Source | Size | Contents & Purpose |
| :--- | :--- | :--- | :--- |
| `data/uiuc_propdb/` | [UIUC Propeller Data Site (`UIUC-propDB.zip`)](https://m-selig.ae.illinois.edu/props/propDB.html) | `~91 MB` zip | Wind-tunnel experimental $C_T, C_P, \eta$ curves across RPM & advance ratio $J$ (Volumes 1–4, ~250+ small-scale UAV/model propellers) for validating the `64 kHz` 16-station BEMT solver. |
| `data/uiuc_airfoils/` | [UIUC Airfoil Coordinates Database (`coord_seligFmt.zip`)](https://m-selig.ae.illinois.edu/ads/coord_database.html) | `~1.1 MB` zip | `1,600+` Selig-format airfoil geometry `.dat` profiles used offline to pre-compile the `256 MB` bicubic spline polar LUTs (`Re`, `Mach`, $\alpha \in [-180^\circ, +180^\circ]$). |

---

## 3. Local Reference Ports (`references/` — Untracked Study Clones)

Cloned locally for architectural study only (kept outside the build graph and `.gitignore`d):

- `references/cp2077-fpv/` — [`bwcon/cp2077-fpv`](https://github.com/bwcon/cp2077-fpv): Early WIP `RED4ext` + `Codeware` + ReShade `libfpv` integration for *Cyberpunk 2077*. Useful reference for `SpatialQueriesSystem` RTTI signatures and `DynamicEntitySystem` spawning.
- `references/gtave-fpv/` — [`bwcon/gtave-fpv`](https://github.com/bwcon/gtave-fpv): DX12 RAGE engine `libfpv` integration for *GTA V Enhanced*.
- `references/gtaiv-fpv/` — [`hammerill/gtaiv-fpv`](https://github.com/hammerill/gtaiv-fpv): Canonical RAGE engine `libfpv` integration by `hammerill`.
- `references/portal-2-fpv/` — [`hammerill/portal-2-fpv`](https://github.com/hammerill/portal-2-fpv): Reference split-thread/collision/audio hook patterns in `libfpv`.
- `references/rdr2-fpv-release/` — Unpacked `rdr2-fpv.zip` distribution layout from `libfpv.com` for RAGE `.asi` deployment parity.
