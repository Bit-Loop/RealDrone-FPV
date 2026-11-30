# Dependency, Dataset & License Compliance Manifest

`RealDrone-FPV` strictly separates **GPL-3.0 firmware/simulation daemon components (`libfpv-server`)** from **permissive (MIT / Apache-2.0 / BSD-2-Clause / BSD-3-Clause) game-engine shims, physics/SDF libraries, and clean-room IPC headers**, preserving full license compliance under `-DLIBFPV_SPLIT_PROCESS=ON`.

---

## 1. Tracked Git Submodules & Vendored SDK Headers (`third_party/`)

| Path | Upstream Source | License | Architectural Role |
| :--- | :--- | :--- | :--- |
| `third_party/libfpv` | [`hammerill/libfpv`](https://github.com/hammerill/libfpv) | **GPL-3.0-or-later** *(Client/Shared dual `GPL-3.0 OR MIT`)* | Core FPV C ABI, MAX7456/HD OSD, presets, WebSocket `5761` Configurator bridge, plus nested submodules: `AJ92/SimITL`, `AJ92/betaflight` (2025.12), `libsdl-org/SDL` (SDL3), `warmcat/libwebsockets`, `fmtlib/fmt`, `ocornut/imgui`. |
| `third_party/physx-3.4.2` *(vendored headers, `2.3 MiB`)* | [`NVIDIAGameWorks/PhysX-3.4`](https://github.com/NVIDIAGameWorks/PhysX-3.4) (`5e42a5f`) | **BSD-3-Clause** | Public `PhysX_3.4/Include` + `PxShared/include` headers aligned to *Cyberpunk 2077*'s `PhysX3_x64.dll` ABI (`PxShape::getReferenceCount()` at vtable slot 6; see [`ABI_AUDIT_LOG.md`](ABI_AUDIT_LOG.md)). |
| `third_party/JoltPhysics` | [`jrouwe/JoltPhysics`](https://github.com/jrouwe/JoltPhysics) | **MIT** | `16–32 kHz` swept blade/duct continuous collision detection (CCD) & persistent `4.0 GiB` ($2\text{ km}^2$) LRU DDR5 BVH world cache on Core 10. |
| `third_party/openvdb` | [`AcademySoftwareFoundation/openvdb`](https://github.com/AcademySoftwareFoundation/openvdb) | **Apache-2.0** | Supplies **`nanovdb/NanoVDB.h`** (`Mask<3>` bitmask & sparse tree utilities feeding the `2,048 B` `SdfMaterialBrick` compiler on Cores 11–13). |
| `third_party/Streamline` | [`NVIDIA-RTX/Streamline`](https://github.com/NVIDIA-RTX/Streamline) (`v2.14.16`) | **MIT** | NVIDIA DLSS 4 Multi-Frame Generation (`sl::kFeatureDLSS_G = 1000`), `slSetTagForFrame`, `sl::kBufferTypeReactiveMaskHint` (`= 36`), and `sl::kBufferTypeUIColorAndAlpha` (`= 23`) headers. |
| `third_party/warp` | [`NVIDIA/warp`](https://github.com/NVIDIA/warp) | **Apache-2.0** | Reference spatial simulation, BVH/mesh query, and sparse volume GPU patterns. |
| `third_party/quicksilver` | [`BossHobby/QUICKSILVER`](https://github.com/BossHobby/QUICKSILVER) | **MIT** | Stage 4 optional SITL flight controller firmware (compiled via portable C11 `quicksilver_sitl_shim.c` replacing POSIX-only `src/io/simulator.c`). |
| `third_party/ExpressLRS` | [`ExpressLRS/ExpressLRS`](https://github.com/ExpressLRS/ExpressLRS) | **GPL-3.0** | Reference `crsf_protocol` 11-bit channel quantization (`172..1811`), packet-rate timing (`125–1,000 Hz`), and link-quality/RSSI semantics. |
| `third_party/hidapi` | [`libusb/hidapi`](https://github.com/libusb/hidapi) | **BSD / GPL-3.0 / HIDAPI** | Direct `1,000 Hz` raw USB HID polling for EdgeTX / ExpressLRS radios on Core 9. |
| `third_party/PropDBTools` | [`ramcdona/PropDBTools`](https://github.com/ramcdona/PropDBTools) | **BSD-2-Clause** | Parsers and normalization utilities for validating `64 kHz` BEMT thrust/torque curves against UIUC wind-tunnel measurements. |
| `third_party/NeuralFoil` | [`peterdsharpe/NeuralFoil`](https://github.com/peterdsharpe/NeuralFoil) | **MIT** | Offline low-Reynolds airfoil solver for cross-validating Re-scaled Viterna–Corrigan polars against UIUC Selig `.dat` profiles. |
| `third_party/RED4ext.SDK` | [`wopss/RED4ext.SDK`](https://github.com/wopss/RED4ext.SDK) | **MIT** | Native C++20 plugin SDK for *Cyberpunk 2077* (REDengine 4 RTTI & engine systems). |
| `third_party/cp2077-archive-xl` | [`psiberx/cp2077-archive-xl`](https://github.com/psiberx/cp2077-archive-xl) | **MIT** | Conflict-free custom `.ent` / `.mesh` drone chassis & rotor asset registration in *Cyberpunk 2077*. |
| `third_party/cp2077-codeware` | [`psiberx/cp2077-codeware`](https://github.com/psiberx/cp2077-codeware) | **MIT** | `DynamicEntitySystem`, camera lifecycle, and sector streaming wrappers for REDengine 4. |
| `third_party/ScriptHookRDR2-SDK` | [`Evasion3356/ScriptHookRDR2-SDK`](https://github.com/Evasion3356/ScriptHookRDR2-SDK) | **Permissive SDK** | Native `.asi` headers (`natives.h`, `types.h`, `main.h`) for *Red Dead Redemption 2* (`1.0.1491.50` primary Stage 2 target). |
| `third_party/minhook` | [`TsudaKageyu/minhook`](https://github.com/TsudaKageyu/minhook) | **BSD-2-Clause** | Minimalistic x64 function detouring for RDR2 `vkQueuePresentKHR` / `IDXGISwapChain::Present` and RAGE static bound hooks. |
| `third_party/Vulkan-Headers` | [`KhronosGroup/Vulkan-Headers`](https://github.com/KhronosGroup/Vulkan-Headers) | **Apache-2.0 OR MIT** | Self-contained Vulkan API headers (`vulkan.h` + `VK_KHR_external_memory_*`) for cross-compiling `realdrone_rdr2.asi` against RDR2's `kSettingAPI_Vulkan` renderer. |

---

## 2. Local Aerodynamic Datasets (`data/` — Git-Ignored Raw Blobs, SHA-256 Verified)

Fetched automatically by [`scripts/bootstrap_all.sh`](../scripts/bootstrap_all.sh) and verified against [`data/SHA256SUMS.manifest`](../data/SHA256SUMS.manifest):

| Local Directory | Upstream Source | Size | Contents & Purpose |
| :--- | :--- | :--- | :--- |
| `data/uiuc_propdb/` | [UIUC Propeller Data Site (`UIUC-propDB.zip`)](https://m-selig.ae.illinois.edu/props/propDB.html) | `~86.7 MiB` zip (`3,653` files) | Wind-tunnel experimental $C_T, C_P, \eta$ curves across RPM & advance ratio $J$ (Volumes 1–4) for validating the `64 kHz` 16-station BEMT solver. |
| `data/uiuc_airfoils/` | [UIUC Airfoil Coordinates Database (`coord_seligFmt.zip`)](https://m-selig.ae.illinois.edu/ads/coord_database.html) | `~1.02 MiB` zip (`1,666` files) | Selig-format airfoil geometry `.dat` profiles for offline low-Reynolds polar verification. |

---

## 3. Local Reference Ports (`references/` — Untracked Study Clones)

Cloned locally by [`scripts/bootstrap_all.sh`](../scripts/bootstrap_all.sh) for architectural study only (kept outside the build graph and `.gitignore`d):

- `references/CyberCraft/` — [`ItzBloxy/CyberCraft`](https://github.com/ItzBloxy/CyberCraft): Reference binary audit of *Cyberpunk 2077* `PhysX3_x64.dll` (`PxShape` slot-6 vtable layout, `1,024 m` Scene 0 origin rule, and PE timestamp checks).
- `references/cp2077-fpv/` — [`bwcon/cp2077-fpv`](https://github.com/bwcon/cp2077-fpv): Baseline `RED4ext` + `Codeware` `libfpv` integration for *Cyberpunk 2077*.
- `references/gtave-fpv/` — [`bwcon/gtave-fpv`](https://github.com/bwcon/gtave-fpv): DX12 RAGE engine `libfpv` integration for *GTA V Enhanced*.
- `references/gtaiv-fpv/` — [`hammerill/gtaiv-fpv`](https://github.com/hammerill/gtaiv-fpv): Canonical RAGE engine `libfpv` integration by `hammerill`.
- `references/portal-2-fpv/` — [`hammerill/portal-2-fpv`](https://github.com/hammerill/portal-2-fpv): Reference multi-threaded C ABI hook patterns in `libfpv`.
- `references/rdr2-fpv-release/` — Unpacked `rdr2-fpv.zip` distribution layout from `libfpv.com` for RAGE `.asi` deployment parity.
