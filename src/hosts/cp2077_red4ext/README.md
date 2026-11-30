# `src/hosts/cp2077_red4ext/` — *Cyberpunk 2077* Host Client Shim (REDengine 4 / DX12, Deferred to Stage 4)

Runs on **CCD0** (`MIT OR GPL-3.0` split-process client) alongside *Cyberpunk 2077*:
- Native C++20 `RED4ext.SDK` + `ArchiveXL` + `Codeware` integration; confines game default CPU sets to CCD0 (`LastLevelCacheIndex` of LP0).
- **ABI-Verified PhysX 3.4.2 Scene 0 Extractor (`third_party/physx-3.4.2`):** Resolves `PxGetPhysics` (`PhysX3_x64.dll`), validates PE timestamp/vtable RVAs, uses slot-6 `PxShape::getReferenceCount()` alignment, sets `filterData.clientId = PX_DEFAULT_CLIENT`, applies REDengine 4's **`1,024 m` shifting Scene 0 origin offset**, and extracts `eTRIANGLEMESH`, `eBOX`, `eCONVEXMESH`, and `eHEIGHTFIELD` while excluding character-controller capsules.
- **Streamline DLSS 4 & Post-MFG OSD:** Renders `z_near = 0.005 m` 2-stage CMOS rolling-shutter rotor cone (`PS_RollingShutterRotorCone`) into `sl::kBufferTypeHUDLessColor` (`= 2`) + `1.0f` into **`sl::kBufferTypeReactiveMaskHint` (`= 36`)** via `slSetTagForFrame`, compositing OSD/RF via `sl::kBufferTypeUIColorAndAlpha` (`= 23`) or post-MFG swapchain `Present`.
