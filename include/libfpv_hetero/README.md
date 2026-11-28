# `include/libfpv_hetero/` — Public C ABI & Lock-Free Shared Memory Contracts

Dual-licensed (`MIT OR GPL-3.0-or-later`) clean-room header boundary between CCD0 Host Game Engine shims (*Cyberpunk 2077* `RED4ext` / *RDR2* `ScriptHookRDR2`) and the CCD1 + RTX 5070 `libfpv-server` runtime (`-DLIBFPV_SPLIT_PROCESS=ON`):

- Preserves `third_party/libfpv`'s `wire.h` control RPC channel (`kCli`, `kSelectPreset`, `kConfigurator`) while adding cache-line-aligned (`alignas(64)`) SPSC shared-memory rings for zero-syscall pose/rotor-cone snapshots, `__mmask16` blade survival masks, `32m` spatial collision cells, and `48 kHz` Farassat 1A audio drain.
- `64-station` trilinear wake probe & `SimControlBlock` PCIe 5.0 descriptors (`sm_120` `8-SM` Green Context <-> CCD1 Core 8/15).
- Streamline DLSS 4 (`sl::kBufferTypeReactiveMaskHint = 36`, `sl::kBufferTypeUIColorAndAlpha = 23`) & post-MFG 5.8 GHz shared texture interop descriptors (`DX12` `HANDLE` / Vulkan `OPAQUE_FD`).
