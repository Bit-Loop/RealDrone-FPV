# `include/libfpv_hetero/` — Public C ABI & Lock-Free Shared Memory Contracts

Dual-licensed (`MIT OR GPL-3.0-or-later`) clean-room header boundary between CCD0 Host Game Engine shims (*Cyberpunk 2077* `RED4ext` / *RDR2* `ScriptHookRDR2`) and the CCD1 + RTX 5070 `libfpv-hetero` runtime:

- Cache-line-aligned (`alignas(64)`) SPSC pose, rotor damage mask (`__mmask16`), and spatial `32m` collision cell ring descriptors.
- `256-byte` PCIe 5.0 zero-copy `AeroFeedbackPacket` layout (`sm_120` 4-SM Green Context -> Core 8 `64 kHz` BEMT).
- Post-DLSS 4 Multi-Frame Generation OSD & 5.8 GHz multipath shared texture interop descriptors (`DX12` `HANDLE` / Vulkan `OPAQUE_FD`).
