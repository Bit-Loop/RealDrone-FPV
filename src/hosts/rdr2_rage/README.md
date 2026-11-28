# `src/hosts/rdr2_rage/` — *Red Dead Redemption 2* Host Client Shim (RAGE / Vulkan & DX12, Stage 4)

Runs on **CCD0** (`MIT OR GPL-3.0` split-process client) alongside *Red Dead Redemption 2*:
- Native `ScriptHookRDR2` `.asi` connected via `wire.h` + lock-free SPSC shared memory to `libfpv-server`.
- Anchors Arthur/John at `fpv_gps_set_home` while maintaining secondary RAGE streaming focus via `SET_FOCUS_POS_AND_VEL` (`0x25F6EF88664540E2`) + `SET_HD_AREA` (cleaning up with `CLEAR_FOCUS` `0x86CCAF7CE493EFBE` on recall and `DLL_PROCESS_DETACH`).
- Combines prologue-verified RAGE static collision reading with a patch-proof `START_SHAPE_TEST_CAPSULE` (`0x28579D1B8F8AAC80`) lookahead sweep fan populating CCD1's `JoltPhysics` + `SdfMaterialBrick` cache.
- Integrates Streamline `sl::kBufferTypeReactiveMaskHint` (`= 36`) / RAGE TAA stencil and post-Present OSD/RF shaders.
