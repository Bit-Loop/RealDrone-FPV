# `src/hosts/rdr2_rage/` — *Red Dead Redemption 2* Primary Host Client Shim (`RDR2.exe` `1.0.1491.50`, Stage 2)

Primary AAA open-world integration target, audited against `/run/media/bitloop/DREAD/Red Dead Redemption 2/RDR2.exe` (`1.0.1491.50`, `PE_timestamp = 0x65eec92e`, `kSettingAPI_Vulkan` `2560×1440 @ 144 Hz`):

- **Zero-Copy Wine (CCD0) <-> Native Linux `libfpv-hetero-server` (CCD1) Bridge:**
  - `realdrone_rdr2.asi` (`MIT OR GPL-3.0`, cross-compiled Win64 PE) runs inside `RDR2.exe` on CCD0 and maps `Z:\dev\shm\realdrone_fpv_shm` (`CreateFileMappingW` + `MapViewOfFile`) directly onto the physical DDR5 pages owned by the native Linux `libfpv-hetero-server` on CCD1 (with Win32 Named File Mapping fallback on Windows 11).
- **Dual-Focus RAGE World Streaming:**
  - Anchors Arthur/John (`PLAYER_PED_ID`) at `fpv_gps_set_home` while maintaining secondary RAGE streaming focus on the quad via `SET_FOCUS_POS_AND_VEL` (`0x25F6EF88664540E2`) + `SET_HD_AREA` (cleaning up via `CLEAR_FOCUS` `0x86CCAF7CE493EFBE` on recall and `DLL_PROCESS_DETACH`).
- **Collision & Environmental Coupling:**
  - Combines prologue-verified RAGE static collision bound reading (`0x65eec92e` build guard) with a patch-proof `START_SHAPE_TEST_CAPSULE` (`0x28579D1B8F8AAC80`) lookahead sweep fan populating CCD1's `4.0 GiB` `JoltPhysics` + `SdfMaterialBrick` cache, plus RAGE weather wind, canyon thermals, river/waterfall boundary velocities, and steam-train wakes.
- **Zero-Ghosting Vulkan (`vkQueuePresentKHR`) Rotor, 5.8 GHz RF & OSD Pass (`MinHook` + `Vulkan-Headers`):**
  - Because RDR2 uses RAGE TAA + direct `nvngx_dlss.dll` (`no sl.interposer.dll`), `realdrone_rdr2.asi` hooks `vkQueuePresentKHR` (with DX12 `IDXGISwapChain::Present` fallback) to composite the `z_near = 0.005 m` CMOS rolling-shutter rotor cone **post-TAA / post-DLSS** at native `2560×1440 @ 144 Hz`, followed by the 5.8 GHz Analog/HDZero goggle shader and MAX7456/HD OSD.
