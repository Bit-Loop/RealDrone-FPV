# Deep Research Intake & Design Notes (`docs/RESEARCH_NOTES/`)

This directory is staged to receive deep-research reports before implementation begins.

## Planned Research Tracks

1. **`01_bemt_aeroelastic_and_ducts.md`** — Zen 5 AVX-512 16-station azimuthal BEMT formulation, Viterna-Corrigan `[-180°, +180°]` post-stall extrapolation, 2-mode Euler-Bernoulli polycarbonate vs. CF/PC blade twist/flap ODEs, and whoop bellmouth/crossflow duct models.
2. **`02_blackwell_lbm_and_green_contexts.md`** — CUDA 13.4 `sm_120` 4-SM Green Context (`cuGreenCtxCreate`), L2-persisting (`20 MB`) $64^3$ inner wake + GDDR7 (`598 MB`) $256^3$ outer street/canyon D3Q19 `FP16S` Esoteric-Pull / Cumulant LBM kernels, and `NanoVDB` solid bounce-back masks.
3. **`03_powertrain_imu_and_firmware_hil.md`** — Stiff-safe `64 kHz` `fp64` 2-RC LiPo/LiHV (`BT2.0` sag to `8S`) + `Bluejay`/`AM32` regenerative braking, Bosch `BMI270` / TDK `ICM42688P` biquad/noise synthesis, and `SimITL` / `Quicksilver` + discrete `CRSF` gating.
4. **`04_aeroacoustics_and_rf_multipath.md`** — Core 14 `48 kHz` Gutin rotational loading/thickness prop-bark synthesis ($dL/dt$ wake-slap transients) and RTX 5070 5.8 GHz RHCP/LHCP Fresnel reflection + knife-edge diffraction + analog/HDZero/Walksnail link degradation.
5. **`05_host_engines_dlss4_and_world_streaming.md`** — *Cyberpunk 2077* (`RED4ext` PhysX 4 triangle extraction, Streamline DLSS 4 Reactive Mask, post-MFG swapchain OSD) & *Red Dead Redemption 2* (`ScriptHookRDR2` secondary streaming focus, RAGE collision bounds, Vulkan/DX12 interop).
