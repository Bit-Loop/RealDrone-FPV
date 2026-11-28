# `src/hosts/cp2077_red4ext/` — *Cyberpunk 2077* Host Shim (REDengine 4 / DX12)

Runs on **CCD0** alongside *Cyberpunk 2077* with zero lock contention:
- Native C++20 `RED4ext.SDK` + `ArchiveXL` + `Codeware` `.ent`/`.mesh` integration.
- Dual-bubble world streaming anchor (V at field-goggles rig + native drone entity for NCPD/turret/minimap awareness).
- One-shot per-`32m`-cell PhysX 4 static/kinematic triangle extractor -> lock-free push to CCD1's `3.0 GB` `Jolt` + `NanoVDB` RAM cache.
- Foreground `z_near = 0.005m` 2-stage rotor pass (`< 850 RPM` chipped mesh / `>= 850 RPM` CMOS rolling-shutter blur), **Streamline DLSS 4 Reactive Mask (`1.0`)**, and **post-DLSS MFG** OSD composite.
