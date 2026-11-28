# `src/physics_bemt/` — `64 kHz` Zen 5 AVX-512 BEMT, Duct Aero & Stiff Powertrain (`Core 8`)

Hard-realtime mechanical & electrical integration (`Δt = 15.625 µs`, SMT sibling parked, 100% `48 KB` L1D resident):
- `fp64` symplectic/RK4 6-DOF rigid body + frame compliance matrix.
- Single-cycle 512-bit `__m512` (`zmm0–zmm31`) 16-station azimuthal BEMT with trilinearly sampled $64^3$ LBM inflow, Prandtl tip/hub loss, UIUC Reynolds/Mach bicubic polar LUTs, 2-mode Euler-Bernoulli blade twist/flap, and `__mmask16` chipped-span masking.
- Ducted whoop/cinewhoop bellmouth lip suction, crossflow momentum drag, and wall/ceiling Venturi cushion.
- 2-RC LiPo/LiHV sag (`1S BT2.0` to `8S`) + `Bluejay`/`BLHeli_32`/`AM32` PWM, back-EMF, winding thermal demagnetization, and virtual `BMI270` / `ICM42688P` MEMS IMU biquad cascade.
