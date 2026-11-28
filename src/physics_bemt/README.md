# `src/physics_bemt/` — Sub-Stepped `64 kHz` AVX-512 BEMT, Whoop Ducts & 2-RC Powertrain (`Core 8`)

Hard-realtime mechanical & electrical integration (`8` register-resident sub-steps of $\Delta t = 15.625\text{ µs}$ per `125 µs` `8 kHz` IMU frame, SMT sibling parked, 100% `48 KB` L1D resident, with `2×8` float `AVX2` fallback):
- `fp64` 6-DOF rigid body + silicone FC-grommet mount filter $H_{\text{mount}}(s)$ & 2nd-order anti-aliasing biquad.
- Single-cycle 512-bit `__m512` 16-station azimuthal BEMT with trilinearly sampled $64^3$ LBM inflow, Prandtl tip/root loss, $C^1$-smooth 360° Re-scaled Viterna–Corrigan polars, semi-implicit 2-mode blade flap/twist ODEs, and `__mmask16` chipped-span masking.
- Shrouded whoop Bellmouth lip suction ($\sigma_{\text{eff}}(\mu)$) and crosswind momentum-drag pitch-up ($\mathbf{M}_{\text{duct},d}$).
- 2-RC Thevenin LiHV/LiPo sag (`1S Z-Fold BT2.0` vs. `PH2.0` up to `6S/8S XT60`) + ESC back-EMF & thermal model.
