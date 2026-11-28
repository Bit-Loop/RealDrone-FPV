# `src/collision_world/` — `32 kHz` `JoltPhysics` Swept CCD & Async `NanoVDB` Builder (`Core 10` & `Cores 11–13`)

- **Core 10 (`16–32 kHz`, SMT parked):** Swept blade-tip arc & viscoelastic whoop-duct torus (`μ_k ≈ 0.18`) continuous collision queries against the persistent `1.5 GB` ($1.5\text{ km}^2$) `JoltPhysics` BVH cache; emits per-blade span truncation $s_{i,b}$ and plastic bend $\Delta\beta_{i,b}$.
- **Cores 11–13 (`60–250 Hz` Worker Pool):** Background AVX-512 triangle voxelizer & sanitizer compiling incoming host-engine `32m` spatial chunks into the `1.5 GB` `NanoVDB` sparse SDF + RF-permittivity tile atlas in DDR5 RAM.
