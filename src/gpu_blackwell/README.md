# `src/gpu_blackwell/` — RTX 5070 (`sm_120`) `8-SM` Green Context LBM & 5.8 GHz ITU RF (`Core 15` Dispatch)

Runs inside an isolated **`8-SM` CUDA 13.4 Green Context** (`minSmPartitionSize = 8`, leaving **`40 SMs`** untouched for the host game + DLSS 4 MFG) over a single static `cudaMalloc` (`172 MiB` Balanced / `710 MiB` High-Domain):
- **`12.0 MiB` Inner $64^3$ D3Q19 `FP16S` Esoteric-Pull Wake (`4,000 Hz`, $\Delta x_f = 0.05\text{ m} \implies 3.2\text{ m}^3$):** Pinned **100% inside the `30.00 MiB` persisting L2 carveout** (`~0 GB/s` GDDR7 bus traffic; subsonic $\text{Ma}_{\text{lat}} = 0.390$ @ `45 m/s`).
- **`78.0 MiB` ($128^3$ @ `500 Hz` Default) or `616.0 MiB` ($256^3$ @ `125 Hz` High-Domain) Outer Canyon Esoteric-Pull LBM:** World-quantized street/canyon wakes coupled via Filippova–Hänel non-equilibrium halo rescaling (`81.8 GB/s` / `161.5 GB/s` GDDR7).
- **`64.0 MiB` Double-Buffered `SdfMaterialBrick` Window** (`2 × 32 MiB` streamed via `cudaGraphExecMemcpyNodeSetParams`) + **`12.0 MiB` 33-Ray 5.8 GHz ITU-R P.2040-3 RHCP/LHCP Fresnel & Knife-Edge Diffraction Solver**.
