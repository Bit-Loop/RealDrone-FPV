# `src/gpu_blackwell/` — RTX 5070 (`sm_120`) 4-SM Green Context LBM & 5.8 GHz RF (`Core 15` Dispatch)

Strictly capped at **`648 MB` static VRAM** (`< 1,024 MB` hard cap, single startup `cudaMalloc`, zero runtime allocations) inside a 4-SM CUDA 13.4 Green Context (`44 SMs` left untouched for the host game + DLSS 4 MFG):
- **`20 MB` Inner $64^3$ D3Q19 `FP16S` LBM Wake (`1,000 Hz`):** Pinned in Blackwell's `48 MB` L2 cache (`cudaAccessPropertyPersisting`) for near-body propwash, duct suction, and ground/wall/ceiling cushion.
- **`598 MB` Outer $256^3$ D3Q19 `FP16S` Street/Canyon LBM (`250 Hz`):** GDDR7 streaming macro urban wakes, HVAC/steam plumes, canyon gusts, and passing AV/train wakes.
- **`12 MB` Active `NanoVDB` Solid Boundary Window** + **`12 MB` 5.8 GHz Multipath RF Ray-Marching & DX12/Vulkan Shared OSD/Video Link Mask**.
