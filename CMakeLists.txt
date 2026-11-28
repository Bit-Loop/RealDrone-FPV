cmake_minimum_required(VERSION 3.28)

# ==============================================================================
# RealDrone-FPV (libfpv-hetero) — Root Build Configuration (Phase 0 Scaffold)
# ==============================================================================
# Status: Dependency & Hardware Architecture Scaffold (Pre-Implementation).
# Targets AMD Zen 5 (znver5, native 512-bit AVX-512) + NVIDIA Blackwell (sm_120).
# ==============================================================================

project(RealDroneFPV
  VERSION 0.1.0
  DESCRIPTION "64 kHz HIL FPV Drone & Real-Time GPU LBM CFD Engine (libfpv-hetero)"
  HOMEPAGE_URL "https://github.com/Bit-Loop/RealDrone-FPV"
  LANGUAGES C CXX
)

set(CMAKE_C_STANDARD 17)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Blackwell GB205 (RTX 5070 = Compute Capability 12.0 -> sm_120)
set(CMAKE_CUDA_ARCHITECTURES "120" CACHE STRING "Target NVIDIA CUDA SM architecture")

option(REALDRONE_ENABLE_CUDA      "Enable CUDA 13+ sm_120 LBM & 5.8 GHz RF backend" OFF)
option(REALDRONE_NATIVE_ZNVER5    "Enable native AMD Zen 5 512-bit AVX-512 flags"   ON)
option(REALDRONE_SPLIT_PROCESS    "Build GPLv3 daemon separate from MIT host shims" ON)

if(REALDRONE_ENABLE_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

# Reference Compiler Flags for Core 8 (64 kHz AVX-512 BEMT) & Core 11-13 (Voxelizer)
if(REALDRONE_NATIVE_ZNVER5)
  if(MSVC)
    set(REALDRONE_SIMD_FLAGS /arch:AVX512 /fp:precise)
  else()
    set(REALDRONE_SIMD_FLAGS
      -march=znver5
      -mavx512f -mavx512dq -mavx512bw -mavx512vl -mavx512vbmi2 -mfma
      -mprefer-vector-width=512
    )
  endif()
endif()

message(STATUS "RealDrone-FPV v${PROJECT_VERSION} — Workspace scaffold ready (awaiting deep-research signoff).")
message(STATUS "  Target CUDA Arch : sm_${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "  Zen 5 512b SIMD  : ${REALDRONE_NATIVE_ZNVER5}")
message(STATUS "  Split-Process    : ${REALDRONE_SPLIT_PROCESS}")
