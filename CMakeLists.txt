cmake_minimum_required(VERSION 3.28)

# ==============================================================================
# RealDrone-FPV (libfpv-hetero) — Root Build Configuration (v0.1 Scaffold)
# ==============================================================================
# Pre-implementation build scaffold aligned with docs/ARCHITECTURE_AND_MATH.md
# and docs/ABI_AUDIT_LOG.md:
#   - Primary CPU SIMD : AMD Zen 5 (znver5) single-cycle 512-bit AVX-512
#                        with portable AVX2+FMA fallback for 8-core / Intel hosts
#   - Primary GPU Arch : NVIDIA Blackwell sm_120 (8-SM Green Context, 30 MiB L2)
#                        with optional sm_86;sm_89;sm_120 multi-arch fatbins
#   - Process Split    : -DLIBFPV_SPLIT_PROCESS=ON (GPLv3 daemon / MIT host shims)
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

# Default to native RTX 5070 Blackwell (sm_120); pass "86;89;120" for broad distribution
set(CMAKE_CUDA_ARCHITECTURES "120" CACHE STRING "Target NVIDIA CUDA SM architectures")

option(REALDRONE_ENABLE_CUDA      "Enable CUDA 13+ 8-SM Green Context LBM & 5.8 GHz RF backend" OFF)
option(REALDRONE_NATIVE_ZNVER5    "Enable native AMD Zen 5 512-bit AVX-512 flags (OFF = AVX2)"  ON)
option(REALDRONE_SPLIT_PROCESS    "Build GPLv3 daemon separate from MIT host shims"             ON)

if(REALDRONE_ENABLE_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

# SIMD ISA selection (Core 8 64 kHz BEMT, Core 11-13 SDF brick compiler, Core 14 Farassat 1A)
if(REALDRONE_NATIVE_ZNVER5)
  if(MSVC)
    set(REALDRONE_SIMD_FLAGS /arch:AVX512 /fp:fast)
  else()
    set(REALDRONE_SIMD_FLAGS
      -march=znver5
      -mavx512f -mavx512dq -mavx512bw -mavx512vl -mavx512vbmi2 -mfma
      -mprefer-vector-width=512
    )
  endif()
else()
  if(MSVC)
    set(REALDRONE_SIMD_FLAGS /arch:AVX2 /fp:fast)
  else()
    set(REALDRONE_SIMD_FLAGS -mavx2 -mfma)
  endif()
endif()

# Canonical third-party include paths verified during ABI audit
set(REALDRONE_LIBFPV_INCLUDE_DIR      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/libfpv/include")
set(REALDRONE_NANOVDB_INCLUDE_DIR     "${CMAKE_CURRENT_SOURCE_DIR}/third_party/openvdb/nanovdb")
set(REALDRONE_JOLT_SOURCE_DIR         "${CMAKE_CURRENT_SOURCE_DIR}/third_party/JoltPhysics")
set(REALDRONE_STREAMLINE_INCLUDE_DIR  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/Streamline/include")
set(REALDRONE_PHYSX34_INCLUDE_DIRS
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/physx-3.4.2/PhysX_3.4/Include"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/physx-3.4.2/PxShared/include"
)
set(REALDRONE_RED4EXT_SDK_DIR         "${CMAKE_CURRENT_SOURCE_DIR}/third_party/RED4ext.SDK")
set(REALDRONE_SCRIPTHOOK_RDR2_DIR     "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ScriptHookRDR2-SDK")
set(REALDRONE_MINHOOK_DIR             "${CMAKE_CURRENT_SOURCE_DIR}/third_party/minhook")
set(REALDRONE_VULKAN_HEADERS_DIR      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/Vulkan-Headers/include")

message(STATUS "RealDrone-FPV v${PROJECT_VERSION} — Architecture & ABI-verified scaffold ready.")
message(STATUS "  Target CUDA Arch : sm_${CMAKE_CUDA_ARCHITECTURES} (CUDA enabled: ${REALDRONE_ENABLE_CUDA})")
message(STATUS "  Zen 5 AVX-512    : ${REALDRONE_NATIVE_ZNVER5}")
message(STATUS "  Split-Process    : ${REALDRONE_SPLIT_PROCESS}")
