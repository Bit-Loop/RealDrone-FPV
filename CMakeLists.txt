cmake_minimum_required(VERSION 3.28)

# ==============================================================================
# RealDrone-FPV (libfpv-hetero) — Root Build System
# ==============================================================================
# Dual-CCD Zen 5 + Blackwell sm_120 Heterogeneous HIL/CFD Engine:
#   - Primary CPU SIMD : AMD Zen 5 (znver5) single-cycle 512-bit AVX-512
#                        with portable AVX2+FMA fallback (-DREALDRONE_NATIVE_ZNVER5=OFF)
#   - Primary GPU Arch : NVIDIA Blackwell sm_120 (8-SM Green Context, 30 MiB L2)
#                        with optional sm_86;sm_89;sm_120 multi-arch fatbins
#   - Process Split    : -DREALDRONE_SPLIT_PROCESS=ON (GPLv3 daemon / MIT host shims)
# ==============================================================================

# Pre-discover nvcc before project()/enable_language(CUDA) so /opt/cuda/bin/nvcc works out-of-the-box.
if(NOT CMAKE_CROSSCOMPILING AND NOT DEFINED CMAKE_CUDA_COMPILER)
  find_program(_REALDRONE_NVCC_HINT
    NAMES nvcc
    HINTS /opt/cuda/bin /usr/local/cuda/bin
    PATH_SUFFIXES bin
  )
  if(_REALDRONE_NVCC_HINT)
    set(CMAKE_CUDA_COMPILER "${_REALDRONE_NVCC_HINT}" CACHE FILEPATH "Path to NVIDIA nvcc compiler")
  endif()
endif()

project(RealDroneFPV
  VERSION 0.1.0
  DESCRIPTION "64 kHz HIL FPV Drone & Real-Time GPU LBM CFD Engine (libfpv-hetero)"
  HOMEPAGE_URL "https://github.com/Bit-Loop/RealDrone-FPV"
  LANGUAGES C CXX
)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose build type (Debug, Release, RelWithDebInfo)" FORCE)
endif()

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Default to native RTX 5070 Blackwell (sm_120); pass "86;89;120" for broad distribution
set(CMAKE_CUDA_ARCHITECTURES "120" CACHE STRING "Target NVIDIA CUDA SM architectures")

set(_REALDRONE_DEFAULT_CUDA OFF)
if(NOT CMAKE_CROSSCOMPILING AND NOT MINGW AND CMAKE_CUDA_COMPILER AND EXISTS "${CMAKE_CUDA_COMPILER}")
  set(_REALDRONE_DEFAULT_CUDA ON)
endif()

option(REALDRONE_ENABLE_CUDA        "Enable CUDA 13+ 8-SM Green Context LBM & 5.8 GHz RF backend" ${_REALDRONE_DEFAULT_CUDA})
option(REALDRONE_NATIVE_ZNVER5      "Enable native AMD Zen 5 512-bit AVX-512 flags (OFF = AVX2)"  ON)
option(REALDRONE_SPLIT_PROCESS      "Build GPLv3 daemon separate from MIT host shims"             ON)
option(REALDRONE_BUILD_TESTS        "Build and register the CTest suite"                          ON)
option(REALDRONE_BUILD_TESTBED      "Build the standalone Stage 1 realdrone_testbed harness"      ON)
option(REALDRONE_ENABLE_JOLT        "Build and link JoltPhysics 32 kHz swept CCD cache"           ON)
option(REALDRONE_ENABLE_SIMITL      "Link upstream third_party/libfpv SimITL Betaflight core"     OFF)
option(REALDRONE_VALIDATE_SHADERS   "Register GLSL 450 shader validation target if glslang/glslc found" ON)

if(REALDRONE_ENABLE_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_SEPARABLE_COMPILATION OFF)
endif()

# ==============================================================================
# Third-Party & Dataset Root Resolution (Worktree-Aware, Read-Only Safe)
# ==============================================================================
# In git worktrees where third_party/ submodules are unpopulated, automatically
# resolve the parent repository's pre-populated third_party/ and data/ roots.
set(_REALDRONE_DEFAULT_TP   "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
set(_REALDRONE_DEFAULT_DATA "${CMAKE_CURRENT_SOURCE_DIR}/data")

if(NOT EXISTS "${_REALDRONE_DEFAULT_TP}/JoltPhysics/Build/CMakeLists.txt")
  find_package(Git QUIET)
  if(GIT_FOUND)
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" rev-parse --git-common-dir
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
      OUTPUT_VARIABLE _REALDRONE_GIT_COMMON_DIR
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
      RESULT_VARIABLE _REALDRONE_GIT_RC
    )
    if(_REALDRONE_GIT_RC EQUAL 0 AND _REALDRONE_GIT_COMMON_DIR)
      get_filename_component(_REALDRONE_GIT_COMMON_ABS "${_REALDRONE_GIT_COMMON_DIR}"
                             ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
      get_filename_component(_REALDRONE_COMMON_REPO_ROOT "${_REALDRONE_GIT_COMMON_ABS}" DIRECTORY)
      if(EXISTS "${_REALDRONE_COMMON_REPO_ROOT}/third_party/JoltPhysics/Build/CMakeLists.txt")
        set(_REALDRONE_DEFAULT_TP "${_REALDRONE_COMMON_REPO_ROOT}/third_party")
      endif()
      if(EXISTS "${_REALDRONE_COMMON_REPO_ROOT}/data/uiuc_propdb")
        set(_REALDRONE_DEFAULT_DATA "${_REALDRONE_COMMON_REPO_ROOT}/data")
      endif()
    endif()
  endif()
endif()

set(REALDRONE_THIRD_PARTY_DIR "${_REALDRONE_DEFAULT_TP}" CACHE PATH "Root directory of pre-populated third_party/ submodules")
set(REALDRONE_DATA_DIR        "${_REALDRONE_DEFAULT_DATA}" CACHE PATH "Root directory of UIUC propeller & airfoil datasets")

# Canonical third-party include/source paths verified during ABI audit
set(REALDRONE_LIBFPV_DIR              "${REALDRONE_THIRD_PARTY_DIR}/libfpv")
set(REALDRONE_LIBFPV_INCLUDE_DIR      "${REALDRONE_THIRD_PARTY_DIR}/libfpv/include")
set(REALDRONE_NANOVDB_INCLUDE_DIR     "${REALDRONE_THIRD_PARTY_DIR}/openvdb/nanovdb")
set(REALDRONE_JOLT_SOURCE_DIR         "${REALDRONE_THIRD_PARTY_DIR}/JoltPhysics")
set(REALDRONE_HIDAPI_DIR              "${REALDRONE_THIRD_PARTY_DIR}/hidapi")
set(REALDRONE_STREAMLINE_INCLUDE_DIR  "${REALDRONE_THIRD_PARTY_DIR}/Streamline/include")
set(REALDRONE_PHYSX34_INCLUDE_DIRS
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/physx-3.4.2/PhysX_3.4/Include"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/physx-3.4.2/PxShared/include"
)
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/physx-3.4.2/PhysX_3.4/Include/PxShape.h")
  set(REALDRONE_PHYSX34_INCLUDE_DIRS
    "${REALDRONE_THIRD_PARTY_DIR}/physx-3.4.2/PhysX_3.4/Include"
    "${REALDRONE_THIRD_PARTY_DIR}/physx-3.4.2/PxShared/include"
  )
endif()
set(REALDRONE_RED4EXT_SDK_DIR         "${REALDRONE_THIRD_PARTY_DIR}/RED4ext.SDK")
set(REALDRONE_SCRIPTHOOK_RDR2_DIR     "${REALDRONE_THIRD_PARTY_DIR}/ScriptHookRDR2-SDK")
set(REALDRONE_MINHOOK_DIR             "${REALDRONE_THIRD_PARTY_DIR}/minhook")
set(REALDRONE_VULKAN_HEADERS_DIR      "${REALDRONE_THIRD_PARTY_DIR}/Vulkan-Headers/include")

# ==============================================================================
# Compiler Warnings & SIMD ISA Selection (Strictly Scoped to C/CXX — Never CUDA)
# ==============================================================================
if(MSVC)
  set(REALDRONE_WARN_FLAGS /W4)
  if(REALDRONE_NATIVE_ZNVER5)
    set(REALDRONE_SIMD_FLAGS /arch:AVX512 /fp:fast)
  else()
    set(REALDRONE_SIMD_FLAGS /arch:AVX2 /fp:fast)
  endif()
else()
  set(REALDRONE_WARN_FLAGS -Wall -Wextra -Wpedantic -Wno-unused-parameter)
  if(REALDRONE_NATIVE_ZNVER5)
    set(REALDRONE_SIMD_FLAGS
      -march=znver5
      -mavx512f -mavx512dq -mavx512bw -mavx512vl -mavx512vbmi2 -mfma
      -mprefer-vector-width=512
    )
  else()
    set(REALDRONE_SIMD_FLAGS -mavx2 -mfma)
  endif()
endif()

find_package(Threads REQUIRED)

# ==============================================================================
# Third-Party Dependencies: JoltPhysics (5.7.0)
# ==============================================================================
set(REALDRONE_HAS_JOLT FALSE)
if(REALDRONE_ENABLE_JOLT AND NOT (WIN32 AND CMAKE_CROSSCOMPILING) AND EXISTS "${REALDRONE_JOLT_SOURCE_DIR}/Build/CMakeLists.txt")
  set(INTERPROCEDURAL_OPTIMIZATION OFF CACHE BOOL "" FORCE)
  set(ENABLE_ALL_WARNINGS OFF CACHE BOOL "" FORCE)
  set(OVERRIDE_CXX_FLAGS OFF CACHE BOOL "" FORCE)
  set(CPP_EXCEPTIONS_ENABLED ON CACHE BOOL "" FORCE)
  set(CPP_RTTI_ENABLED ON CACHE BOOL "" FORCE)
  set(USE_AVX512 ${REALDRONE_NATIVE_ZNVER5} CACHE BOOL "" FORCE)
  set(USE_AVX2 ON CACHE BOOL "" FORCE)
  set(USE_FMADD ON CACHE BOOL "" FORCE)
  set(DEBUG_RENDERER_IN_DEBUG_AND_RELEASE OFF CACHE BOOL "" FORCE)
  set(PROFILER_IN_DEBUG_AND_RELEASE OFF CACHE BOOL "" FORCE)
  set(JPH_USE_VK OFF CACHE BOOL "" FORCE)
  set(JPH_USE_DX12 OFF CACHE BOOL "" FORCE)
  set(JPH_USE_MTL OFF CACHE BOOL "" FORCE)
  set(JPH_USE_CPU_COMPUTE OFF CACHE BOOL "" FORCE)
  set(ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
  set(TARGET_UNIT_TESTS OFF CACHE BOOL "" FORCE)
  set(TARGET_HELLO_WORLD OFF CACHE BOOL "" FORCE)
  set(TARGET_PERFORMANCE_TEST OFF CACHE BOOL "" FORCE)
  set(TARGET_SAMPLES OFF CACHE BOOL "" FORCE)
  set(TARGET_VIEWER OFF CACHE BOOL "" FORCE)

  add_subdirectory("${REALDRONE_JOLT_SOURCE_DIR}/Build" "${CMAKE_BINARY_DIR}/third_party/JoltPhysics" EXCLUDE_FROM_ALL)
  set(REALDRONE_HAS_JOLT TRUE)
endif()

# ==============================================================================
# Public Clean-Room Contracts Header Target (MIT OR GPL-3.0-or-later)
# ==============================================================================
add_library(libfpv_hetero_headers INTERFACE)
target_include_directories(libfpv_hetero_headers INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
)
target_compile_definitions(libfpv_hetero_headers INTERFACE
  REALDRONE_DATA_DIR="${REALDRONE_DATA_DIR}"
)

# Helper function applying C/C++ warnings cleanly without leaking to NVCC
function(realdrone_configure_cxx_target target_name enable_simd)
  target_link_libraries(${target_name} PUBLIC libfpv_hetero_headers Threads::Threads)
  target_compile_options(${target_name} PRIVATE
    $<$<COMPILE_LANGUAGE:C>:${REALDRONE_WARN_FLAGS}>
    $<$<COMPILE_LANGUAGE:CXX>:${REALDRONE_WARN_FLAGS}>
  )
  if(enable_simd)
    target_compile_options(${target_name} PRIVATE
      $<$<COMPILE_LANGUAGE:C>:${REALDRONE_SIMD_FLAGS}>
      $<$<COMPILE_LANGUAGE:CXX>:${REALDRONE_SIMD_FLAGS}>
    )
  endif()
  if(UNIX AND NOT APPLE)
    target_link_libraries(${target_name} PUBLIC rt m)
  endif()
endfunction()

# ==============================================================================
# Module 1: libfpv_hetero_daemon_core (Topology, Scalable DDR5 Arena, SHM, BBL/Rewind)
# ==============================================================================
set(DAEMON_CORE_SOURCES
  src/daemon/topology.cpp
  src/daemon/arena.cpp
  src/daemon/shm_bridge.cpp
  src/daemon/blackbox_rewind.cpp
)
set(_HAVE_DAEMON_CORE TRUE)
foreach(_src IN LISTS DAEMON_CORE_SOURCES)
  if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_src}")
    set(_HAVE_DAEMON_CORE FALSE)
  endif()
endforeach()

if(_HAVE_DAEMON_CORE)
  add_library(libfpv_hetero_daemon_core STATIC ${DAEMON_CORE_SOURCES})
  set_target_properties(libfpv_hetero_daemon_core PROPERTIES PREFIX "")
  realdrone_configure_cxx_target(libfpv_hetero_daemon_core OFF)
  if(WIN32)
    target_link_libraries(libfpv_hetero_daemon_core PUBLIC avrt)
  endif()
endif()

# ==============================================================================
# Module 2: libfpv_hetero_aero (64 kHz AVX-512/AVX2 BEMT, Duct, Powertrain, IMU, Farassat 1A)
# ==============================================================================
set(AERO_SOURCES
  src/physics_bemt/polar_360.cpp
  src/physics_bemt/bemt_solver.cpp
  src/physics_bemt/duct_aero.cpp
  src/physics_bemt/powertrain.cpp
  src/physics_bemt/rigid_body_imu.cpp
  src/physics_bemt/presets_loader.cpp
  src/audio_aero/farassat1a.cpp
  src/audio_aero/live_audio_sink.cpp
)
set(_HAVE_AERO TRUE)
foreach(_src IN LISTS AERO_SOURCES)
  if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_src}")
    set(_HAVE_AERO FALSE)
  endif()
endforeach()

if(_HAVE_AERO)
  add_library(libfpv_hetero_aero STATIC ${AERO_SOURCES})
  set_target_properties(libfpv_hetero_aero PROPERTIES PREFIX "")
  realdrone_configure_cxx_target(libfpv_hetero_aero ON)
  if(UNIX AND NOT APPLE)
    find_library(REALDRONE_PULSE_SIMPLE_LIB NAMES pulse-simple)
    find_library(REALDRONE_PULSE_LIB NAMES pulse)
    if(REALDRONE_PULSE_SIMPLE_LIB AND REALDRONE_PULSE_LIB)
      target_compile_definitions(libfpv_hetero_aero PUBLIC REALDRONE_WITH_PULSEAUDIO=1)
      target_link_libraries(libfpv_hetero_aero PUBLIC "${REALDRONE_PULSE_SIMPLE_LIB}" "${REALDRONE_PULSE_LIB}")
    endif()
  endif()
endif()

# ==============================================================================
# Module 3: libfpv_hetero_gpu_cuda (Blackwell sm_120 8-SM Green Ctx LBM + 5.8 GHz RF)
# ==============================================================================
set(GPU_CUDA_SOURCES
  src/gpu_blackwell/green_context.cu
  src/gpu_blackwell/rf_multipath_58ghz.cu
  src/gpu_blackwell/gpu_cfd_engine.cu
)
set(_HAVE_GPU_CUDA TRUE)
foreach(_src IN LISTS GPU_CUDA_SOURCES)
  if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_src}")
    set(_HAVE_GPU_CUDA FALSE)
  endif()
endforeach()

if(REALDRONE_ENABLE_CUDA AND _HAVE_GPU_CUDA)
  add_library(libfpv_hetero_gpu_cuda STATIC ${GPU_CUDA_SOURCES})
  set_target_properties(libfpv_hetero_gpu_cuda PROPERTIES
    PREFIX ""
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
  )
  target_link_libraries(libfpv_hetero_gpu_cuda
    PUBLIC libfpv_hetero_headers CUDA::cudart
  )
  target_compile_definitions(libfpv_hetero_gpu_cuda PUBLIC REALDRONE_HAS_CUDA=1)
  target_compile_options(libfpv_hetero_gpu_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>
  )
endif()

# ==============================================================================
# Module 4: libfpv_hetero_world_hil (32 kHz Jolt CCD, SdfMaterialBrick, SimITL, ELRS, HID)
# ==============================================================================
set(WORLD_HIL_SOURCES
  src/collision_world/jolt_world_cache.cpp
  src/collision_world/sdf_brick_compiler.cpp
  src/firmware_hil/multirate_scheduler.c
  src/firmware_hil/simitl_adapter.cpp
  src/firmware_hil/radio_hid_input.cpp
  src/firmware_hil/gamepad_input.cpp
  src/firmware_hil/quicksilver_sitl_shim.c
)
set(_HAVE_WORLD_HIL TRUE)
foreach(_src IN LISTS WORLD_HIL_SOURCES)
  if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_src}")
    set(_HAVE_WORLD_HIL FALSE)
  endif()
endforeach()

if(_HAVE_WORLD_HIL AND REALDRONE_HAS_JOLT)
  add_library(libfpv_hetero_world_hil STATIC ${WORLD_HIL_SOURCES})
  set_target_properties(libfpv_hetero_world_hil PROPERTIES PREFIX "")
  realdrone_configure_cxx_target(libfpv_hetero_world_hil ON)
  target_link_libraries(libfpv_hetero_world_hil PUBLIC Jolt)
  if(EXISTS "${REALDRONE_NANOVDB_INCLUDE_DIR}")
    target_include_directories(libfpv_hetero_world_hil SYSTEM PRIVATE "${REALDRONE_NANOVDB_INCLUDE_DIR}")
  endif()
  if(EXISTS "${REALDRONE_HIDAPI_DIR}/hidapi")
    target_include_directories(libfpv_hetero_world_hil SYSTEM PRIVATE "${REALDRONE_HIDAPI_DIR}/hidapi")
  endif()
  if(UNIX AND NOT APPLE)
    find_library(REALDRONE_HIDAPI_HIDRAW_LIB NAMES hidapi-hidraw)
    if(REALDRONE_HIDAPI_HIDRAW_LIB)
      target_compile_definitions(libfpv_hetero_world_hil PUBLIC REALDRONE_WITH_HIDAPI=1)
      target_link_libraries(libfpv_hetero_world_hil PUBLIC "${REALDRONE_HIDAPI_HIDRAW_LIB}")
    endif()
  endif()
  if(REALDRONE_ENABLE_SIMITL AND EXISTS "${REALDRONE_LIBFPV_DIR}/CMakeLists.txt")
    set(LIBFPV_SPLIT_PROCESS ON CACHE BOOL "" FORCE)
    set(LIBFPV_WITH_SDL OFF CACHE BOOL "" FORCE)
    set(LIBFPV_WITH_OVERLAY OFF CACHE BOOL "" FORCE)
    set(LIBFPV_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LIBFPV_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    add_subdirectory("${REALDRONE_LIBFPV_DIR}" "${CMAKE_BINARY_DIR}/third_party/libfpv" EXCLUDE_FROM_ALL)
    target_compile_definitions(libfpv_hetero_world_hil PUBLIC REALDRONE_WITH_SIMITL_BETAFLIGHT=1)
    target_link_libraries(libfpv_hetero_world_hil PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,simitl_core>")
  endif()
endif()

# ==============================================================================
# Module 5: Host Shims (Portable Core Logic on Linux + Win64 ASI/DLL Cross Targets)
# ==============================================================================
set(HOSTS_CORE_SOURCES
  src/hosts/rdr2_rage/wine_shm_client.cpp
  src/hosts/rdr2_rage/rdr2_world_streamer.cpp
  src/hosts/rdr2_rage/rdr2_vulkan_hook.cpp
  src/hosts/rdr2_rage/asi_main.cpp
  src/hosts/cp2077_red4ext/physx342_extractor.cpp
  src/hosts/cp2077_red4ext/streamline_dlss4_hook.cpp
)
set(_HAVE_HOSTS_CORE TRUE)
foreach(_src IN LISTS HOSTS_CORE_SOURCES)
  if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_src}")
    set(_HAVE_HOSTS_CORE FALSE)
  endif()
endforeach()

if(_HAVE_HOSTS_CORE)
  add_library(libfpv_hetero_hosts_core STATIC ${HOSTS_CORE_SOURCES})
  set_target_properties(libfpv_hetero_hosts_core PROPERTIES PREFIX "")
  realdrone_configure_cxx_target(libfpv_hetero_hosts_core OFF)
  if(EXISTS "${REALDRONE_VULKAN_HEADERS_DIR}")
    target_include_directories(libfpv_hetero_hosts_core SYSTEM PRIVATE "${REALDRONE_VULKAN_HEADERS_DIR}")
  endif()
  if(EXISTS "${REALDRONE_STREAMLINE_INCLUDE_DIR}")
    target_include_directories(libfpv_hetero_hosts_core SYSTEM PRIVATE "${REALDRONE_STREAMLINE_INCLUDE_DIR}")
  endif()
  list(GET REALDRONE_PHYSX34_INCLUDE_DIRS 0 _physx_inc0)
  if(EXISTS "${_physx_inc0}")
    target_include_directories(libfpv_hetero_hosts_core SYSTEM PRIVATE ${REALDRONE_PHYSX34_INCLUDE_DIRS})
  endif()
endif()

# Optional Win64 Cross-Compile / Native MSVC Targets: realdrone_rdr2.asi & cp2077_red4ext.dll
if(WIN32 OR MINGW OR MSVC)
  if(EXISTS "${REALDRONE_MINHOOK_DIR}/CMakeLists.txt")
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    add_subdirectory("${REALDRONE_MINHOOK_DIR}" "${CMAKE_BINARY_DIR}/third_party/minhook" EXCLUDE_FROM_ALL)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/hosts/rdr2_rage/asi_main.cpp")
    add_library(realdrone_rdr2 SHARED
      src/hosts/rdr2_rage/wine_shm_client.cpp
      src/hosts/rdr2_rage/rdr2_world_streamer.cpp
      src/hosts/rdr2_rage/rdr2_vulkan_hook.cpp
      src/hosts/rdr2_rage/asi_main.cpp
    )
    set_target_properties(realdrone_rdr2 PROPERTIES
      PREFIX ""
      OUTPUT_NAME "realdrone_rdr2"
      SUFFIX ".asi"
    )
    realdrone_configure_cxx_target(realdrone_rdr2 OFF)
    target_compile_definitions(realdrone_rdr2 PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)
    target_include_directories(realdrone_rdr2 SYSTEM PRIVATE
      "${REALDRONE_VULKAN_HEADERS_DIR}"
      "${REALDRONE_SCRIPTHOOK_RDR2_DIR}/inc"
      "${REALDRONE_MINHOOK_DIR}/include"
    )
    if(TARGET minhook)
      target_link_libraries(realdrone_rdr2 PRIVATE minhook)
    endif()
    if(MINGW)
      # ScriptHookRDR2.dll exports MSVC-mangled C++ symbols; on x64 Windows the calling
      # convention is identical, so map MinGW Itanium names onto the exact PE DLL exports.
      find_program(REALDRONE_DLLTOOL NAMES x86_64-w64-mingw32-dlltool dlltool)
      if(REALDRONE_DLLTOOL)
        set(_sh_def "${CMAKE_BINARY_DIR}/ScriptHookRDR2_mingw.def")
        set(_sh_imp "${CMAKE_BINARY_DIR}/libScriptHookRDR2_mingw.a")
        file(WRITE "${_sh_def}"
          "LIBRARY ScriptHookRDR2.dll\n"
          "EXPORTS\n"
          "  _Z10nativeInity == ?nativeInit@@YAX_K@Z\n"
          "  _Z12nativePush64y == ?nativePush64@@YAX_K@Z\n"
          "  _Z10nativeCallv == ?nativeCall@@YAPEA_KXZ\n"
          "  _Z10scriptWaitm == ?scriptWait@@YAXK@Z\n"
          "  _Z14scriptRegisterP11HINSTANCE__PFvvE == ?scriptRegister@@YAXPEAUHINSTANCE__@@P6AXXZ@Z\n"
          "  _Z30scriptRegisterAdditionalThreadP11HINSTANCE__PFvvE == ?scriptRegisterAdditionalThread@@YAXPEAUHINSTANCE__@@P6AXXZ@Z\n"
          "  _Z16scriptUnregisterP11HINSTANCE__ == ?scriptUnregister@@YAXPEAUHINSTANCE__@@@Z\n"
          "  _Z16scriptUnregisterPFvvE == ?scriptUnregister@@YAXP6AXXZ@Z\n"
          "  _Z23keyboardHandlerRegisterPFvmthiiiiE == ?keyboardHandlerRegister@@YAXP6AXKGEHHHH@Z@Z\n"
          "  _Z25keyboardHandlerUnregisterPFvmthiiiiE == ?keyboardHandlerUnregister@@YAXP6AXKGEHHHH@Z@Z\n"
          "  _Z12getGlobalPtri == ?getGlobalPtr@@YAPEA_KH@Z\n"
          "  _Z14getGameVersionv == ?getGameVersion@@YA?AW4eGameVersion@@XZ\n"
          "  _Z24getScriptHandleBaseAddressi == ?getScriptHandleBaseAddress@@YAPEAEH@Z\n"
          "  _Z19worldGetAllVehiclesPii == ?worldGetAllVehicles@@YAHPEAHH@Z\n"
          "  _Z15worldGetAllPedsPii == ?worldGetAllPeds@@YAHPEAHH@Z\n"
          "  _Z18worldGetAllObjectsPii == ?worldGetAllObjects@@YAHPEAHH@Z\n"
          "  _Z18worldGetAllPickupsPii == ?worldGetAllPickups@@YAHPEAHH@Z\n"
        )
        add_custom_command(
          OUTPUT "${_sh_imp}"
          COMMAND "${REALDRONE_DLLTOOL}" -d "${_sh_def}" -l "${_sh_imp}" -m i386:x86-64
          DEPENDS "${_sh_def}"
          COMMENT "Generating MinGW -> MSVC PE import library for ScriptHookRDR2.dll"
          VERBATIM
        )
        add_custom_target(scripthook_rdr2_mingw_implib DEPENDS "${_sh_imp}")
        add_dependencies(realdrone_rdr2 scripthook_rdr2_mingw_implib)
        target_link_libraries(realdrone_rdr2 PRIVATE "${_sh_imp}")
      endif()
    elseif(EXISTS "${REALDRONE_SCRIPTHOOK_RDR2_DIR}/lib/ScriptHookRDR2.lib")
      target_link_libraries(realdrone_rdr2 PRIVATE "${REALDRONE_SCRIPTHOOK_RDR2_DIR}/lib/ScriptHookRDR2.lib")
    endif()
    target_link_libraries(realdrone_rdr2 PRIVATE user32 kernel32 dxgi)
    if(MINGW)
      target_link_options(realdrone_rdr2 PRIVATE -static-libgcc -static-libstdc++ -static)
    endif()
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/hosts/cp2077_red4ext/physx342_extractor.cpp")
    add_library(cp2077_red4ext SHARED
      src/hosts/cp2077_red4ext/physx342_extractor.cpp
      src/hosts/cp2077_red4ext/streamline_dlss4_hook.cpp
      src/hosts/rdr2_rage/wine_shm_client.cpp
    )
    set_target_properties(cp2077_red4ext PROPERTIES
      PREFIX ""
      OUTPUT_NAME "cp2077_red4ext"
      SUFFIX ".dll"
    )
    realdrone_configure_cxx_target(cp2077_red4ext OFF)
    target_compile_definitions(cp2077_red4ext PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)
    target_include_directories(cp2077_red4ext SYSTEM PRIVATE
      ${REALDRONE_PHYSX34_INCLUDE_DIRS}
      "${REALDRONE_STREAMLINE_INCLUDE_DIR}"
      "${REALDRONE_RED4EXT_SDK_DIR}/include"
      "${REALDRONE_MINHOOK_DIR}/include"
    )
    if(TARGET minhook)
      target_link_libraries(cp2077_red4ext PRIVATE minhook)
    endif()
    target_link_libraries(cp2077_red4ext PRIVATE user32 kernel32 d3d12 dxgi)
  endif()
endif()

# ==============================================================================
# Executable 1: libfpv-hetero-server (Native Linux / Win64 CCD1 Real-Time Daemon)
# ==============================================================================
if(TARGET libfpv_hetero_daemon_core AND TARGET libfpv_hetero_aero AND TARGET libfpv_hetero_world_hil
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/daemon/main.cpp")
  add_executable(libfpv-hetero-server src/daemon/main.cpp)
  realdrone_configure_cxx_target(libfpv-hetero-server ON)
  target_link_libraries(libfpv-hetero-server PRIVATE
    libfpv_hetero_daemon_core
    libfpv_hetero_aero
    libfpv_hetero_world_hil
  )
  if(TARGET libfpv_hetero_gpu_cuda)
    target_link_libraries(libfpv-hetero-server PRIVATE libfpv_hetero_gpu_cuda)
  endif()
endif()

# ==============================================================================
# Executable 2: realdrone_testbed (Standalone Stage 1 Flight & Benchmark Harness)
# ==============================================================================
if(REALDRONE_BUILD_TESTBED
   AND TARGET libfpv_hetero_daemon_core AND TARGET libfpv_hetero_aero AND TARGET libfpv_hetero_world_hil
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/testbed/main.cpp")
  add_executable(realdrone_testbed src/testbed/main.cpp)
  realdrone_configure_cxx_target(realdrone_testbed ON)
  target_link_libraries(realdrone_testbed PRIVATE
    libfpv_hetero_daemon_core
    libfpv_hetero_aero
    libfpv_hetero_world_hil
  )
  if(TARGET libfpv_hetero_gpu_cuda)
    target_link_libraries(realdrone_testbed PRIVATE libfpv_hetero_gpu_cuda)
  endif()
endif()

# ==============================================================================
# Optional GLSL 450 Shader Validation Target (RDR2 Vulkan Post-TAA Pipeline)
# ==============================================================================
if(REALDRONE_VALIDATE_SHADERS)
  find_program(GLSLANG_VALIDATOR_EXE NAMES glslangValidator glslang)
  file(GLOB REALDRONE_GLSL_SHADERS
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.vert"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.frag"
  )
  if(GLSLANG_VALIDATOR_EXE AND REALDRONE_GLSL_SHADERS)
    set(_spv_outputs "")
    file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/shaders_spv")
    foreach(_sh IN LISTS REALDRONE_GLSL_SHADERS)
      get_filename_component(_sh_name "${_sh}" NAME)
      set(_spv "${CMAKE_BINARY_DIR}/shaders_spv/${_sh_name}.spv")
      add_custom_command(
        OUTPUT "${_spv}"
        COMMAND "${GLSLANG_VALIDATOR_EXE}" -V "${_sh}" -o "${_spv}"
        DEPENDS "${_sh}"
        COMMENT "Validating Vulkan GLSL 450 shader ${_sh_name}"
        VERBATIM
      )
      list(APPEND _spv_outputs "${_spv}")
    endforeach()
    add_custom_target(validate_vulkan_shaders ALL DEPENDS ${_spv_outputs})
  endif()
endif()

# ==============================================================================
# Test Suite (CTest)
# ==============================================================================
if(REALDRONE_BUILD_TESTS AND NOT CMAKE_CROSSCOMPILING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt")
  enable_testing()
  add_subdirectory(tests)
endif()

# ==============================================================================
# Build Configuration Summary
# ==============================================================================
message(STATUS "======================================================================")
message(STATUS "RealDrone-FPV (libfpv-hetero) v${PROJECT_VERSION}")
message(STATUS "  Build Type       : ${CMAKE_BUILD_TYPE}")
message(STATUS "  Third-Party Root : ${REALDRONE_THIRD_PARTY_DIR}")
message(STATUS "  UIUC Data Root   : ${REALDRONE_DATA_DIR}")
message(STATUS "  Zen 5 AVX-512    : ${REALDRONE_NATIVE_ZNVER5}")
message(STATUS "  CUDA Backend     : ${REALDRONE_ENABLE_CUDA} (sm_${CMAKE_CUDA_ARCHITECTURES})")
message(STATUS "  JoltPhysics      : ${REALDRONE_HAS_JOLT}")
message(STATUS "  Split-Process    : ${REALDRONE_SPLIT_PROCESS}")
message(STATUS "======================================================================")
