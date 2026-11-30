# ==============================================================================
# RealDrone-FPV (libfpv-hetero) — Unified CTest Registration
# ==============================================================================

# 1. Core Contracts & Daemon Systems (Topology, 3-Tier DDR5 Arena, SHM, BBL/Rewind)
if(TARGET libfpv_hetero_daemon_core AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_daemon_core.cpp")
  add_executable(test_daemon_core test_daemon_core.cpp)
  realdrone_configure_cxx_target(test_daemon_core OFF)
  target_link_libraries(test_daemon_core PRIVATE libfpv_hetero_daemon_core)
  add_test(NAME daemon_core COMMAND test_daemon_core)
endif()

# 2. Aerodynamics, Powertrain & Farassat 1A Aeroacoustics (AVX-512 & AVX2/Scalar)
if(TARGET libfpv_hetero_aero AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_aero_audio.cpp")
  add_executable(test_aero_audio test_aero_audio.cpp)
  realdrone_configure_cxx_target(test_aero_audio ON)
  target_link_libraries(test_aero_audio PRIVATE libfpv_hetero_aero)
  add_test(NAME aero_audio COMMAND test_aero_audio)
  set_tests_properties(aero_audio PROPERTIES
    ENVIRONMENT "REALDRONE_DATA_DIR=${REALDRONE_DATA_DIR}"
  )
endif()

# 3. Blackwell sm_120 8-SM Green Context LBM & 5.8 GHz ITU Multipath RF (LIVE RTX 5070)
if(TARGET libfpv_hetero_gpu_cuda AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_gpu_lbm_rf.cu")
  add_executable(test_gpu_lbm_rf test_gpu_lbm_rf.cu)
  set_target_properties(test_gpu_lbm_rf PROPERTIES
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
  )
  target_link_libraries(test_gpu_lbm_rf PRIVATE libfpv_hetero_gpu_cuda CUDA::cudart)
  target_compile_options(test_gpu_lbm_rf PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  )
  add_test(NAME gpu_lbm_rf COMMAND test_gpu_lbm_rf)
endif()

# 4. 32 kHz JoltPhysics Swept CCD, SdfMaterialBrick Compiler & Multi-Rate HIL/ELRS
if(TARGET libfpv_hetero_world_hil AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_world_hil.cpp")
  add_executable(test_world_hil test_world_hil.cpp)
  realdrone_configure_cxx_target(test_world_hil ON)
  target_link_libraries(test_world_hil PRIVATE libfpv_hetero_world_hil)
  add_test(NAME world_hil COMMAND test_world_hil)
endif()

# 5. Host Adapters (RDR2 RAGE Dual-Focus/SHM + CP2077 PhysX 1024m Origin + Shader Math)
if(TARGET libfpv_hetero_hosts_core AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_hosts.cpp")
  add_executable(test_hosts test_hosts.cpp)
  realdrone_configure_cxx_target(test_hosts OFF)
  target_link_libraries(test_hosts PRIVATE libfpv_hetero_hosts_core)
  add_test(NAME hosts_adapters COMMAND test_hosts WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
endif()

# 6. End-to-End Stage 1 Integration Smoke Test (9950X + RTX 5070 Full Pipeline)
if(TARGET realdrone_testbed)
  add_test(
    NAME end_to_end_testbed
    COMMAND realdrone_testbed --preset 5.1in --tier balanced128 --wav "${CMAKE_BINARY_DIR}/testbed_farassat1a.wav" --bbl "${CMAKE_BINARY_DIR}/testbed_flight.bbl"
  )
  set_tests_properties(end_to_end_testbed PROPERTIES
    TIMEOUT 30
    ENVIRONMENT "REALDRONE_DATA_DIR=${REALDRONE_DATA_DIR}"
  )
endif()

# 7. Native Daemon Smoke Verification (Bounded Run + Topology/Arena/SHM Init)
if(TARGET libfpv-hetero-server)
  add_test(
    NAME daemon_server_smoke
    COMMAND libfpv-hetero-server --preset 5.1in --duration-ms 150 --shm-name realdrone_fpv_ctest_shm
  )
  set_tests_properties(daemon_server_smoke PROPERTIES
    TIMEOUT 15
    ENVIRONMENT "REALDRONE_DATA_DIR=${REALDRONE_DATA_DIR}"
  )
endif()
