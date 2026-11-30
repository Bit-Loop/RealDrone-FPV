// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// Copyright (c) 2026 RealDrone-FPV (libfpv-hetero)
//
// Workstreams 1.1, 1.3 & 5.1: fp64 6-DOF RK4 Rigid-Body Integrator sub-stepped
// 8x (dt=15.625 us per 125 us 8 kHz ICM-42688-P frame) or 20x (per 312.5 us
// 3.2 kHz BMI270 frame) + 2nd-Order Silicone FC-Grommet Filter H_mount(s) +
// 2nd-Order DF-II Transposed AAF Virtual MEMS IMU with 1*Omega & Nb*Omega
// Broken-Blade Centrifugal Vibration Harmonics.

#pragma once

#include "bemt_solver.h"
#include "duct_aero.h"
#include "libfpv_hetero/firmware_vtable.h"
#include "libfpv_hetero/gpu_types.h"
#include "libfpv_hetero/types.h"
#include "powertrain.h"

#include <cstdint>

namespace fpv::aero {

// 2nd-order Direct-Form-II Transposed biquad filter (fp64 state for zero limit-cycle noise)
struct BiquadDF2T {
    double b0 = 1.0, b1 = 0.0, b2 = 0.0;
    double a1 = 0.0, a2 = 0.0;
    double z1 = 0.0, z2 = 0.0;

    inline void reset() noexcept { z1 = 0.0; z2 = 0.0; }

    inline double step(double x) noexcept {
        const double y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        return y;
    }
};

// Design pre-warped Tustin silicone FC-grommet isolator:
//   H_mount(s) = (w_g^2 + 2*zeta_g*w_g*s) / (s^2 + 2*zeta_g*w_g*s + w_g^2)
BiquadDF2T MakeSiliconeGrommetFilter(double fc_hz, double zeta, double fs_hz) noexcept;

// Design pre-warped Tustin 2nd-order Butterworth anti-aliasing low-pass filter
BiquadDF2T MakeButterworthLpf2(double fc_hz, double fs_hz) noexcept;

struct VirtualImuConfig {
    FpvImuModel imu_model             = FPV_IMU_ICM42688P_8KHZ;
    double      sample_rate_hz        = 64000.0;
    double      grommet_freq_hz       = 180.0;
    double      grommet_zeta          = 0.22;
    double      aaf_cutoff_hz         = 1976.0;   // 1976 Hz for ICM-42688-P (8k), 800 Hz for BMI270 (3.2k)
    double      gyro_noise_dps_rthz   = 0.0028;   // ICM-42688-P datasheet: 0.0028 dps/sqrt(Hz)
    double      acc_noise_g_rthz      = 70.0e-6;  // ICM-42688-P datasheet: 70 ug/sqrt(Hz)
    double      gyro_bias_sigma_dps   = 0.04;     // Gauss-Markov steady-state bias std [dps]
    double      gyro_bias_tau_s       = 120.0;    // Gauss-Markov correlation time [s]
    double      bell_eccentricity_mr  = 1.2e-7;   // Baseline undamaged bell imbalance [kg*m]
    double      kappa_z_coupling      = 0.18;     // Axial coupling factor kappa_z in Eq. (709)
    double      bpf_ripple_frac       = 0.055;    // Nb*Omega aerodynamic torque ripple fraction
    bool        enable_sensor_noise   = true;
    std::uint64_t rng_seed            = 0xF91242688FULL;
};

struct VirtualImuState {
    VirtualImuConfig cfg;
    BiquadDF2T       grommet_gyro[3];
    BiquadDF2T       grommet_acc[3];
    BiquadDF2T       aaf_gyro[3];
    BiquadDF2T       aaf_acc[3];

    double        vib_omega_body[3]{}; // Leaky-integrated 1P + NbP vibration angular rate [rad/s]
    double        gyro_bias_dps[3]{};  // Gauss-Markov gyro drift [deg/s]
    std::uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
    double        cached_dt_s      = 0.0;
    double        cached_leak_dec  = 1.0;
    double        cached_gm_phi    = 1.0;
    double        cached_gm_sigma  = 0.0;
    double        cached_gyro_std  = 0.0;
    double        cached_acc_std   = 0.0;

    float         last_gyro_raw_dps[3]{};
    float         last_gyro_aaf_dps[3]{};
    float         last_acc_aaf_g[3]{};
};

// Build default VirtualImuConfig for a preset & IMU model
VirtualImuConfig MakeImuConfigFromPreset(const fpv::SimPresetParams& preset) noexcept;

// Initialize VirtualImuState filters & PRNG
void InitVirtualImu(VirtualImuState& imu, const VirtualImuConfig& cfg) noexcept;

// Step virtual MEMS IMU at 64 kHz: injects 1P bell+chipped-blade centrifugal imbalance &
// NbP blade-pass ripple through silicone grommet H_mount(s) + 2nd-order DF-II Transposed AAF.
void StepVirtualImu64kHz(
    VirtualImuState& imu,
    const fpv::Vec3d& omega_body_rad_s,
    const fpv::Vec3d& specific_force_body_mps2,
    const fpv::Vec3f& inertia_diag_kgm2,
    float mass_kg,
    const fpv::Vec3f motor_pos_body_m[fpv::kMaxMotors],
    const BladeSpanSoA rotors[fpv::kMaxMotors],
    const float rotor_omega_signed[fpv::kMaxMotors],
    const float rotor_psi0_rad[fpv::kMaxMotors],
    const float rotor_torque_aero_nm[fpv::kMaxMotors],
    double dt_s) noexcept;

// Pure fp64 6-DOF RK4 rigid-body step (body-to-world Hamilton quaternion, Euler gyroscopic precession)
void StepRigidBody6DOF_RK4(
    fpv::Vec3d& pos_world_m,
    fpv::Vec3d& vel_world_mps,
    fpv::Quatd& orientation,
    fpv::Vec3d& omega_body_rad_s,
    fpv::Vec3d& out_specific_force_body_mps2,
    const fpv::Vec3d& force_world_n,
    const fpv::Vec3d& torque_body_nm,
    const fpv::Vec3d& rotor_ang_mom_body_nms,
    double mass_kg,
    const fpv::Vec3d& inertia_diag_kgm2,
    double dt_s) noexcept;

// =============================================================================
// Complete 64 kHz Sub-Stepped Quadcopter Physics Engine (Core 8 Master Loop)
// =============================================================================
struct QuadPhysicsEngine64kHz {
    fpv::SimPresetParams preset{};
    BladeSpanSoA         rotors[fpv::kMaxMotors]{};
    DuctAeroParams       duct{};
    BatteryParams        battery{};
    MotorEscParams       motor_esc{};
    PowertrainState      powertrain{};
    VirtualImuState      imu{};
    fpv::DroneState6DOF  state{};

    // Exact integer microsecond tracking for 8 kHz (125 us) / 3.2 kHz (312/313 us)
    std::uint64_t        reported_imu_time_us = 0ULL;
    std::uint32_t        last_damage_epoch    = 0xFFFFFFFFu;
    float                air_density_kgm3     = fpv::kAirDensitySeaLevel;
    float                air_viscosity_pas    = fpv::kAirDynViscosity;
    bool                 enable_ground_plane  = false; // Simple analytical z>=0 ground clamp if desired
    double               ground_z_m           = 0.0;
};

// Initialize full quadcopter engine from canonical SimPresetParams
void InitQuadPhysicsEngine(
    QuadPhysicsEngine64kHz& eng,
    const fpv::SimPresetParams& preset,
    const fpv::Vec3d& init_pos_world_m = {0.0, 0.0, 1.5},
    double initial_soc = 1.0) noexcept;

// Execute a single 64 kHz (dt = 15.625 us) sub-step of BEMT + Duct + Powertrain + 6-DOF + Virtual IMU.
// throttle_cmd[4] in [-1, 1]; ambient_wind_world_mps is global wind; optional wake_probe & ext forces may be nullptr.
fpv::AeroFeedbackPacket StepQuadSubstep64kHz(
    QuadPhysicsEngine64kHz& eng,
    const float throttle_cmd[fpv::kMaxMotors],
    const fpv::Vec3f& ambient_wind_world_mps,
    const fpv::gpu::RotorWakeProbe64* wake_probe = nullptr,
    const fpv::Vec3d* external_force_world_n = nullptr,
    const fpv::Vec3d* external_torque_body_nm = nullptr,
    fpv::gpu::RotorActuatorSplat64* out_gpu_splat = nullptr) noexcept;

// Execute one full virtual IMU frame:
//   - 8 back-to-back 64 kHz sub-steps for ICM-42688-P (8 kHz, exact 125 us)
//   - 20 back-to-back 64 kHz sub-steps for BMI270 (3.2 kHz, exact alternating 312/313 us)
// Outputs out_delta_us (zero cumulative drift) and latest AeroFeedbackPacket.
fpv::AeroFeedbackPacket StepQuadImuFrame(
    QuadPhysicsEngine64kHz& eng,
    const float throttle_cmd[fpv::kMaxMotors],
    const fpv::Vec3f& ambient_wind_world_mps,
    std::uint64_t& out_delta_us,
    const fpv::gpu::RotorWakeProbe64* wake_probe = nullptr,
    const fpv::Vec3d* external_force_world_n = nullptr,
    const fpv::Vec3d* external_torque_body_nm = nullptr,
    fpv::gpu::RotorActuatorSplat64* out_gpu_splat = nullptr) noexcept;

} // namespace fpv::aero
