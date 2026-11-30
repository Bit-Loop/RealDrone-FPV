// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// Copyright (c) 2026 RealDrone-FPV (libfpv-hetero)
//
// Workstream 1.3: 64-Byte Aligned BladeSpanSoA & 16-Station Azimuthal BEMT
// with Branchless FastAtan2, Prandtl Tip/Root Loss, __mmask16 Damaged-Station
// Clipping, 2-Mode Semi-Implicit Euler Flapping & Torsional Twist ODEs,
// Dynamic Modal Inertia + Centrifugal Eccentricity delta(mr) Update, and
// AVX-512 (Primary) + AVX2 + Scalar Implementations.

#pragma once

#include "libfpv_hetero/gpu_types.h"
#include "libfpv_hetero/types.h"
#include "polar_360.h"

#include <cstddef>
#include <cstdint>

namespace fpv::aero {

inline constexpr int kMaxBlades = fpv::kMaxBladesPerRotor; // 4
inline constexpr int kStations  = fpv::kBemtStations;      // 16

struct alignas(64) BladeSpanSoA {
    // Shared spanwise blade geometry (each 16-float array is 64-byte aligned)
    alignas(64) float r[kStations];
    alignas(64) float dr[kStations];
    alignas(64) float chord[kStations];
    alignas(64) float theta0[kStations];
    alignas(64) float psi_torsion[kStations];
    alignas(64) float station_mass[kStations];

    // Per-blade 16-station aerodynamic & damage arrays (each row 64-byte aligned)
    alignas(64) float delta_theta_bend[kMaxBlades][kStations];
    alignas(64) float v_ind[kMaxBlades][kStations];
    alignas(64) float v_ind_t[kMaxBlades][kStations];
    alignas(64) float u_lbm_t[kMaxBlades][kStations];
    alignas(64) float u_lbm_z[kMaxBlades][kStations];
    alignas(64) float prev_dL[kMaxBlades][kStations];
    alignas(64) float dL_dt[kMaxBlades][kStations];
    alignas(64) float dT_station[kMaxBlades][kStations];
    alignas(64) float dFt_station[kMaxBlades][kStations];

    // Per-blade structural survival mask & 2-mode aeroelastic states
    std::uint16_t intact_mask[kMaxBlades];
    float beta[kMaxBlades];
    float beta_dot[kMaxBlades];
    float twist[kMaxBlades];
    float twist_dot[kMaxBlades];
    float I_beta[kMaxBlades];
    float I_theta[kMaxBlades];

    // Dynamic damage-updated mass moments & surviving geometry
    float mr_intact_ref;
    float mr_blade[kMaxBlades];
    float delta_mr[kMaxBlades];         // Centrifugal imbalance shift delta(mr) [kg*m]
    float surviving_radius[kMaxBlades]; // Outermost intact radius [m] for rotor shader
    float rotor_prop_inertia_kgm2;      // Total surviving propeller spin inertia [kg*m^2]

    // Blade structural & geometric constants
    float R;
    float r_hub;
    float e_beta;
    float e_ea;
    float K_p_beta;
    float K_beta;
    float C_beta;
    float eps_beta;
    float K_theta;
    float C_theta;
    float tip_loss_duct_boost;          // 1.0 open rotor; >1.0 shrouded whoop duct
    float lbm_inflow_blend;             // 0.0 standalone BEMT inflow; 1.0 full GPU LBM wake
    int   num_blades;
    bool  u_lbm_dirty;                  // Avoids redundant zeroing when LBM wake probe is absent

    // Offset-hinge 1st mass moment, VRS propwash shedding state & forward-flight inflow skew
    float S_beta[kMaxBlades];           // sum(m_i * (r_i - e_beta)) [kg*m] for offset-hinge hub shear
    float vrs_phase;                    // Deterministic Strouhal vortex-shedding phase [rad]
    float vrs_intensity;                // Smoothed VRS severity [0..1] (0 in hover/climb/fast cruise)
    float blade_skew_slope;             // Per-blade Pitt-Peters longitudinal skew (-k_x * cos_fwd / R) [1/m]
    float blade_vrs_dv;                 // Per-blade unsteady VRS axial inflow gust [m/s]
    float mean_v_ind_prev;              // Previous-step disk-averaged induced velocity [m/s]
    float prev_thrust_n;                // Previous-step rotor thrust [N] for exact v_h = sqrt(|T|/(2*rho*A))

    Polar360Params polar;
};

static_assert(alignof(BladeSpanSoA) == 64, "BladeSpanSoA must be 64-byte aligned");
static_assert(std::is_trivially_copyable_v<BladeSpanSoA>, "BladeSpanSoA must remain trivially copyable");
static_assert(offsetof(BladeSpanSoA, r) % 64 == 0);
static_assert(offsetof(BladeSpanSoA, dr) % 64 == 0);
static_assert(offsetof(BladeSpanSoA, chord) % 64 == 0);
static_assert(offsetof(BladeSpanSoA, theta0) % 64 == 0);
static_assert(offsetof(BladeSpanSoA, psi_torsion) % 64 == 0);
static_assert(offsetof(BladeSpanSoA, station_mass) % 64 == 0);
static_assert(offsetof(BladeSpanSoA, delta_theta_bend) % 64 == 0);
static_assert(offsetof(BladeSpanSoA, v_ind) % 64 == 0);
static_assert(offsetof(BladeSpanSoA, dT_station) % 64 == 0);
static_assert(offsetof(BladeSpanSoA, dFt_station) % 64 == 0);

struct RotorStepOutput {
    float       thrust_n;            // Total rotor axial thrust along +Z_b [N]
    float       torque_aero_nm;      // Total aerodynamic drag torque resisting spin [N*m]
    fpv::Vec3f  hub_force_body_n;    // Full 3D aerodynamic hub force in body frame [N]
    fpv::Vec3f  hub_moment_body_nm;  // Flapping/H-force hub moment (X,Y) + aero reaction (Z) [N*m]
    float       mean_beta_rad;       // Mean blade flapping cone angle [rad]
    float       mean_twist_rad;      // Mean blade torsional twist [rad]
    float       mean_v_ind_mps;      // Area-averaged induced velocity [m/s]
    float       max_tip_mach;        // Peak tip Mach number
};

struct SteadyBemtResult {
    float thrust_n;
    float torque_nm;
    float power_w;
    float ct;                        // UIUC convention: T / (rho * n^2 * D^4)
    float cp;                        // UIUC convention: P / (rho * n^3 * D^5)
    float eta;                       // Propulsive efficiency: J * CT / CP
    float advance_ratio_J;           // V_axial / (n * D)
    float mean_v_ind_mps;
    int   iterations;
};

// Initialize a 16-station BladeSpanSoA from canonical SimPresetParams
void InitBladeSpanFromPreset(BladeSpanSoA& S, const fpv::SimPresetParams& preset) noexcept;

// Recompute modal inertias (I_beta, I_theta), spin inertia, surviving radius, and
// centrifugal imbalance delta(mr) from intact_mask[0..num_blades-1].
void UpdateBladeMassProperties(BladeSpanSoA& S) noexcept;

// Apply a station chip / damage mask update to a single blade and refresh mass properties
void ApplyBladeDamageMask(BladeSpanSoA& S, int blade_idx, std::uint16_t new_intact_mask) noexcept;

// Synchronize intact_mask & delta_theta_bend from canonical BladeDamageState
void SyncDamageFromState(BladeSpanSoA& S, int motor_idx, const fpv::BladeDamageState& dmg) noexcept;

// Write surviving_radius & eccentricity_mr back to canonical BladeDamageState
void ExportDamageMassProps(const BladeSpanSoA& S, int motor_idx, fpv::BladeDamageState& dmg) noexcept;

// Single-blade 16-station BEMT step (Scalar reference path — always compiled)
void StepBladeBEMT_Scalar(
    BladeSpanSoA& S,
    int b,
    float omega_eff,
    float v_hub_t,
    float v_hub_z,
    float omega_cross_r_z_per_m,
    float v_edgewise_mag,
    float rho_air,
    float mu_air,
    float dt,
    float& out_thrust,
    float& out_torque,
    float& out_hub_force_t,
    float& out_root_flap_moment) noexcept;

#if defined(__AVX2__) && defined(__FMA__)
// Single-blade 16-station BEMT step (2x8 AVX2+FMA path)
void StepBladeBEMT_AVX2(
    BladeSpanSoA& S,
    int b,
    float omega_eff,
    float v_hub_t,
    float v_hub_z,
    float omega_cross_r_z_per_m,
    float v_edgewise_mag,
    float rho_air,
    float mu_air,
    float dt,
    float& out_thrust,
    float& out_torque,
    float& out_hub_force_t,
    float& out_root_flap_moment) noexcept;
#endif

#if defined(__AVX512F__)
// Single-blade 16-station BEMT step (Primary Zen 5 16-wide AVX-512 path)
void StepBladeBEMT_AVX512(
    BladeSpanSoA& S,
    int b,
    float omega_eff,
    float v_hub_t,
    float v_hub_z,
    float omega_cross_r_z_per_m,
    float v_edgewise_mag,
    float rho_air,
    float mu_air,
    float dt,
    float& out_thrust,
    float& out_torque,
    float& out_hub_force_t,
    float& out_root_flap_moment) noexcept;
#endif

// Auto-dispatched single-blade BEMT step (AVX-512 -> AVX2 -> Scalar)
void StepBladeBEMT(
    BladeSpanSoA& S,
    int b,
    float omega_eff,
    float v_hub_t,
    float v_hub_z,
    float omega_cross_r_z_per_m,
    float v_edgewise_mag,
    float rho_air,
    float mu_air,
    float dt,
    float& out_thrust,
    float& out_torque,
    float& out_hub_force_t,
    float& out_root_flap_moment) noexcept;

// Step all blades of a single rotor at its current azimuth psi0_rad and signed shaft speed.
// Optional lbm_wake_body_vel_16 (16 station velocities in body frame [m/s]) may be nullptr.
RotorStepOutput StepRotorBEMT(
    BladeSpanSoA& S,
    int8_t spin_dir,
    float omega_signed_rad_s,
    float psi0_rad,
    const fpv::Vec3f& v_hub_body_mps,
    const fpv::Vec3f& omega_body_rad_s,
    const fpv::Vec3f* lbm_wake_body_vel_16,
    float rho_air,
    float mu_air,
    float dt) noexcept;

// Converge steady-state axial BEMT (for UIUC wind-tunnel validation & static thrust sweeps)
SteadyBemtResult SolveSteadyRotorBEMT(
    const BladeSpanSoA& S_in,
    float rpm,
    float v_axial_mps,
    float rho_air = fpv::kAirDensitySeaLevel,
    float mu_air  = fpv::kAirDynViscosity,
    int max_iters = 64) noexcept;

// Active compiled SIMD backend label ("AVX-512", "AVX2", or "Scalar")
const char* GetActiveSimdBackendName() noexcept;

} // namespace fpv::aero
