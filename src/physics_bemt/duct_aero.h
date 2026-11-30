// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// Copyright (c) 2026 RealDrone-FPV (libfpv-hetero)
//
// Workstream 2.2: Shrouded Whoop Bellmouth Lip Suction sigma_eff(mu),
// Tip-Gap Leakage eta_gap, Ram Momentum Drag, and Crosswind Nose-Up
// Pitching Moment M_duct.

#pragma once

#include "libfpv_hetero/types.h"

namespace fpv::aero {

struct DuctAeroParams {
    bool  enabled        = false;
    float rotor_radius_m = 0.0155f;
    float outer_radius_m = 0.0182f;
    float duct_height_m  = 0.0110f;
    float tip_gap_m      = 0.0007f;
    float lip_radius_m   = 0.0020f;
    float sigma_d        = 1.12f;   // Diffuser expansion ratio A_exit / A_disk
    float cm_lip         = 0.16f;   // Crosswind lip pitching moment coefficient
    float delta_z_lip_m  = 0.0055f; // Vertical offset of bellmouth lip above rotor plane [m]
    float k_ram          = 0.92f;   // Momentum turn factor for ingested crossflow
    float cd_shroud      = 0.85f;   // External cylindrical shroud profile drag coefficient
};

struct DuctAeroOutput {
    float      eta_gap;             // Tip-gap efficiency exp(-14 * delta_tip / R)
    float      advance_ratio_mu;    // Crossflow advance ratio |V_inf_xy| / (|Omega| * R)
    float      sigma_eff;           // Effective bellmouth lip/diffuser augmentation ratio
    float      lip_thrust_n;        // Extra axial suction thrust on duct lip [N]
    fpv::Vec3f ram_drag_body_n;     // In-plane ram momentum + shroud profile drag [N]
    fpv::Vec3f total_force_body_n;  // Combined duct force (ram_drag_xy + lip_thrust_z) [N]
    fpv::Vec3f moment_body_nm;      // Local duct pitching/rolling moment M_duct [N*m]
};

// Build DuctAeroParams from canonical SimPresetParams
DuctAeroParams MakeDuctParamsFromPreset(const fpv::SimPresetParams& preset) noexcept;

// Evaluate tip-gap leakage efficiency eta_gap = exp(-14.0 * delta_tip / R)
float ComputeDuctGapEfficiency(float tip_gap_m, float rotor_radius_m) noexcept;

// Evaluate advance-ratio-dependent Bellmouth lip suction multiplier sigma_eff(mu)
float ComputeDuctSigmaEff(const DuctAeroParams& p, float mu) noexcept;

// Evaluate full 3D shrouded duct aerodynamic forces & crosswind nose-up moment for one rotor.
// v_rel_air_body_mps = v_wind_body - v_hub_body (relative freestream air velocity in body frame).
DuctAeroOutput EvalShroudedDuctAero(
    const DuctAeroParams& p,
    float rotor_thrust_n,
    float omega_rad_s,
    float v_ind_duct_mps,
    const fpv::Vec3f& v_rel_air_body_mps,
    float rho_air) noexcept;

} // namespace fpv::aero
