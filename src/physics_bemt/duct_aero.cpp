// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// Copyright (c) 2026 RealDrone-FPV (libfpv-hetero)

#include "duct_aero.h"

#include <algorithm>
#include <cmath>

namespace fpv::aero {

DuctAeroParams MakeDuctParamsFromPreset(const fpv::SimPresetParams& preset) noexcept {
    DuctAeroParams p{};
    p.enabled        = (preset.has_duct != 0u);
    p.rotor_radius_m = std::max(preset.rotor_radius_m, 0.005f);
    p.outer_radius_m = (preset.duct_outer_radius_m > p.rotor_radius_m)
                           ? preset.duct_outer_radius_m
                           : (p.rotor_radius_m * 1.15f);
    p.duct_height_m  = (preset.duct_height_m > 0.0f) ? preset.duct_height_m : (0.70f * p.rotor_radius_m);
    p.tip_gap_m      = std::max(preset.duct_tip_gap_m, 0.0f);
    p.lip_radius_m   = std::max(preset.duct_lip_radius_m, 0.0f);
    p.sigma_d        = std::max(preset.duct_sigma_d, 1.0f);
    p.cm_lip         = std::max(preset.duct_cm_lip, 0.0f);
    p.delta_z_lip_m  = 0.5f * p.duct_height_m;
    p.k_ram          = 0.92f;
    p.cd_shroud      = 0.85f;
    return p;
}

float ComputeDuctGapEfficiency(float tip_gap_m, float rotor_radius_m) noexcept {
    const float R = std::max(rotor_radius_m, 1e-4f);
    const float ratio = std::max(tip_gap_m, 0.0f) / R;
    return std::exp(-14.0f * ratio);
}

float ComputeDuctSigmaEff(const DuctAeroParams& p, float mu) noexcept {
    if (!p.enabled) return 1.0f;
    const float R       = std::max(p.rotor_radius_m, 1e-4f);
    const float eta_gap = ComputeDuctGapEfficiency(p.tip_gap_m, R);
    const float r_lip_hat = std::max(p.lip_radius_m, 0.0f) / R;
    const float mu2     = mu * mu;
    return 1.0f + (p.sigma_d - 1.0f) * eta_gap + eta_gap * (1.65f * r_lip_hat) / (1.0f + 6.0f * mu2);
}

DuctAeroOutput EvalShroudedDuctAero(
    const DuctAeroParams& p,
    float rotor_thrust_n,
    float omega_rad_s,
    float v_ind_duct_mps,
    const fpv::Vec3f& v_rel_air_body_mps,
    float rho_air) noexcept
{
    DuctAeroOutput out{};
    if (!p.enabled) {
        out.eta_gap   = 0.0f;
        out.sigma_eff = 1.0f;
        return out;
    }

    const float R          = std::max(p.rotor_radius_m, 1e-4f);
    const float A_disk     = fpv::kPiF * R * R;
    const float v_xy_mag   = std::hypot(v_rel_air_body_mps.x, v_rel_air_body_mps.y);
    const float v_tip      = std::max(std::fabs(omega_rad_s) * R, 1.0f);
    const float mu         = v_xy_mag / v_tip;

    out.eta_gap          = ComputeDuctGapEfficiency(p.tip_gap_m, R);
    out.advance_ratio_mu = mu;
    out.sigma_eff        = ComputeDuctSigmaEff(p, mu);

    // Bellmouth lip suction generates extra thrust in forward (positive) flow;
    // negligible diffuser benefit during Turtle Mode reverse flow.
    out.lip_thrust_n = (rotor_thrust_n > 0.0f)
                           ? ((out.sigma_eff - 1.0f) * rotor_thrust_n)
                           : 0.0f;

    // Ingested axial velocity through the duct: v_ind_duct + max(0, -w_inf)
    // (w_inf < 0 when air enters from above, e.g. climb or forward tilt)
    const float v_through = std::max(0.0f, v_ind_duct_mps + std::max(0.0f, -v_rel_air_body_mps.z));
    const float mdot_duct = rho_air * A_disk * v_through;

    // Ram momentum drag (turning horizontal crossflow into axial duct flow) + outer shroud drag
    const float A_shroud   = 2.0f * p.outer_radius_m * p.duct_height_m;
    const float drag_coeff = p.k_ram * mdot_duct + 0.5f * rho_air * p.cd_shroud * A_shroud * v_xy_mag;

    out.ram_drag_body_n = {
        drag_coeff * v_rel_air_body_mps.x,
        drag_coeff * v_rel_air_body_mps.y,
        0.0f
    };

    out.total_force_body_n = {
        out.ram_drag_body_n.x,
        out.ram_drag_body_n.y,
        out.lip_thrust_n
    };

    // Nose-up crosswind pitching moment (ARCHITECTURE_AND_MATH.md Eq. 414):
    // M_duct = (dz_lip * z_hat) x F_ram + C_m_lip * rho * A_disk * R * |V_xy| * v_through * (z_hat x V_xy_hat)
    const fpv::Vec3f z_hat{0.0f, 0.0f, 1.0f};
    const fpv::Vec3f m_ram = (z_hat * p.delta_z_lip_m).cross(out.ram_drag_body_n);

    const float inv_vxy = 1.0f / (v_xy_mag + 1e-6f);
    const fpv::Vec3f v_xy_dir{v_rel_air_body_mps.x * inv_vxy, v_rel_air_body_mps.y * inv_vxy, 0.0f};
    const float m_lip_mag = p.cm_lip * rho_air * A_disk * R * v_xy_mag * v_through;
    const fpv::Vec3f m_lip = z_hat.cross(v_xy_dir) * m_lip_mag;

    out.moment_body_nm = m_ram + m_lip;
    return out;
}

} // namespace fpv::aero
