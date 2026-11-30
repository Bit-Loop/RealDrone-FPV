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

    const float t_safe   = std::isfinite(rotor_thrust_n) ? rotor_thrust_n : 0.0f;
    const float om_safe  = std::isfinite(omega_rad_s) ? omega_rad_s : 0.0f;
    const float vi_safe  = std::isfinite(v_ind_duct_mps) ? v_ind_duct_mps : 0.0f;
    const float vx_safe  = std::isfinite(v_rel_air_body_mps.x) ? v_rel_air_body_mps.x : 0.0f;
    const float vy_safe  = std::isfinite(v_rel_air_body_mps.y) ? v_rel_air_body_mps.y : 0.0f;
    const float vz_safe  = std::isfinite(v_rel_air_body_mps.z) ? v_rel_air_body_mps.z : 0.0f;
    const float rho_safe = (std::isfinite(rho_air) && rho_air > 0.05f) ? rho_air : fpv::kAirDensitySeaLevel;

    const float R          = std::max(p.rotor_radius_m, 1e-4f);
    const float A_disk     = fpv::kPiF * R * R;
    const float v_xy_mag   = std::hypot(vx_safe, vy_safe);
    const float v_tip      = std::max(std::fabs(om_safe) * R, 1.0f);
    const float mu         = v_xy_mag / v_tip;

    out.eta_gap          = ComputeDuctGapEfficiency(p.tip_gap_m, R);
    out.advance_ratio_mu = mu;
    out.sigma_eff        = ComputeDuctSigmaEff(p, mu);

    // Bellmouth lip suction generates extra thrust in forward (positive) flow;
    // negligible diffuser benefit during Turtle Mode / 3D reverse flow.
    out.lip_thrust_n = (t_safe > 0.0f)
                           ? ((out.sigma_eff - 1.0f) * t_safe)
                           : 0.0f;

    // Ingested axial velocity through the duct: forward draws from above (-vz > 0),
    // reverse draws from below (+vz > 0) so ram drag acts symmetrically in 3D inverted mode.
    const float v_through = (vi_safe >= 0.0f)
                                ? std::max(0.0f, vi_safe + std::max(0.0f, -vz_safe))
                                : std::max(0.0f, -vi_safe + std::max(0.0f, vz_safe));
    const float mdot_duct = rho_safe * A_disk * v_through;

    // Ram momentum drag (turning horizontal crossflow into axial duct flow) + outer shroud drag
    const float A_shroud   = 2.0f * p.outer_radius_m * p.duct_height_m;
    const float drag_coeff = p.k_ram * mdot_duct + 0.5f * rho_safe * p.cd_shroud * A_shroud * v_xy_mag;

    out.ram_drag_body_n = {
        drag_coeff * vx_safe,
        drag_coeff * vy_safe,
        0.0f
    };

    out.total_force_body_n = {
        out.ram_drag_body_n.x,
        out.ram_drag_body_n.y,
        out.lip_thrust_n
    };

    // Nose-up crosswind pitching moment (ARCHITECTURE_AND_MATH.md Eq. 414):
    // M_duct = (dz_lip * z_hat) x F_ram + C_m_lip * rho * A_disk * R * |V_xy| * v_through * (z_hat x V_xy_hat)
    // Bellmouth lip moment applies in forward ingested flow (t_safe > 0).
    const fpv::Vec3f z_hat{0.0f, 0.0f, 1.0f};
    const fpv::Vec3f m_ram = (z_hat * p.delta_z_lip_m).cross(out.ram_drag_body_n);

    const float inv_vxy = 1.0f / (v_xy_mag + 1e-6f);
    const fpv::Vec3f v_xy_dir{vx_safe * inv_vxy, vy_safe * inv_vxy, 0.0f};
    const float m_lip_mag = (t_safe > 0.0f)
                                ? (p.cm_lip * rho_safe * A_disk * R * v_xy_mag * v_through)
                                : 0.0f;
    const fpv::Vec3f m_lip = z_hat.cross(v_xy_dir) * m_lip_mag;

    out.moment_body_nm = m_ram + m_lip;
    return out;
}

} // namespace fpv::aero
