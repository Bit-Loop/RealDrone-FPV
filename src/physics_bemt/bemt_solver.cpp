// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// Copyright (c) 2026 RealDrone-FPV (libfpv-hetero)

#include "bemt_solver.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace fpv::aero {

namespace {

constexpr float kPi       = 3.14159265358979323846f;
constexpr float kTwoPi    = 6.28318530717958647692f;
constexpr float kInvTwoPi = 0.15915494309189533577f;
constexpr float kFourOverPiSq = 4.0f / (kPi * kPi);

inline float Clampf(float v, float lo, float hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline float WrapPiScalar(float a) noexcept {
    return a - kTwoPi * std::nearbyintf(a * kInvTwoPi);
}

inline float FastAtan2_Scalar(float y, float x) noexcept {
    const float ay = std::fabs(y);
    const float ax = std::fabs(x);
    const bool swap_m = (ay > ax);
    const float num = swap_m ? ax : ay;
    const float den = std::max(swap_m ? ay : ax, 1e-12f);
    const float z   = num / den;
    const float z2  = z * z;

    float p = (-0.0464964749f * z2 + 0.15931422f) * z2 - 0.327622764f;
    p = (p * z2) * z + z;
    if (swap_m) p = 1.5707963268f - p;
    if (x < 0.0f) p = kPi - p;
    return std::copysign(p, y);
}

inline float FastAcos01_Scalar(float x) noexcept {
    x = Clampf(x, 0.0f, 1.0f);
    const float p = (((-0.0187293f * x + 0.0742610f) * x - 0.2121144f) * x + 1.5707288f);
    return std::sqrt(std::max(1.0f - x, 0.0f)) * p;
}

} // namespace

const char* GetActiveSimdBackendName() noexcept {
#if defined(__AVX512F__)
    return "AVX-512";
#elif defined(__AVX2__) && defined(__FMA__)
    return "AVX2";
#else
    return "Scalar";
#endif
}

void UpdateBladeMassProperties(BladeSpanSoA& S) noexcept {
    float mr_ref = 0.0f;
    for (int i = 0; i < kStations; ++i) {
        mr_ref += S.station_mass[i] * S.r[i];
    }
    S.mr_intact_ref = mr_ref;

    float total_prop_inertia = 0.0f;
    const int nb = std::clamp(S.num_blades, 1, kMaxBlades);

    for (int b = 0; b < kMaxBlades; ++b) {
        const std::uint16_t mask = (b < nb) ? S.intact_mask[b] : 0u;
        float ib = 0.0f;
        float it = 0.0f;
        float mr = 0.0f;
        float r_max = S.r_hub;
        float iz = 0.0f;

        for (int i = 0; i < kStations; ++i) {
            if (((mask >> i) & 1u) != 0u) {
                const float mi = S.station_mass[i];
                const float ri = S.r[i];
                const float rh = ri - S.e_beta;
                const float ci = S.chord[i];
                const float psi_t = S.psi_torsion[i];

                ib += mi * rh * rh;
                it += mi * (ci * ci * (1.0f / 12.0f)) * (psi_t * psi_t);
                mr += mi * ri;
                iz += mi * ri * ri;
                r_max = std::max(r_max, std::min(S.R, ri + 0.5f * S.dr[i]));
            }
        }

        S.I_beta[b]           = std::max(ib, 1e-9f);
        S.I_theta[b]          = std::max(it, 1e-11f);
        S.mr_blade[b]         = mr;
        S.delta_mr[b]         = (b < nb) ? (mr - mr_ref) : 0.0f;
        S.surviving_radius[b] = r_max;
        if (b < nb) {
            total_prop_inertia += iz;
        }
    }
    S.rotor_prop_inertia_kgm2 = total_prop_inertia;
}

void ApplyBladeDamageMask(BladeSpanSoA& S, int blade_idx, std::uint16_t new_intact_mask) noexcept {
    if (blade_idx < 0 || blade_idx >= kMaxBlades) return;
    S.intact_mask[blade_idx] = new_intact_mask;
    // Zero stored aerodynamic state on sheared stations immediately
    for (int i = 0; i < kStations; ++i) {
        if (((new_intact_mask >> i) & 1u) == 0u) {
            S.v_ind[blade_idx][i]       = 0.0f;
            S.v_ind_t[blade_idx][i]     = 0.0f;
            S.prev_dL[blade_idx][i]     = 0.0f;
            S.dL_dt[blade_idx][i]       = 0.0f;
            S.dT_station[blade_idx][i]  = 0.0f;
            S.dFt_station[blade_idx][i] = 0.0f;
        }
    }
    UpdateBladeMassProperties(S);
}

void SyncDamageFromState(BladeSpanSoA& S, int motor_idx, const fpv::BladeDamageState& dmg) noexcept {
    if (motor_idx < 0 || motor_idx >= fpv::kMaxMotors) return;
    bool mask_changed = false;
    for (int b = 0; b < kMaxBlades; ++b) {
        if (S.intact_mask[b] != dmg.intact_mask[motor_idx][b]) {
            S.intact_mask[b] = dmg.intact_mask[motor_idx][b];
            mask_changed = true;
        }
        std::memcpy(S.delta_theta_bend[b], dmg.delta_theta_bend[motor_idx][b], sizeof(float) * kStations);
    }
    if (mask_changed) {
        UpdateBladeMassProperties(S);
    }
}

void ExportDamageMassProps(const BladeSpanSoA& S, int motor_idx, fpv::BladeDamageState& dmg) noexcept {
    if (motor_idx < 0 || motor_idx >= fpv::kMaxMotors) return;
    for (int b = 0; b < kMaxBlades; ++b) {
        dmg.intact_mask[motor_idx][b]        = S.intact_mask[b];
        dmg.surviving_radius_m[motor_idx][b] = S.surviving_radius[b];
        dmg.eccentricity_mr[motor_idx][b]    = S.delta_mr[b];
    }
}

void InitBladeSpanFromPreset(BladeSpanSoA& S, const fpv::SimPresetParams& preset) noexcept {
    std::memset(&S, 0, sizeof(S));

    S.R          = std::max(preset.rotor_radius_m, 0.005f);
    S.r_hub      = (preset.hub_radius_m > 0.0f) ? preset.hub_radius_m : (0.15f * S.R);
    S.e_beta     = preset.hinge_offset_m;
    S.e_ea       = preset.elastic_axis_offset_m;
    S.K_p_beta   = preset.k_p_beta;
    S.K_beta     = preset.k_beta;
    S.C_beta     = preset.c_beta;
    S.eps_beta   = preset.eps_beta;
    S.K_theta    = preset.k_theta;
    S.C_theta    = preset.c_theta;
    S.num_blades = std::clamp(static_cast<int>(preset.num_blades), 1, kMaxBlades);
    S.polar      = MakePolarFromPresetParams(preset);
    S.lbm_inflow_blend = 0.0f;

    // Shrouded whoop duct suppresses tip-vortex leakage according to tip gap
    if (preset.has_duct != 0u) {
        const float eta_gap = std::exp(-14.0f * (preset.duct_tip_gap_m / S.R));
        S.tip_loss_duct_boost = 1.0f / std::max(1.0f - 0.75f * eta_gap, 0.25f);
    } else {
        S.tip_loss_duct_boost = 1.0f;
    }

    const float span = S.R - S.r_hub;
    const float dr_u = span / static_cast<float>(kStations);

    // Compute normalized chord shape & mass distribution
    float raw_chord[kStations];
    float chord_sum = 0.0f;
    for (int i = 0; i < kStations; ++i) {
        const float xi = (static_cast<float>(i) + 0.5f) / static_cast<float>(kStations);
        // Smooth FPV propeller planform (fuller mid-blade, rounded tip)
        raw_chord[i] = 0.70f + 0.50f * std::sin(kPi * std::pow(xi, 0.78f));
        chord_sum += raw_chord[i];
    }
    const float chord_scale = preset.mean_chord_m * static_cast<float>(kStations) / std::max(chord_sum, 1e-6f);

    float mass_weight[kStations];
    float mass_w_sum = 0.0f;
    for (int i = 0; i < kStations; ++i) {
        const float xi = (static_cast<float>(i) + 0.5f) / static_cast<float>(kStations);
        S.r[i]           = S.r_hub + (static_cast<float>(i) + 0.5f) * dr_u;
        S.dr[i]          = dr_u;
        S.chord[i]       = raw_chord[i] * chord_scale;
        S.theta0[i]      = preset.pitch_tip_rad + (preset.pitch_root_rad - preset.pitch_tip_rad) * std::pow(1.0f - xi, 1.35f);
        S.psi_torsion[i] = std::sin(0.5f * kPi * xi);
        mass_weight[i]   = S.chord[i] * S.chord[i] * S.dr[i];
        mass_w_sum      += mass_weight[i];
    }

    const float blade_m = std::max(preset.blade_mass_kg, 1e-6f);
    for (int i = 0; i < kStations; ++i) {
        S.station_mass[i] = blade_m * (mass_weight[i] / std::max(mass_w_sum, 1e-12f));
    }

    for (int b = 0; b < kMaxBlades; ++b) {
        S.intact_mask[b] = (b < S.num_blades) ? 0xFFFFu : 0u;
    }
    UpdateBladeMassProperties(S);
}

// ============================================================================
// Scalar Reference 16-Station BEMT Blade Step
// ============================================================================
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
    float& out_root_flap_moment) noexcept
{
    const std::uint16_t mask = S.intact_mask[b];
    const float half_Nb     = 0.5f * static_cast<float>(S.num_blades);
    const float half_Nb_tip = half_Nb * S.tip_loss_duct_boost;
    const float inv_mu_rho  = rho_air / std::max(mu_air, 1e-9f);
    const float inv_dt      = 1.0f / std::max(dt, 1e-9f);
    const float w_self      = 1.0f - Clampf(S.lbm_inflow_blend, 0.0f, 1.0f);
    const float nb_f        = static_cast<float>(S.num_blades);
    const float v_edge2     = v_edgewise_mag * v_edgewise_mag;
    const float half_rho    = 0.5f * rho_air;
    const float four_pi_rho = 4.0f * kPi * rho_air;
    const float tau_num     = 0.849f * S.R;

    float sum_T      = 0.0f;
    float sum_Q      = 0.0f;
    float sum_Ft     = 0.0f;
    float sum_Mflap  = 0.0f;
    float sum_Mtors  = 0.0f;

    for (int i = 0; i < kStations; ++i) {
        const bool intact = (((mask >> i) & 1u) != 0u);
        if (!intact) {
            S.dT_station[b][i]  = 0.0f;
            S.dFt_station[b][i] = 0.0f;
            S.dL_dt[b][i]       = (0.0f - S.prev_dL[b][i]) * inv_dt;
            S.prev_dL[b][i]     = 0.0f;
            S.v_ind[b][i]       = 0.0f;
            S.v_ind_t[b][i]     = 0.0f;
            continue;
        }

        const float ri       = S.r[i];
        const float dri      = S.dr[i];
        const float ci       = S.chord[i];
        const float r_hinge  = ri - S.e_beta;
        const float v_ind_i  = S.v_ind[b][i];
        const float v_indt_i = S.v_ind_t[b][i];

        const float v_ax_free = omega_cross_r_z_per_m * ri + v_hub_z - S.u_lbm_z[b][i];
        const float U_T = omega_eff * ri + v_hub_t - S.u_lbm_t[b][i] - v_indt_i;
        const float U_P = v_ax_free + v_ind_i + r_hinge * S.beta_dot[b];

        const float W2  = U_T * U_T + U_P * U_P;
        const float W   = std::sqrt(std::max(W2, 1e-8f));
        const float phi = FastAtan2_Scalar(U_P, U_T);

        const float theta_eff = S.theta0[i] + S.delta_theta_bend[b][i]
                              + S.twist[b] * S.psi_torsion[i]
                              - S.K_p_beta * S.beta[b];
        const float alpha = WrapPiScalar(theta_eff - phi);
        const float Re    = inv_mu_rho * W * ci;

        float CL = 0.0f, CD = 0.0f, CM = 0.0f;
        EvalAirfoilPolar360_Scalar(alpha, Re, S.polar, CL, CD, CM);

        const float inv_W   = 1.0f / W;
        const float sin_phi = U_P * inv_W;
        const float cos_phi = U_T * inv_W;
        const float abs_sin = std::fabs(sin_phi);

        const float denom  = ri * abs_sin + 1e-4f;
        const float f_tip  = std::min(half_Nb_tip * std::max(S.R - ri, 0.0f) / denom, 20.0f);
        const float f_root = std::min(half_Nb * std::max(ri - S.r_hub, 0.0f) / denom, 20.0f);
        const float F_loss  = std::min(1.0f, kFourOverPiSq * FastAcos01_Scalar(std::exp(-f_tip))
                                                           * FastAcos01_Scalar(std::exp(-f_root)));
        // Single-counted Prandtl tip/root loss:
        //   - Standalone momentum BEMT (lbm_inflow_blend=0): F acts in momentum balance (raising tip v_ind).
        //   - LBM-coupled wake (lbm_inflow_blend=1): F scales blade lift directly per Eq. (213).
        const float lbm_b   = 1.0f - w_self;
        const float F_blade = 1.0f - lbm_b * (1.0f - F_loss);
        const float F_mom   = std::max(1.0f - w_self * (1.0f - F_loss), 0.05f);

        const float q_area = half_rho * W2 * ci * dri;
        const float dL     = q_area * (F_blade * CL);
        const float dD     = q_area * CD;

        const float dT  = dL * cos_phi - dD * sin_phi;
        const float dFt = dL * sin_phi + dD * cos_phi;
        const float dQ  = dFt * ri;

        S.dL_dt[b][i]       = (dL - S.prev_dL[b][i]) * inv_dt;
        S.prev_dL[b][i]     = dL;
        S.dT_station[b][i]  = dT;
        S.dFt_station[b][i] = dFt;

        sum_T     += dT;
        sum_Q     += dQ;
        sum_Ft    += dFt;
        sum_Mflap += r_hinge * dT;
        sum_Mtors += S.psi_torsion[i] * (q_area * ci * CM + S.e_ea * dT);

        // Pitt-Peters dynamic inflow relaxation (axial + swirl)
        const float mom_den = four_pi_rho * ri * dri * F_mom;
        const float T_mom   = (nb_f * dT) / mom_den;
        const float Ft_mom  = (nb_f * dFt) / mom_den;
        const float v_tot_z = v_ax_free + v_ind_i;
        const float u_flow  = std::sqrt(v_edge2 + v_tot_z * v_tot_z);
        const float u_vrs   = std::max(0.5f * std::sqrt(std::fabs(T_mom)), 0.25f);
        const float u_mass  = std::max(u_flow, u_vrs);

        const float v_eq_ax = T_mom / u_mass;
        const float v_eq_t  = Clampf(Ft_mom / u_mass, -0.35f * std::fabs(omega_eff * ri),
                                                      +0.35f * std::fabs(omega_eff * ri));
        const float tau_in  = tau_num / std::max(u_mass, 1.5f);
        const float relax   = std::min(dt / (tau_in + dt), 0.35f);

        S.v_ind[b][i]   = v_ind_i  + relax * (w_self * v_eq_ax - v_ind_i);
        S.v_ind_t[b][i] = v_indt_i + relax * (w_self * v_eq_t  - v_indt_i);
    }

    out_thrust      = sum_T;
    out_torque      = sum_Q;
    out_hub_force_t = sum_Ft;

    // 2-mode semi-implicit symplectic Euler flapping & torsional twist ODEs
    const float omega2  = omega_eff * omega_eff;
    const float Ib      = std::max(S.I_beta[b], 1e-9f);
    const float k_eff_b = S.K_beta + Ib * omega2 * (1.0f + S.eps_beta);
    S.beta_dot[b] = (S.beta_dot[b] + dt * (sum_Mflap - k_eff_b * S.beta[b]) / Ib) / (1.0f + dt * S.C_beta / Ib);
    S.beta[b]     = Clampf(S.beta[b] + dt * S.beta_dot[b], -0.45f, 0.45f);

    const float It      = std::max(S.I_theta[b], 1e-11f);
    const float k_eff_t = S.K_theta + It * omega2;
    S.twist_dot[b] = (S.twist_dot[b] + dt * (sum_Mtors - k_eff_t * S.twist[b]) / It) / (1.0f + dt * S.C_theta / It);
    S.twist[b]     = Clampf(S.twist[b] + dt * S.twist_dot[b], -0.35f, 0.35f);

    out_root_flap_moment = S.K_beta * S.beta[b] + S.C_beta * S.beta_dot[b] + S.e_beta * out_thrust;
}

// ============================================================================
// AVX2 + FMA 2x8-Station BEMT Blade Step
// ============================================================================
#if defined(__AVX2__) && defined(__FMA__)
namespace {

inline float HorizontalSum_AVX2(__m256 v) noexcept {
    const __m128 lo  = _mm256_castps256_ps128(v);
    const __m128 hi  = _mm256_extractf128_ps(v, 1);
    __m128 sum4      = _mm_add_ps(lo, hi);
    __m128 shuf      = _mm_movehdup_ps(sum4);
    __m128 sum2      = _mm_add_ps(sum4, shuf);
    shuf             = _mm_movehl_ps(shuf, sum2);
    return _mm_cvtss_f32(_mm_add_ss(sum2, shuf));
}

inline __m256 Mask8FromBits_AVX2(std::uint32_t bits8) noexcept {
    const __m256i v_bits = _mm256_set1_epi32(static_cast<int>(bits8));
    const __m256i shifts = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i masked = _mm256_and_si256(v_bits, shifts);
    return _mm256_castsi256_ps(_mm256_cmpeq_epi32(masked, shifts));
}

} // namespace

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
    float& out_root_flap_moment) noexcept
{
    const __m256 abs_mask    = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 zero        = _mm256_setzero_ps();
    const __m256 one         = _mm256_set1_ps(1.0f);
    const __m256 two_pi      = _mm256_set1_ps(kTwoPi);
    const __m256 inv_2pi     = _mm256_set1_ps(kInvTwoPi);
    const __m256 v_omega     = _mm256_set1_ps(omega_eff);
    const __m256 v_vhub_t    = _mm256_set1_ps(v_hub_t);
    const __m256 v_vhub_z    = _mm256_set1_ps(v_hub_z);
    const __m256 v_om_r_z    = _mm256_set1_ps(omega_cross_r_z_per_m);
    const __m256 v_ebeta     = _mm256_set1_ps(S.e_beta);
    const __m256 v_eea       = _mm256_set1_ps(S.e_ea);
    const __m256 v_beta_dot  = _mm256_set1_ps(S.beta_dot[b]);
    const __m256 v_twist     = _mm256_set1_ps(S.twist[b]);
    const __m256 v_kp_beta   = _mm256_set1_ps(S.K_p_beta * S.beta[b]);
    const __m256 v_rho_mu    = _mm256_set1_ps(rho_air / std::max(mu_air, 1e-9f));
    const __m256 v_half_rho  = _mm256_set1_ps(0.5f * rho_air);
    const __m256 v_inv_dt    = _mm256_set1_ps(1.0f / std::max(dt, 1e-9f));
    const __m256 v_R         = _mm256_set1_ps(S.R);
    const __m256 v_rhub      = _mm256_set1_ps(S.r_hub);
    const __m256 v_half_Nb   = _mm256_set1_ps(0.5f * static_cast<float>(S.num_blades));
    const __m256 v_half_Nbt  = _mm256_set1_ps(0.5f * static_cast<float>(S.num_blades) * S.tip_loss_duct_boost);
    const __m256 v_4pi2      = _mm256_set1_ps(kFourOverPiSq);
    const __m256 v_nb        = _mm256_set1_ps(static_cast<float>(S.num_blades));
    const __m256 v_4pirho    = _mm256_set1_ps(4.0f * kPi * rho_air);
    const __m256 v_edge2     = _mm256_set1_ps(v_edgewise_mag * v_edgewise_mag);
    const __m256 v_wself     = _mm256_set1_ps(1.0f - Clampf(S.lbm_inflow_blend, 0.0f, 1.0f));
    const __m256 v_tau_num   = _mm256_set1_ps(0.849f * S.R);
    const __m256 v_dt        = _mm256_set1_ps(dt);

    __m256 acc_T     = zero;
    __m256 acc_Q     = zero;
    __m256 acc_Ft    = zero;
    __m256 acc_Mflap = zero;
    __m256 acc_Mtors = zero;

    for (int half = 0; half < 16; half += 8) {
        const __m256 k_mask  = Mask8FromBits_AVX2((S.intact_mask[b] >> half) & 0xFFu);
        const __m256 r       = _mm256_load_ps(S.r + half);
        const __m256 dr      = _mm256_load_ps(S.dr + half);
        const __m256 chord   = _mm256_load_ps(S.chord + half);
        const __m256 theta0  = _mm256_load_ps(S.theta0 + half);
        const __m256 bend    = _mm256_load_ps(S.delta_theta_bend[b] + half);
        const __m256 psi_tor = _mm256_load_ps(S.psi_torsion + half);
        const __m256 v_ind   = _mm256_load_ps(S.v_ind[b] + half);
        const __m256 v_ind_t = _mm256_load_ps(S.v_ind_t[b] + half);
        const __m256 u_lbm_t = _mm256_load_ps(S.u_lbm_t[b] + half);
        const __m256 u_lbm_z = _mm256_load_ps(S.u_lbm_z[b] + half);

        const __m256 r_hinge   = _mm256_sub_ps(r, v_ebeta);
        const __m256 om_r      = _mm256_mul_ps(v_omega, r);
        const __m256 U_T       = _mm256_sub_ps(_mm256_sub_ps(_mm256_add_ps(om_r, v_vhub_t), u_lbm_t), v_ind_t);
        const __m256 v_ax_free = _mm256_sub_ps(_mm256_fmadd_ps(v_om_r_z, r, v_vhub_z), u_lbm_z);
        const __m256 U_P       = _mm256_fmadd_ps(r_hinge, v_beta_dot, _mm256_add_ps(v_ax_free, v_ind));

        const __m256 W2  = _mm256_fmadd_ps(U_T, U_T, _mm256_mul_ps(U_P, U_P));
        const __m256 W   = _mm256_sqrt_ps(_mm256_max_ps(W2, _mm256_set1_ps(1e-8f)));
        const __m256 phi = FastAtan2_AVX2(U_P, U_T);

        __m256 theta_eff = _mm256_fmadd_ps(v_twist, psi_tor, _mm256_add_ps(theta0, bend));
        theta_eff        = _mm256_sub_ps(theta_eff, v_kp_beta);

        __m256 alpha = _mm256_sub_ps(theta_eff, phi);
        alpha = _mm256_fnmadd_ps(
            _mm256_round_ps(_mm256_mul_ps(alpha, inv_2pi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
            two_pi, alpha);

        const __m256 Re = _mm256_mul_ps(v_rho_mu, _mm256_mul_ps(W, chord));

        __m256 CL, CD, CM;
        EvalAirfoilPolar360_AVX2(alpha, Re, S.polar, CL, CD, CM);

        const __m256 inv_W   = _mm256_div_ps(one, W);
        const __m256 sin_phi = _mm256_mul_ps(U_P, inv_W);
        const __m256 cos_phi = _mm256_mul_ps(U_T, inv_W);
        const __m256 abs_sin = _mm256_and_ps(sin_phi, abs_mask);

        const __m256 denom  = _mm256_fmadd_ps(r, abs_sin, _mm256_set1_ps(1e-4f));
        const __m256 f_tip  = _mm256_min_ps(_mm256_div_ps(_mm256_mul_ps(v_half_Nbt, _mm256_max_ps(_mm256_sub_ps(v_R, r), zero)), denom),
                                            _mm256_set1_ps(20.0f));
        const __m256 f_root = _mm256_min_ps(_mm256_div_ps(_mm256_mul_ps(v_half_Nb, _mm256_max_ps(_mm256_sub_ps(r, v_rhub), zero)), denom),
                                            _mm256_set1_ps(20.0f));
        const __m256 F_tip  = FastAcos01_AVX2(FastExp_AVX2(_mm256_sub_ps(zero, f_tip)));
        const __m256 F_root = FastAcos01_AVX2(FastExp_AVX2(_mm256_sub_ps(zero, f_root)));
        const __m256 F_loss  = _mm256_min_ps(one, _mm256_mul_ps(v_4pi2, _mm256_mul_ps(F_tip, F_root)));
        const __m256 one_m_F = _mm256_sub_ps(one, F_loss);
        const __m256 v_lbmb  = _mm256_sub_ps(one, v_wself);
        const __m256 F_blade = _mm256_fnmadd_ps(v_lbmb, one_m_F, one);
        const __m256 F_mom   = _mm256_max_ps(_mm256_fnmadd_ps(v_wself, one_m_F, one), _mm256_set1_ps(0.05f));

        const __m256 q_area = _mm256_mul_ps(v_half_rho, _mm256_mul_ps(W2, _mm256_mul_ps(chord, dr)));
        const __m256 dL     = _mm256_and_ps(k_mask, _mm256_mul_ps(q_area, _mm256_mul_ps(F_blade, CL)));
        const __m256 dD     = _mm256_and_ps(k_mask, _mm256_mul_ps(q_area, CD));

        const __m256 dT  = _mm256_fmsub_ps(dL, cos_phi, _mm256_mul_ps(dD, sin_phi));
        const __m256 dFt = _mm256_fmadd_ps(dL, sin_phi, _mm256_mul_ps(dD, cos_phi));
        const __m256 dQ  = _mm256_mul_ps(dFt, r);

        const __m256 prev_dL = _mm256_load_ps(S.prev_dL[b] + half);
        const __m256 dL_dt   = _mm256_mul_ps(_mm256_sub_ps(dL, prev_dL), v_inv_dt);
        _mm256_store_ps(S.prev_dL[b] + half, dL);
        _mm256_store_ps(S.dL_dt[b] + half, dL_dt);
        _mm256_store_ps(S.dT_station[b] + half, dT);
        _mm256_store_ps(S.dFt_station[b] + half, dFt);

        acc_T     = _mm256_add_ps(acc_T, dT);
        acc_Q     = _mm256_add_ps(acc_Q, dQ);
        acc_Ft    = _mm256_add_ps(acc_Ft, dFt);
        acc_Mflap = _mm256_fmadd_ps(r_hinge, dT, acc_Mflap);

        const __m256 pitch_mom = _mm256_fmadd_ps(q_area, _mm256_mul_ps(chord, CM), _mm256_mul_ps(v_eea, dT));
        acc_Mtors = _mm256_add_ps(acc_Mtors, _mm256_and_ps(k_mask, _mm256_mul_ps(psi_tor, pitch_mom)));

        // Dynamic inflow update
        const __m256 mom_den = _mm256_mul_ps(v_4pirho, _mm256_mul_ps(_mm256_mul_ps(r, dr), F_mom));
        const __m256 T_mom   = _mm256_div_ps(_mm256_mul_ps(v_nb, dT), mom_den);
        const __m256 Ft_mom  = _mm256_div_ps(_mm256_mul_ps(v_nb, dFt), mom_den);
        const __m256 v_tot_z = _mm256_add_ps(v_ax_free, v_ind);
        const __m256 u_flow  = _mm256_sqrt_ps(_mm256_fmadd_ps(v_tot_z, v_tot_z, v_edge2));
        const __m256 u_vrs   = _mm256_max_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), _mm256_sqrt_ps(_mm256_and_ps(T_mom, abs_mask))),
                                             _mm256_set1_ps(0.25f));
        const __m256 u_mass  = _mm256_max_ps(u_flow, u_vrs);

        const __m256 v_eq_ax  = _mm256_div_ps(T_mom, u_mass);
        const __m256 lim_t    = _mm256_mul_ps(_mm256_set1_ps(0.35f), _mm256_and_ps(om_r, abs_mask));
        const __m256 v_eq_t   = _mm256_min_ps(_mm256_max_ps(_mm256_div_ps(Ft_mom, u_mass), _mm256_sub_ps(zero, lim_t)), lim_t);
        const __m256 tau_in   = _mm256_div_ps(v_tau_num, _mm256_max_ps(u_mass, _mm256_set1_ps(1.5f)));
        const __m256 relax    = _mm256_min_ps(_mm256_div_ps(v_dt, _mm256_add_ps(tau_in, v_dt)), _mm256_set1_ps(0.35f));

        const __m256 v_ind_new   = _mm256_and_ps(k_mask, _mm256_fmadd_ps(relax, _mm256_fnmadd_ps(one, v_ind, _mm256_mul_ps(v_wself, v_eq_ax)), v_ind));
        const __m256 v_ind_t_new = _mm256_and_ps(k_mask, _mm256_fmadd_ps(relax, _mm256_fnmadd_ps(one, v_ind_t, _mm256_mul_ps(v_wself, v_eq_t)), v_ind_t));
        _mm256_store_ps(S.v_ind[b] + half, v_ind_new);
        _mm256_store_ps(S.v_ind_t[b] + half, v_ind_t_new);
    }

    out_thrust      = HorizontalSum_AVX2(acc_T);
    out_torque      = HorizontalSum_AVX2(acc_Q);
    out_hub_force_t = HorizontalSum_AVX2(acc_Ft);
    const float M_flap = HorizontalSum_AVX2(acc_Mflap);
    const float M_tors = HorizontalSum_AVX2(acc_Mtors);

    const float omega2  = omega_eff * omega_eff;
    const float Ib      = std::max(S.I_beta[b], 1e-9f);
    const float k_eff_b = S.K_beta + Ib * omega2 * (1.0f + S.eps_beta);
    S.beta_dot[b] = (S.beta_dot[b] + dt * (M_flap - k_eff_b * S.beta[b]) / Ib) / (1.0f + dt * S.C_beta / Ib);
    S.beta[b]     = Clampf(S.beta[b] + dt * S.beta_dot[b], -0.45f, 0.45f);

    const float It      = std::max(S.I_theta[b], 1e-11f);
    const float k_eff_t = S.K_theta + It * omega2;
    S.twist_dot[b] = (S.twist_dot[b] + dt * (M_tors - k_eff_t * S.twist[b]) / It) / (1.0f + dt * S.C_theta / It);
    S.twist[b]     = Clampf(S.twist[b] + dt * S.twist_dot[b], -0.35f, 0.35f);

    out_root_flap_moment = S.K_beta * S.beta[b] + S.C_beta * S.beta_dot[b] + S.e_beta * out_thrust;
}
#endif // __AVX2__ && __FMA__

// ============================================================================
// AVX-512 16-Wide Single-Pass BEMT Blade Step (Zen 5 Primary Path)
// ============================================================================
#if defined(__AVX512F__)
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
    float& out_root_flap_moment) noexcept
{
    const __mmask16 k_intact = _cvtu32_mask16(S.intact_mask[b]);
    const __m512i   abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512    zero     = _mm512_setzero_ps();
    const __m512    one      = _mm512_set1_ps(1.0f);

    const __m512 r       = _mm512_load_ps(S.r);
    const __m512 dr      = _mm512_load_ps(S.dr);
    const __m512 chord   = _mm512_load_ps(S.chord);
    const __m512 theta0  = _mm512_load_ps(S.theta0);
    const __m512 bend    = _mm512_load_ps(S.delta_theta_bend[b]);
    const __m512 psi_tor = _mm512_load_ps(S.psi_torsion);
    const __m512 v_ind   = _mm512_load_ps(S.v_ind[b]);
    const __m512 v_ind_t = _mm512_load_ps(S.v_ind_t[b]);
    const __m512 u_lbm_t = _mm512_load_ps(S.u_lbm_t[b]);
    const __m512 u_lbm_z = _mm512_load_ps(S.u_lbm_z[b]);

    const __m512 r_hinge   = _mm512_sub_ps(r, _mm512_set1_ps(S.e_beta));
    const __m512 om_r      = _mm512_mul_ps(_mm512_set1_ps(omega_eff), r);
    const __m512 U_T       = _mm512_sub_ps(_mm512_sub_ps(_mm512_add_ps(om_r, _mm512_set1_ps(v_hub_t)), u_lbm_t), v_ind_t);
    const __m512 v_ax_free = _mm512_sub_ps(_mm512_fmadd_ps(_mm512_set1_ps(omega_cross_r_z_per_m), r, _mm512_set1_ps(v_hub_z)), u_lbm_z);
    const __m512 U_P       = _mm512_fmadd_ps(r_hinge, _mm512_set1_ps(S.beta_dot[b]), _mm512_add_ps(v_ax_free, v_ind));

    const __m512 W2  = _mm512_fmadd_ps(U_T, U_T, _mm512_mul_ps(U_P, U_P));
    const __m512 W   = _mm512_sqrt_ps(_mm512_max_ps(W2, _mm512_set1_ps(1e-8f)));
    const __m512 phi = FastAtan2_AVX512(U_P, U_T);

    __m512 theta_eff = _mm512_fmadd_ps(_mm512_set1_ps(S.twist[b]), psi_tor, _mm512_add_ps(theta0, bend));
    theta_eff        = _mm512_sub_ps(theta_eff, _mm512_set1_ps(S.K_p_beta * S.beta[b]));

    const __m512 two_pi  = _mm512_set1_ps(kTwoPi);
    const __m512 inv_2pi = _mm512_set1_ps(kInvTwoPi);
    __m512 alpha = _mm512_sub_ps(theta_eff, phi);
    alpha = _mm512_fnmadd_ps(_mm512_roundscale_ps(_mm512_mul_ps(alpha, inv_2pi), _MM_FROUND_TO_NEAREST_INT), two_pi, alpha);

    const __m512 Re = _mm512_mul_ps(_mm512_set1_ps(rho_air / std::max(mu_air, 1e-9f)), _mm512_mul_ps(W, chord));

    __m512 CL, CD, CM;
    EvalAirfoilPolar360_AVX512(alpha, Re, S.polar, CL, CD, CM);

    const __m512 inv_W   = _mm512_div_ps(one, W);
    const __m512 sin_phi = _mm512_mul_ps(U_P, inv_W);
    const __m512 cos_phi = _mm512_mul_ps(U_T, inv_W);
    const __m512 abs_sin = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(sin_phi), abs_mask));

    const __m512 denom   = _mm512_fmadd_ps(r, abs_sin, _mm512_set1_ps(1e-4f));
    const __m512 half_Nb = _mm512_set1_ps(0.5f * static_cast<float>(S.num_blades));
    const __m512 half_Nt = _mm512_set1_ps(0.5f * static_cast<float>(S.num_blades) * S.tip_loss_duct_boost);
    const __m512 f_tip   = _mm512_min_ps(
        _mm512_div_ps(_mm512_mul_ps(half_Nt, _mm512_max_ps(_mm512_sub_ps(_mm512_set1_ps(S.R), r), zero)), denom),
        _mm512_set1_ps(20.0f));
    const __m512 f_root  = _mm512_min_ps(
        _mm512_div_ps(_mm512_mul_ps(half_Nb, _mm512_max_ps(_mm512_sub_ps(r, _mm512_set1_ps(S.r_hub)), zero)), denom),
        _mm512_set1_ps(20.0f));
    const __m512 F_tip   = FastAcos01_AVX512(FastExp_AVX512(_mm512_sub_ps(zero, f_tip)));
    const __m512 F_root  = FastAcos01_AVX512(FastExp_AVX512(_mm512_sub_ps(zero, f_root)));
    const __m512 F_loss  = _mm512_min_ps(one, _mm512_mul_ps(_mm512_set1_ps(kFourOverPiSq), _mm512_mul_ps(F_tip, F_root)));
    const __m512 w_self  = _mm512_set1_ps(1.0f - Clampf(S.lbm_inflow_blend, 0.0f, 1.0f));
    const __m512 one_m_F = _mm512_sub_ps(one, F_loss);
    const __m512 F_blade = _mm512_fnmadd_ps(_mm512_sub_ps(one, w_self), one_m_F, one);
    const __m512 F_mom   = _mm512_max_ps(_mm512_fnmadd_ps(w_self, one_m_F, one), _mm512_set1_ps(0.05f));

    const __m512 q_area = _mm512_mul_ps(_mm512_set1_ps(0.5f * rho_air), _mm512_mul_ps(W2, _mm512_mul_ps(chord, dr)));
    const __m512 dL     = _mm512_maskz_mul_ps(k_intact, q_area, _mm512_mul_ps(F_blade, CL));
    const __m512 dD     = _mm512_maskz_mul_ps(k_intact, q_area, CD);

    const __m512 dT  = _mm512_fmsub_ps(dL, cos_phi, _mm512_mul_ps(dD, sin_phi));
    const __m512 dFt = _mm512_fmadd_ps(dL, sin_phi, _mm512_mul_ps(dD, cos_phi));
    const __m512 dQ  = _mm512_mul_ps(dFt, r);

    const __m512 prev_dL = _mm512_load_ps(S.prev_dL[b]);
    const __m512 dL_dt   = _mm512_mul_ps(_mm512_sub_ps(dL, prev_dL), _mm512_set1_ps(1.0f / std::max(dt, 1e-9f)));
    _mm512_store_ps(S.prev_dL[b], dL);
    _mm512_store_ps(S.dL_dt[b], dL_dt);
    _mm512_store_ps(S.dT_station[b], dT);
    _mm512_store_ps(S.dFt_station[b], dFt);

    out_thrust      = _mm512_reduce_add_ps(dT);
    out_torque      = _mm512_reduce_add_ps(dQ);
    out_hub_force_t = _mm512_reduce_add_ps(dFt);

    const float M_flap     = _mm512_reduce_add_ps(_mm512_mul_ps(r_hinge, dT));
    const __m512 pitch_mom = _mm512_fmadd_ps(q_area, _mm512_mul_ps(chord, CM),
                                             _mm512_mul_ps(_mm512_set1_ps(S.e_ea), dT));
    const float M_tors     = _mm512_reduce_add_ps(_mm512_maskz_mul_ps(k_intact, psi_tor, pitch_mom));

    // Pitt-Peters dynamic inflow update (axial + swirl)
    const __m512 mom_den = _mm512_mul_ps(
        _mm512_set1_ps(4.0f * kPi * rho_air),
        _mm512_mul_ps(_mm512_mul_ps(r, dr), F_mom));
    const __m512 v_nb    = _mm512_set1_ps(static_cast<float>(S.num_blades));
    const __m512 T_mom   = _mm512_div_ps(_mm512_mul_ps(v_nb, dT), mom_den);
    const __m512 Ft_mom  = _mm512_div_ps(_mm512_mul_ps(v_nb, dFt), mom_den);
    const __m512 v_tot_z = _mm512_add_ps(v_ax_free, v_ind);
    const __m512 u_flow  = _mm512_sqrt_ps(_mm512_fmadd_ps(v_tot_z, v_tot_z, _mm512_set1_ps(v_edgewise_mag * v_edgewise_mag)));
    const __m512 abs_Tm  = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(T_mom), abs_mask));
    const __m512 u_vrs   = _mm512_max_ps(_mm512_mul_ps(_mm512_set1_ps(0.5f), _mm512_sqrt_ps(abs_Tm)), _mm512_set1_ps(0.25f));
    const __m512 u_mass  = _mm512_max_ps(u_flow, u_vrs);

    const __m512 v_eq_ax = _mm512_div_ps(T_mom, u_mass);
    const __m512 abs_omr = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(om_r), abs_mask));
    const __m512 lim_t   = _mm512_mul_ps(_mm512_set1_ps(0.35f), abs_omr);
    const __m512 v_eq_t  = _mm512_min_ps(_mm512_max_ps(_mm512_div_ps(Ft_mom, u_mass), _mm512_sub_ps(zero, lim_t)), lim_t);

    const __m512 v_dt    = _mm512_set1_ps(dt);
    const __m512 tau_in  = _mm512_div_ps(_mm512_set1_ps(0.849f * S.R), _mm512_max_ps(u_mass, _mm512_set1_ps(1.5f)));
    const __m512 relax   = _mm512_min_ps(_mm512_div_ps(v_dt, _mm512_add_ps(tau_in, v_dt)), _mm512_set1_ps(0.35f));

    const __m512 v_ind_new   = _mm512_maskz_fmadd_ps(k_intact, relax, _mm512_fmsub_ps(w_self, v_eq_ax, v_ind), v_ind);
    const __m512 v_ind_t_new = _mm512_maskz_fmadd_ps(k_intact, relax, _mm512_fmsub_ps(w_self, v_eq_t, v_ind_t), v_ind_t);
    _mm512_store_ps(S.v_ind[b], v_ind_new);
    _mm512_store_ps(S.v_ind_t[b], v_ind_t_new);

    // 2-mode semi-implicit symplectic Euler flapping & torsional twist ODEs
    const float omega2  = omega_eff * omega_eff;
    const float Ib      = std::max(S.I_beta[b], 1e-9f);
    const float k_eff_b = S.K_beta + Ib * omega2 * (1.0f + S.eps_beta);
    S.beta_dot[b] = (S.beta_dot[b] + dt * (M_flap - k_eff_b * S.beta[b]) / Ib) / (1.0f + dt * S.C_beta / Ib);
    S.beta[b]     = Clampf(S.beta[b] + dt * S.beta_dot[b], -0.45f, 0.45f);

    const float It      = std::max(S.I_theta[b], 1e-11f);
    const float k_eff_t = S.K_theta + It * omega2;
    S.twist_dot[b] = (S.twist_dot[b] + dt * (M_tors - k_eff_t * S.twist[b]) / It) / (1.0f + dt * S.C_theta / It);
    S.twist[b]     = Clampf(S.twist[b] + dt * S.twist_dot[b], -0.35f, 0.35f);

    out_root_flap_moment = S.K_beta * S.beta[b] + S.C_beta * S.beta_dot[b] + S.e_beta * out_thrust;
}
#endif // __AVX512F__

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
    float& out_root_flap_moment) noexcept
{
#if defined(__AVX512F__)
    StepBladeBEMT_AVX512(S, b, omega_eff, v_hub_t, v_hub_z, omega_cross_r_z_per_m,
                         v_edgewise_mag, rho_air, mu_air, dt,
                         out_thrust, out_torque, out_hub_force_t, out_root_flap_moment);
#elif defined(__AVX2__) && defined(__FMA__)
    StepBladeBEMT_AVX2(S, b, omega_eff, v_hub_t, v_hub_z, omega_cross_r_z_per_m,
                       v_edgewise_mag, rho_air, mu_air, dt,
                       out_thrust, out_torque, out_hub_force_t, out_root_flap_moment);
#else
    StepBladeBEMT_Scalar(S, b, omega_eff, v_hub_t, v_hub_z, omega_cross_r_z_per_m,
                         v_edgewise_mag, rho_air, mu_air, dt,
                         out_thrust, out_torque, out_hub_force_t, out_root_flap_moment);
#endif
}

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
    float dt) noexcept
{
    RotorStepOutput out{};
    const int nb       = std::clamp(S.num_blades, 1, kMaxBlades);
    const float s_dir  = (spin_dir >= 0) ? 1.0f : -1.0f;
    // omega_mag > 0 when spinning in design direction (normal thrust), < 0 in Turtle Mode
    const float omega_mag = omega_signed_rad_s * s_dir;
    const float omega_eff = omega_mag + s_dir * omega_body_rad_s.z;
    const float v_edge_mag = std::hypot(v_hub_body_mps.x, v_hub_body_mps.y);

    float total_T     = 0.0f;
    float total_Q     = 0.0f;
    fpv::Vec3f F_hub  = {0.0f, 0.0f, 0.0f};
    fpv::Vec3f M_hub  = {0.0f, 0.0f, 0.0f};
    float sum_beta    = 0.0f;
    float sum_twist   = 0.0f;
    float sum_vind    = 0.0f;
    int   intact_cnt  = 0;

    const float dpsi = kTwoPi / static_cast<float>(nb);
    for (int b = 0; b < nb; ++b) {
        const float psi_b = psi0_rad + static_cast<float>(b) * dpsi;
        const float cp    = std::cos(psi_b);
        const float sp    = std::sin(psi_b);

        // Leading-edge advancing unit vector e_adv = s_dir * (-sin(psi), cos(psi), 0)
        // Relative chordwise airflow direction e_t = -e_adv = s_dir * (sin(psi), -cos(psi), 0)
        const float e_adv_x = -s_dir * sp;
        const float e_adv_y =  s_dir * cp;

        const float v_hub_t = v_hub_body_mps.x * e_adv_x + v_hub_body_mps.y * e_adv_y;
        const float v_hub_z = v_hub_body_mps.z;
        const float om_cross_r_z = omega_body_rad_s.x * sp - omega_body_rad_s.y * cp;

        if (lbm_wake_body_vel_16 != nullptr) {
            for (int i = 0; i < kStations; ++i) {
                S.u_lbm_t[b][i] = lbm_wake_body_vel_16[i].x * e_adv_x + lbm_wake_body_vel_16[i].y * e_adv_y;
                S.u_lbm_z[b][i] = lbm_wake_body_vel_16[i].z;
            }
            S.u_lbm_dirty = true;
        } else if (S.u_lbm_dirty) {
            std::memset(S.u_lbm_t[b], 0, sizeof(float) * kStations);
            std::memset(S.u_lbm_z[b], 0, sizeof(float) * kStations);
        }

        float bT = 0.0f, bQ = 0.0f, bFt = 0.0f, bMflap = 0.0f;
        StepBladeBEMT(S, b, omega_eff, v_hub_t, v_hub_z, om_cross_r_z,
                      v_edge_mag, rho_air, mu_air, dt, bT, bQ, bFt, bMflap);

        total_T += bT;
        total_Q += bQ;

        // Blade drag pushes hub along e_t = -e_adv; thrust pushes along +Z
        F_hub.x += -bFt * e_adv_x;
        F_hub.y += -bFt * e_adv_y;
        F_hub.z += bT;

        // Flap root moment (r_vec x T*z_hat) = M_root * (sin(psi), -cos(psi), 0)
        M_hub.x +=  bMflap * sp;
        M_hub.y += -bMflap * cp;

        sum_beta  += S.beta[b];
        sum_twist += S.twist[b];
#if defined(__AVX512F__)
        sum_vind   += _mm512_reduce_add_ps(_mm512_load_ps(S.v_ind[b]));
        intact_cnt += __builtin_popcount(S.intact_mask[b]);
#else
        for (int i = 0; i < kStations; ++i) {
            if (((S.intact_mask[b] >> i) & 1u) != 0u) {
                sum_vind += S.v_ind[b][i];
                intact_cnt++;
            }
        }
#endif
    }

    // Reaction yaw torque opposes spin direction s_dir
    if (lbm_wake_body_vel_16 == nullptr) {
        S.u_lbm_dirty = false;
    }
    M_hub.z = -s_dir * total_Q;

    out.thrust_n           = total_T;
    out.torque_aero_nm     = total_Q;
    out.hub_force_body_n   = F_hub;
    out.hub_moment_body_nm = M_hub;
    out.mean_beta_rad      = sum_beta / static_cast<float>(nb);
    out.mean_twist_rad     = sum_twist / static_cast<float>(nb);
    out.mean_v_ind_mps     = (intact_cnt > 0) ? (sum_vind / static_cast<float>(intact_cnt)) : 0.0f;
    out.max_tip_mach       = (std::fabs(omega_eff) * S.R + v_edge_mag) / fpv::kSpeedOfSoundMps;
    return out;
}

SteadyBemtResult SolveSteadyRotorBEMT(
    const BladeSpanSoA& S_in,
    float rpm,
    float v_axial_mps,
    float rho_air,
    float mu_air,
    int max_iters) noexcept
{
    BladeSpanSoA S_copy = S_in;
    SteadyBemtResult res{};
    const float n_rev_s = rpm / 60.0f;
    const float omega   = n_rev_s * kTwoPi;
    const float D       = 2.0f * S_copy.R;
    const int   nb      = std::clamp(S_copy.num_blades, 1, kMaxBlades);

    // Ensure standalone BEMT inflow mode & zero initial flapping transients
    S_copy.lbm_inflow_blend = 0.0f;
    for (int b = 0; b < kMaxBlades; ++b) {
        S_copy.beta[b]      = 0.0f;
        S_copy.beta_dot[b]  = 0.0f;
        S_copy.twist[b]     = 0.0f;
        S_copy.twist_dot[b] = 0.0f;
        std::memset(S_copy.u_lbm_t[b], 0, sizeof(float) * kStations);
        std::memset(S_copy.u_lbm_z[b], 0, sizeof(float) * kStations);
    }

    // Seed reasonable initial induced velocity for fast monotonic convergence
    const float v_seed = std::max(0.15f * std::fabs(omega) * S_copy.R - 0.5f * v_axial_mps, 0.5f);
    for (int b = 0; b < nb; ++b) {
        for (int i = 0; i < kStations; ++i) {
            S_copy.v_ind[b][i]   = v_seed;
            S_copy.v_ind_t[b][i] = 0.0f;
        }
    }

    float bT = 0.0f, bQ = 0.0f, bFt = 0.0f, bMflap = 0.0f;
    float prev_T = -1e9f;
    // Use relaxation-sized pseudo-dt so inflow converges rapidly while blade ODEs stay stiffly damped
    const float pseudo_dt = 0.0005f;
    int iter = 0;
    for (; iter < max_iters; ++iter) {
        StepBladeBEMT(S_copy, 0, omega, 0.0f, v_axial_mps, 0.0f, 0.0f,
                      rho_air, mu_air, pseudo_dt, bT, bQ, bFt, bMflap);
        // Zero beta_dot/twist_dot to hold rigid wind-tunnel static equilibrium
        S_copy.beta_dot[0]  = 0.0f;
        S_copy.twist_dot[0] = 0.0f;
        if (iter > 8 && std::fabs(bT - prev_T) < 1e-6f * std::max(std::fabs(bT), 1e-3f)) {
            ++iter;
            break;
        }
        prev_T = bT;
    }

    const float total_T = bT * static_cast<float>(nb);
    const float total_Q = bQ * static_cast<float>(nb);
    const float power_w = total_Q * omega;

    const float n2 = n_rev_s * n_rev_s;
    const float n3 = n2 * n_rev_s;
    const float D4 = D * D * D * D;
    const float D5 = D4 * D;

    res.thrust_n        = total_T;
    res.torque_nm       = total_Q;
    res.power_w         = power_w;
    res.advance_ratio_J = (std::fabs(n_rev_s * D) > 1e-6f) ? (v_axial_mps / (n_rev_s * D)) : 0.0f;
    res.ct              = (rho_air * n2 * D4 > 1e-12f) ? (total_T / (rho_air * n2 * D4)) : 0.0f;
    res.cp              = (rho_air * n3 * D5 > 1e-12f) ? (power_w / (rho_air * n3 * D5)) : 0.0f;
    res.eta             = (std::fabs(res.cp) > 1e-9f) ? (res.advance_ratio_J * res.ct / res.cp) : 0.0f;
    res.iterations      = iter;

    float v_sum = 0.0f;
    for (int i = 0; i < kStations; ++i) v_sum += S_copy.v_ind[0][i];
    res.mean_v_ind_mps = v_sum / static_cast<float>(kStations);
    return res;
}

} // namespace fpv::aero
