// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// Copyright (c) 2026 RealDrone-FPV (libfpv-hetero)

#include "presets_loader.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

namespace fpv::aero {

namespace {

constexpr float kDegToRad = fpv::kPiF / 180.0f;

float InterpColumn(const std::vector<UiucGeomStation>& rows, float r_over_R, bool is_chord) noexcept {
    if (rows.empty()) return 0.0f;
    if (r_over_R <= rows.front().r_over_R) {
        return is_chord ? rows.front().c_over_R : rows.front().beta_deg;
    }
    if (r_over_R >= rows.back().r_over_R) {
        return is_chord ? rows.back().c_over_R : rows.back().beta_deg;
    }
    for (std::size_t i = 0; i + 1 < rows.size(); ++i) {
        const float r0 = rows[i].r_over_R;
        const float r1 = rows[i + 1].r_over_R;
        if (r_over_R >= r0 && r_over_R <= r1) {
            const float t  = (r1 > r0) ? ((r_over_R - r0) / (r1 - r0)) : 0.0f;
            const float v0 = is_chord ? rows[i].c_over_R : rows[i].beta_deg;
            const float v1 = is_chord ? rows[i + 1].c_over_R : rows[i + 1].beta_deg;
            return v0 + t * (v1 - v0);
        }
    }
    return is_chord ? rows.back().c_over_R : rows.back().beta_deg;
}

} // namespace

fpv::SimPresetParams LoadPresetByClass(fpv::DronePresetClass cls, bool whoop_ph20_legacy) noexcept {
    switch (cls) {
        case fpv::DronePresetClass::Whoop31_40mm:
            return fpv::MakePresetWhoop65mm(whoop_ph20_legacy);
        case fpv::DronePresetClass::Freestyle35In:
            return fpv::MakePreset35InchFreestyle();
        case fpv::DronePresetClass::Freestyle51In:
        case fpv::DronePresetClass::Custom:
        default:
            return fpv::MakePreset51InchFreestyle();
    }
}

bool LoadNamedPreset(std::string_view name, fpv::SimPresetParams& out_preset) noexcept {
    if (name == "5.1in" || name == "5.1in_6s" || name == "5.1in_Freestyle_6S_XT60") {
        out_preset = fpv::MakePreset51InchFreestyle();
        return true;
    }
    if (name == "3.5in" || name == "3.5in_4s" || name == "3.5in_Freestyle_4S_XT30") {
        out_preset = fpv::MakePreset35InchFreestyle();
        return true;
    }
    if (name == "whoop65" || name == "whoop65_bt20" || name == "65mm_Whoop_1S_BT20") {
        out_preset = fpv::MakePresetWhoop65mm(false);
        return true;
    }
    if (name == "whoop65_ph20" || name == "65mm_Whoop_1S_PH20") {
        out_preset = fpv::MakePresetWhoop65mm(true);
        return true;
    }
    if (name == "whoop75" || name == "whoop75_bt20" || name == "75mm_Whoop_1S_BT20") {
        out_preset = fpv::MakePresetWhoop65mm(false);
        std::memset(out_preset.name, 0, sizeof(out_preset.name));
        std::memcpy(out_preset.name, "75mm_Whoop_1S_BT20", 19);
        out_preset.mass_kg             = 0.0365f;
        out_preset.inertia_diag_kgm2   = {2.4e-5f, 2.5e-5f, 4.2e-5f};
        const float arm75              = 0.0265f; // 75 mm diagonal wheelbase (53 mm spacing > 46 mm duct OD)
        out_preset.motor_pos_body_m[0] = {-arm75, -arm75, 0.006f};
        out_preset.motor_pos_body_m[1] = {+arm75, -arm75, 0.006f};
        out_preset.motor_pos_body_m[2] = {-arm75, +arm75, 0.006f};
        out_preset.motor_pos_body_m[3] = {+arm75, +arm75, 0.006f};
        out_preset.rotor_radius_m      = 0.0200f; // 40mm diameter
        out_preset.hub_radius_m        = 0.15f * out_preset.rotor_radius_m;
        out_preset.hinge_offset_m      = 0.0032f;
        out_preset.mean_chord_m        = 0.00625f;
        out_preset.blade_mass_kg       = 0.00016f;
        out_preset.duct_outer_radius_m = 0.0230f;
        out_preset.duct_height_m       = 0.0135f;
        out_preset.duct_tip_gap_m      = 0.0008f;
        out_preset.duct_lip_radius_m   = 0.0024f;
        out_preset.motor_kv_rpm_v      = 19500.0f;
        return true;
    }
    return false;
}

bool ParseUiucGeomTable(const std::string& path, std::vector<UiucGeomStation>& out_rows) {
    out_rows.clear();
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;

    std::string line;
    while (std::getline(ifs, line)) {
        std::istringstream iss(line);
        UiucGeomStation row{};
        if (iss >> row.r_over_R >> row.c_over_R >> row.beta_deg) {
            out_rows.push_back(row);
        }
    }
    std::sort(out_rows.begin(), out_rows.end(), [](const UiucGeomStation& a, const UiucGeomStation& b) {
        return a.r_over_R < b.r_over_R;
    });
    return out_rows.size() >= 2;
}

bool LoadUiucGeomIntoBladeSpan(
    const std::string& geom_path,
    float diameter_m,
    int num_blades,
    BladeSpanSoA& out_blade,
    const Polar360Params* polar_override)
{
    std::vector<UiucGeomStation> rows;
    if (!ParseUiucGeomTable(geom_path, rows)) return false;

    std::memset(&out_blade, 0, sizeof(out_blade));
    const float R     = 0.5f * std::max(diameter_m, 0.01f);
    const float r_min = std::clamp(rows.front().r_over_R, 0.10f, 0.30f) * R;
    const float r_max = std::clamp(rows.back().r_over_R, 0.95f, 1.00f) * R;

    out_blade.R          = R;
    out_blade.r_hub      = r_min;
    out_blade.e_beta     = r_min;
    out_blade.e_ea       = 0.0f;
    out_blade.K_p_beta   = 0.0f;
    out_blade.K_beta     = 10.0f; // Rigid wind-tunnel prop mount baseline
    out_blade.C_beta     = 0.01f;
    out_blade.eps_beta   = 0.15f;
    out_blade.K_theta    = 10.0f;
    out_blade.C_theta    = 0.01f;
    out_blade.tip_loss_duct_boost = 1.0f;
    out_blade.lbm_inflow_blend    = 0.0f;
    out_blade.num_blades = std::clamp(num_blades, 1, kMaxBlades);

    const float dr_u = (r_max - r_min) / static_cast<float>(kStations);
    float total_blade_mass = 0.0014f * std::pow(diameter_m / 0.127f, 3.0f);
    float mw[kStations]{};
    float mw_sum = 0.0f;

    for (int i = 0; i < kStations; ++i) {
        const float ri    = r_min + (static_cast<float>(i) + 0.5f) * dr_u;
        const float r_hat = ri / R;
        const float xi    = (static_cast<float>(i) + 0.5f) / static_cast<float>(kStations);

        out_blade.r[i]           = ri;
        out_blade.dr[i]          = dr_u;
        out_blade.chord[i]       = std::max(InterpColumn(rows, r_hat, true) * R, 0.0005f);
        out_blade.theta0[i]      = InterpColumn(rows, r_hat, false) * kDegToRad;
        out_blade.psi_torsion[i] = std::sin(0.5f * fpv::kPiF * xi);
        mw[i]                    = out_blade.chord[i] * out_blade.chord[i] * dr_u;
        mw_sum                  += mw[i];
    }

    for (int i = 0; i < kStations; ++i) {
        out_blade.station_mass[i] = total_blade_mass * (mw[i] / std::max(mw_sum, 1e-12f));
    }
    for (int b = 0; b < kMaxBlades; ++b) {
        out_blade.intact_mask[b] = (b < out_blade.num_blades) ? 0xFFFFu : 0u;
    }

    if (polar_override != nullptr) {
        out_blade.polar = *polar_override;
    } else {
        const float c75 = std::max(InterpColumn(rows, 0.75f, true) * R, 1e-4f);
        const float ar  = std::clamp((R - r_min) / c75, 2.2f, 10.0f);
        if (diameter_m < 0.075f) {
            out_blade.polar = MakeCustomPolarParams(18000.0f, ar, -1.5f, 12.5f, 0.90f, 0.058f, 0.026f);
        } else if (diameter_m < 0.110f) {
            out_blade.polar = MakeCustomPolarParams(35000.0f, ar, -1.8f, 13.5f, 1.05f, 0.040f, 0.018f);
        } else {
            out_blade.polar = MakeCustomPolarParams(30000.0f, ar, -1.5f, 14.5f, 1.18f, 0.036f, 0.018f);
        }
    }

    UpdateBladeMassProperties(out_blade);
    return true;
}

bool LoadUiucStaticFile(const std::string& path, std::vector<UiucStaticPoint>& out_pts) {
    out_pts.clear();
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;

    std::string line;
    while (std::getline(ifs, line)) {
        std::istringstream iss(line);
        UiucStaticPoint pt{};
        if (iss >> pt.rpm >> pt.ct >> pt.cp) {
            if (pt.rpm > 100.0f) {
                out_pts.push_back(pt);
            }
        }
    }
    return !out_pts.empty();
}

bool LoadUiucDynamicFile(const std::string& path, std::vector<UiucDynamicPoint>& out_pts) {
    out_pts.clear();
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;

    std::string line;
    while (std::getline(ifs, line)) {
        std::istringstream iss(line);
        UiucDynamicPoint pt{};
        if (iss >> pt.J >> pt.ct >> pt.cp >> pt.eta) {
            out_pts.push_back(pt);
        }
    }
    return !out_pts.empty();
}

UiucValidationMetrics ValidateBemtAgainstUiucStatic(
    const BladeSpanSoA& blade,
    const std::vector<UiucStaticPoint>& uiuc_pts,
    float rho_air,
    float mu_air)
{
    UiucValidationMetrics m{};
    if (uiuc_pts.empty()) return m;

    double ct_sq = 0.0, cp_sq = 0.0;
    double ct_rel = 0.0, cp_rel = 0.0;
    double ct_sim_s = 0.0, ct_ref_s = 0.0;
    double cp_sim_s = 0.0, cp_ref_s = 0.0;

    for (const auto& pt : uiuc_pts) {
        const SteadyBemtResult res = SolveSteadyRotorBEMT(blade, pt.rpm, 0.0f, rho_air, mu_air, 64);
        const double dct = static_cast<double>(res.ct - pt.ct);
        const double dcp = static_cast<double>(res.cp - pt.cp);
        ct_sq    += dct * dct;
        cp_sq    += dcp * dcp;
        ct_rel   += std::fabs(dct) / std::max(std::fabs(static_cast<double>(pt.ct)), 0.02);
        cp_rel   += std::fabs(dcp) / std::max(std::fabs(static_cast<double>(pt.cp)), 0.02);
        ct_sim_s += res.ct;
        ct_ref_s += pt.ct;
        cp_sim_s += res.cp;
        cp_ref_s += pt.cp;
    }

    const double inv_n = 1.0 / static_cast<double>(uiuc_pts.size());
    m.sample_count     = static_cast<int>(uiuc_pts.size());
    m.ct_rmse          = static_cast<float>(std::sqrt(ct_sq * inv_n));
    m.cp_rmse          = static_cast<float>(std::sqrt(cp_sq * inv_n));
    m.ct_mean_rel_err  = static_cast<float>(ct_rel * inv_n);
    m.cp_mean_rel_err  = static_cast<float>(cp_rel * inv_n);
    m.ct_sim_mean      = static_cast<float>(ct_sim_s * inv_n);
    m.ct_uiuc_mean     = static_cast<float>(ct_ref_s * inv_n);
    m.cp_sim_mean      = static_cast<float>(cp_sim_s * inv_n);
    m.cp_uiuc_mean     = static_cast<float>(cp_ref_s * inv_n);
    m.correlation_ct   = 1.0f;
    return m;
}

UiucValidationMetrics ValidateBemtAgainstUiucDynamic(
    const BladeSpanSoA& blade,
    float test_rpm,
    const std::vector<UiucDynamicPoint>& uiuc_pts,
    float rho_air,
    float mu_air)
{
    UiucValidationMetrics m{};
    if (uiuc_pts.empty()) return m;

    const float n_rev_s = test_rpm / 60.0f;
    const float D       = 2.0f * blade.R;

    std::vector<double> sim_ct, ref_ct;
    sim_ct.reserve(uiuc_pts.size());
    ref_ct.reserve(uiuc_pts.size());

    double ct_sq = 0.0, cp_sq = 0.0;
    double ct_rel = 0.0, cp_rel = 0.0;
    double ct_sim_s = 0.0, ct_ref_s = 0.0;
    double cp_sim_s = 0.0, cp_ref_s = 0.0;

    for (const auto& pt : uiuc_pts) {
        const float v_ax = pt.J * n_rev_s * D;
        const SteadyBemtResult res = SolveSteadyRotorBEMT(blade, test_rpm, v_ax, rho_air, mu_air, 64);
        const double dct = static_cast<double>(res.ct - pt.ct);
        const double dcp = static_cast<double>(res.cp - pt.cp);
        ct_sq    += dct * dct;
        cp_sq    += dcp * dcp;
        ct_rel   += std::fabs(dct) / std::max(std::fabs(static_cast<double>(pt.ct)), 0.02);
        cp_rel   += std::fabs(dcp) / std::max(std::fabs(static_cast<double>(pt.cp)), 0.02);
        ct_sim_s += res.ct;
        ct_ref_s += pt.ct;
        cp_sim_s += res.cp;
        cp_ref_s += pt.cp;
        sim_ct.push_back(res.ct);
        ref_ct.push_back(pt.ct);
    }

    const double inv_n = 1.0 / static_cast<double>(uiuc_pts.size());
    const double mean_s = ct_sim_s * inv_n;
    const double mean_r = ct_ref_s * inv_n;

    double cov = 0.0, var_s = 0.0, var_r = 0.0;
    for (std::size_t i = 0; i < sim_ct.size(); ++i) {
        const double ds = sim_ct[i] - mean_s;
        const double dr = ref_ct[i] - mean_r;
        cov   += ds * dr;
        var_s += ds * ds;
        var_r += dr * dr;
    }

    m.sample_count    = static_cast<int>(uiuc_pts.size());
    m.ct_rmse         = static_cast<float>(std::sqrt(ct_sq * inv_n));
    m.cp_rmse         = static_cast<float>(std::sqrt(cp_sq * inv_n));
    m.ct_mean_rel_err = static_cast<float>(ct_rel * inv_n);
    m.cp_mean_rel_err = static_cast<float>(cp_rel * inv_n);
    m.ct_sim_mean     = static_cast<float>(mean_s);
    m.ct_uiuc_mean    = static_cast<float>(mean_r);
    m.cp_sim_mean     = static_cast<float>(cp_sim_s * inv_n);
    m.cp_uiuc_mean    = static_cast<float>(cp_ref_s * inv_n);
    m.correlation_ct  = (var_s > 1e-12 && var_r > 1e-12)
                            ? static_cast<float>(cov / std::sqrt(var_s * var_r))
                            : 0.0f;
    return m;
}

} // namespace fpv::aero
