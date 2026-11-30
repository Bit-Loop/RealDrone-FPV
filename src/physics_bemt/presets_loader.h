// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// Copyright (c) 2026 RealDrone-FPV (libfpv-hetero)
//
// Preset Geometry / Battery / Motor Loader & UIUC Wind-Tunnel PropDB Validation Helper.

#pragma once

#include "bemt_solver.h"
#include "libfpv_hetero/types.h"

#include <string>
#include <string_view>
#include <vector>

namespace fpv::aero {

struct UiucGeomStation {
    float r_over_R;
    float c_over_R;
    float beta_deg;
};

struct UiucStaticPoint {
    float rpm;
    float ct;
    float cp;
};

struct UiucDynamicPoint {
    float J;
    float ct;
    float cp;
    float eta;
};

struct UiucValidationMetrics {
    int   sample_count      = 0;
    float ct_rmse           = 0.0f;
    float cp_rmse           = 0.0f;
    float ct_mean_rel_err   = 0.0f; // Mean |CT_sim - CT_uiuc| / max(|CT_uiuc|, 0.02)
    float cp_mean_rel_err   = 0.0f;
    float ct_sim_mean       = 0.0f;
    float ct_uiuc_mean      = 0.0f;
    float cp_sim_mean       = 0.0f;
    float cp_uiuc_mean      = 0.0f;
    float correlation_ct    = 0.0f; // Pearson r across J sweep
};

// Load canonical preset by name:
//   "5.1in", "5.1in_6s", "3.5in", "3.5in_4s", "whoop65_bt20", "whoop65_ph20", "whoop75_bt20"
bool LoadNamedPreset(std::string_view name, fpv::SimPresetParams& out_preset) noexcept;

// Load canonical preset by DronePresetClass + optional legacy PH2.0 toggle for whoops
fpv::SimPresetParams LoadPresetByClass(fpv::DronePresetClass cls, bool whoop_ph20_legacy = false) noexcept;

// Parse raw UIUC PropDB *_geom.txt file (columns: r/R, c/R, beta[deg])
bool ParseUiucGeomTable(const std::string& path, std::vector<UiucGeomStation>& out_rows);

// Load a UIUC PropDB *_geom.txt directly into a 16-station BladeSpanSoA for BEMT evaluation
bool LoadUiucGeomIntoBladeSpan(
    const std::string& geom_path,
    float diameter_m,
    int num_blades,
    BladeSpanSoA& out_blade,
    const Polar360Params* polar_override = nullptr);

// Parse UIUC *_static_*.txt (RPM, CT, CP)
bool LoadUiucStaticFile(const std::string& path, std::vector<UiucStaticPoint>& out_pts);

// Parse UIUC wind-tunnel advance-ratio sweep *.txt (J, CT, CP, eta)
bool LoadUiucDynamicFile(const std::string& path, std::vector<UiucDynamicPoint>& out_pts);

// Compare steady-state BEMT predictions against measured UIUC static CT/CP data
UiucValidationMetrics ValidateBemtAgainstUiucStatic(
    const BladeSpanSoA& blade,
    const std::vector<UiucStaticPoint>& uiuc_pts,
    float rho_air = fpv::kAirDensitySeaLevel,
    float mu_air  = fpv::kAirDynViscosity);

// Compare steady-state BEMT predictions against measured UIUC wind-tunnel advance-ratio sweep
UiucValidationMetrics ValidateBemtAgainstUiucDynamic(
    const BladeSpanSoA& blade,
    float test_rpm,
    const std::vector<UiucDynamicPoint>& uiuc_pts,
    float rho_air = fpv::kAirDensitySeaLevel,
    float mu_air  = fpv::kAirDynViscosity);

} // namespace fpv::aero
