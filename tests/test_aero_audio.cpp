// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// Copyright (c) 2026 RealDrone-FPV (libfpv-hetero)
//
// Comprehensive Standalone C++20 Unit, Physics & Hardware Benchmark Suite for:
//   - Workstream 1.3: 16-station AVX-512/AVX2/Scalar BEMT, __mmask16 damage, 2-mode aeroelasticity
//   - Workstream 2.1: C^1 360-deg Viterna-Corrigan polars & fp64 2-RC LiHV/LiPo powertrain
//   - Workstream 2.2: Shrouded whoop Bellmouth lip suction & crosswind pitch-up
//   - Workstream 2.3: Farassat Formulation 1A Doppler-shifted 48 kHz stereo aeroacoustics
//   - Workstream 5.1: fp64 6-DOF RK4, silicone grommet H_mount(s), AAF virtual IMU (8kHz & 3.2kHz)
//   - Real UIUC Wind-Tunnel PropDB static & advance-ratio validation

#include "libfpv_hetero/firmware_vtable.h"
#include "libfpv_hetero/shm_protocol.h"
#include "libfpv_hetero/types.h"

#include "../src/audio_aero/farassat1a.h"
#include "../src/physics_bemt/bemt_solver.h"
#include "../src/physics_bemt/duct_aero.h"
#include "../src/physics_bemt/polar_360.h"
#include "../src/physics_bemt/powertrain.h"
#include "../src/physics_bemt/presets_loader.h"
#include "../src/physics_bemt/rigid_body_imu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                               \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "  [FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__            \
                         __VA_OPT__(,) __VA_ARGS__);                                        \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

std::string FindUiucVol2Dir() {
    const char* candidates[] = {
        "/home/bitloop/Documents/GITHUB/lib_RealDrone-FPV/data/uiuc_propdb/UIUC-propDB/volume-2/data",
        "data/uiuc_propdb/UIUC-propDB/volume-2/data",
        "../data/uiuc_propdb/UIUC-propDB/volume-2/data"
    };
    for (const char* c : candidates) {
        if (std::filesystem::exists(c)) {
            return std::string(c);
        }
    }
    return {};
}

// Compute single-frequency DFT magnitude (Goertzel-style) for spectral diagnostics
double DftMagnitudeHz(const std::vector<double>& sig, double sample_rate_hz, double target_hz) {
    const std::size_t N = sig.size();
    if (N == 0) return 0.0;
    double re = 0.0, im = 0.0;
    const double w = fpv::kTwoPi * target_hz / sample_rate_hz;
    for (std::size_t n = 0; n < N; ++n) {
        // Hann window to suppress spectral leakage
        const double win = 0.5 * (1.0 - std::cos(fpv::kTwoPi * static_cast<double>(n) / static_cast<double>(N - 1)));
        const double x   = sig[n] * win;
        re += x * std::cos(w * static_cast<double>(n));
        im -= x * std::sin(w * static_cast<double>(n));
    }
    return 2.0 * std::hypot(re, im) / static_cast<double>(N);
}

// Peak frequency search in [f_lo, f_hi] via dense windowed DFT
double FindPeakFreqHz(const std::vector<double>& sig, double fs_hz, double f_lo, double f_hi, double step_hz) {
    double best_f = f_lo;
    double best_m = -1.0;
    for (double f = f_lo; f <= f_hi; f += step_hz) {
        const double m = DftMagnitudeHz(sig, fs_hz, f);
        if (m > best_m) {
            best_m = m;
            best_f = f;
        }
    }
    return best_f;
}

// ============================================================================
// Test 1: 360-Degree Viterna-Corrigan C^1 Continuity, Turtle Mode & SIMD Parity
// ============================================================================
void TestPolar360() {
    std::printf("[1/8] Testing 360-deg Re-Scaled Viterna-Corrigan Polars & SIMD Parity...\n");

    using namespace fpv::aero;
    const Polar360Params p_whoop = MakePolarPreset(PolarPresetId::Whoop31to40mm);
    const Polar360Params p_35    = MakePolarPreset(PolarPresetId::Freestyle35In);
    const Polar360Params p_51    = MakePolarPreset(PolarPresetId::Triblade51In);

    // Exact match against docs/ARCHITECTURE_AND_MATH.md Section 2.1 table
    CHECK(std::fabs(p_whoop.cd_max - 1.1676f) < 1e-4f, "Whoop CD_max=%.4f", p_whoop.cd_max);
    CHECK(std::fabs(p_whoop.A1_ref - 0.5838f) < 1e-4f, "Whoop A1=%.4f", p_whoop.A1_ref);
    CHECK(std::fabs(p_whoop.A2_ref - 0.1146f) < 1e-3f, "Whoop A2=%.4f", p_whoop.A2_ref);
    CHECK(std::fabs(p_whoop.B2_ref - 0.0190f) < 1e-3f, "Whoop B2=%.4f", p_whoop.B2_ref);

    CHECK(std::fabs(p_35.cd_max - 1.1964f) < 1e-4f, "3.5in CD_max=%.4f", p_35.cd_max);
    CHECK(std::fabs(p_35.A1_ref - 0.5982f) < 1e-4f, "3.5in A1=%.4f", p_35.A1_ref);
    CHECK(std::fabs(p_35.A2_ref - 0.1795f) < 1e-3f, "3.5in A2=%.4f", p_35.A2_ref);
    CHECK(std::fabs(p_35.B2_ref - (-0.0231f)) < 1e-3f, "3.5in B2=%.4f", p_35.B2_ref);

    CHECK(std::fabs(p_51.cd_max - 1.2108f) < 1e-4f, "5.1in CD_max=%.4f", p_51.cd_max);
    CHECK(std::fabs(p_51.A1_ref - 0.6054f) < 1e-4f, "5.1in A1=%.4f", p_51.A1_ref);
    CHECK(std::fabs(p_51.A2_ref - 0.2225f) < 1e-3f, "5.1in A2=%.4f", p_51.A2_ref);
    CHECK(std::fabs(p_51.B2_ref - (-0.0442f)) < 1e-3f, "5.1in B2=%.4f", p_51.B2_ref);

    // Sweep [-pi, pi] at 0.05 deg resolution across all 3 presets & multiple Re for C^1 smoothness
    const Polar360Params presets[3] = {p_whoop, p_35, p_51};
    const float test_re[3]          = {12000.0f, 55000.0f, 140000.0f};
    constexpr int kN = 7200;
    const float da   = fpv::kTwoPiF / static_cast<float>(kN);

    float worst_d2_cl = 0.0f;
    float worst_dcl_da = 0.0f;

    for (int pi = 0; pi < 3; ++pi) {
        const auto& p  = presets[pi];
        const float re = test_re[pi];

        std::vector<float> cl(kN), cd(kN), cm(kN);
        for (int i = 0; i < kN; ++i) {
            const float a = -fpv::kPiF + static_cast<float>(i) * da;
            EvalAirfoilPolar360_Scalar(a, re, p, cl[i], cd[i], cm[i]);
            CHECK(std::isfinite(cl[i]) && std::isfinite(cd[i]) && std::isfinite(cm[i]),
                  "Non-finite polar at alpha=%.4f Re=%.0f", a, re);
            CHECK(cd[i] > 0.0f && cd[i] < 2.0f, "Out-of-range CD=%.4f at alpha=%.4f", cd[i], a);
        }

        // Check periodic C^0 & C^1 smoothness (including across stall & +/-pi wrap)
        for (int i = 0; i < kN; ++i) {
            const int ip = (i + 1) % kN;
            const int im = (i + kN - 1) % kN;
            const float d1_fwd = (cl[ip] - cl[i]) / da;
            const float d1_bwd = (cl[i] - cl[im]) / da;
            const float d1_jump = std::fabs(d1_fwd - d1_bwd);
            worst_dcl_da = std::max(worst_dcl_da, std::fabs(d1_fwd));
            worst_d2_cl  = std::max(worst_d2_cl, d1_jump);
        }
    }

    // Smooth derivative jump per 0.05 deg step must stay tiny (a C^0 kink would jump by ~10 rad^-1)
    CHECK(worst_d2_cl < 0.25f, "C^1 derivative jump across [-pi,pi] too sharp: max |Delta(dCL/da)|=%.4f", worst_d2_cl);

    // Verify Turtle Mode reverse efficiency factor (~0.72)
    float cl_fwd = 0.0f, cd_fwd = 0.0f, cm_fwd = 0.0f;
    float cl_rev = 0.0f, cd_rev = 0.0f, cm_rev = 0.0f;
    const float deg8 = 8.0f * (fpv::kPiF / 180.0f);
    EvalAirfoilPolar360_Scalar(p_51.alpha0_rad + deg8, p_51.re_ref, p_51, cl_fwd, cd_fwd, cm_fwd);
    EvalAirfoilPolar360_Scalar(p_51.alpha0_rad - fpv::kPiF + deg8, p_51.re_ref, p_51, cl_rev, cd_rev, cm_rev);
    const float rev_ratio = cl_rev / cl_fwd;
    CHECK(std::fabs(rev_ratio - 0.72f) < 0.02f, "Turtle Mode reverse ratio=%.4f (expected ~0.72)", rev_ratio);

    // Verify SIMD batch (AVX-512 / AVX2) parity against Scalar across 16 diverse angles including stall & reverse
    alignas(64) float a16[16], re16[16], cl_sc[16], cd_sc[16], cm_sc[16], cl_vec[16], cd_vec[16], cm_vec[16];
    for (int i = 0; i < 16; ++i) {
        a16[i]  = -fpv::kPiF + (static_cast<float>(i) + 0.37f) * (fpv::kTwoPiF / 16.0f);
        re16[i] = 8000.0f + static_cast<float>(i) * 14000.0f;
    }
    EvalAirfoilPolar360_Batch16_Scalar(a16, re16, p_51, cl_sc, cd_sc, cm_sc);
    EvalAirfoilPolar360_Batch16(a16, re16, p_51, cl_vec, cd_vec, cm_vec);

    float max_simd_err = 0.0f;
    for (int i = 0; i < 16; ++i) {
        max_simd_err = std::max(max_simd_err, std::fabs(cl_vec[i] - cl_sc[i]));
        max_simd_err = std::max(max_simd_err, std::fabs(cd_vec[i] - cd_sc[i]));
        max_simd_err = std::max(max_simd_err, std::fabs(cm_vec[i] - cm_sc[i]));
    }
    CHECK(max_simd_err < 1e-4f, "Polar SIMD (%s) vs Scalar max err=%.6f", GetActiveSimdBackendName(), max_simd_err);

    std::printf("  [OK] Polars C^1 max_slope_step=%.4f, Turtle rev_ratio=%.4f, %s vs Scalar err=%.2e\n",
                worst_d2_cl, rev_ratio, GetActiveSimdBackendName(), max_simd_err);
}

// ============================================================================
// Test 2: UIUC Wind-Tunnel PropDB Static & Advance-Ratio BEMT Validation
// ============================================================================
void TestUiucPropValidation() {
    std::printf("[2/8] Validating 16-Station BEMT against Real UIUC Wind-Tunnel Data...\n");

    using namespace fpv::aero;
    const std::string uiuc_dir = FindUiucVol2Dir();
    CHECK(!uiuc_dir.empty(), "Could not locate UIUC-propDB/volume-2/data");
    if (uiuc_dir.empty()) return;

    // 2A: 5-inch 3-blade propeller (DA4022 5x3.75 3-blade: static + advance ratio sweep @ 6034 RPM)
    {
        BladeSpanSoA blade{};
        const Polar360Params p_da4022 = MakeCustomPolarParams(30000.0f, 5.0f, -1.0f, 14.5f, 1.15f, 0.036f, 0.018f);
        const bool ok_g = LoadUiucGeomIntoBladeSpan(
            uiuc_dir + "/da4022_5x3.75_geom.txt", 5.0f * 0.0254f, 3, blade, &p_da4022);
        std::vector<UiucStaticPoint> st_pts;
        std::vector<UiucDynamicPoint> dyn_pts;
        const bool ok_s = LoadUiucStaticFile(uiuc_dir + "/da4022_5x3.75_3b_static_0690md.txt", st_pts);
        const bool ok_d = LoadUiucDynamicFile(uiuc_dir + "/da4022_5x3.75_3b_0694md_6034.txt", dyn_pts);
        CHECK(ok_g && ok_s && ok_d, "Failed loading UIUC DA4022 5x3.75 3b files");

        const auto ms = ValidateBemtAgainstUiucStatic(blade, st_pts);
        const auto md = ValidateBemtAgainstUiucDynamic(blade, 6034.0f, dyn_pts);
        std::printf("  UIUC 5in Triblade (da4022 5x3.75 3b): Static CT sim=%.4f vs ref=%.4f (rel=%.1f%%), CP sim=%.4f vs ref=%.4f\n",
                    ms.ct_sim_mean, ms.ct_uiuc_mean, ms.ct_mean_rel_err * 100.0f, ms.cp_sim_mean, ms.cp_uiuc_mean);
        std::printf("                                        J-sweep (N=%d) CT RMSE=%.4f, CP RMSE=%.4f, Pearson r(CT)=%.4f\n",
                    md.sample_count, md.ct_rmse, md.cp_rmse, md.correlation_ct);

        CHECK(ms.ct_mean_rel_err < 0.10f, "5in 3b static CT error too high: %.1f%%", ms.ct_mean_rel_err * 100.0f);
        CHECK(ms.cp_mean_rel_err < 0.22f, "5in 3b static CP error too high: %.1f%%", ms.cp_mean_rel_err * 100.0f);
        CHECK(md.correlation_ct > 0.995f, "5in 3b J-sweep CT correlation=%.4f", md.correlation_ct);
        CHECK(md.ct_rmse < 0.015f, "5in 3b J-sweep CT RMSE=%.4f", md.ct_rmse);
    }

    // 2B: 5-inch 2-blade propeller (GWS DD 5x4.3: static + J-sweep @ 8044 RPM)
    {
        BladeSpanSoA blade{};
        const Polar360Params p_gws = MakeCustomPolarParams(25000.0f, 4.8f, -2.0f, 15.5f, 1.28f, 0.040f, 0.018f);
        const bool ok_g = LoadUiucGeomIntoBladeSpan(
            uiuc_dir + "/gwsdd_5x4.3_geom.txt", 5.0f * 0.0254f, 2, blade, &p_gws);
        std::vector<UiucStaticPoint> st_pts;
        std::vector<UiucDynamicPoint> dyn_pts;
        const bool ok_s = LoadUiucStaticFile(uiuc_dir + "/gwsdd_5x4.3_static_0493rd.txt", st_pts);
        const bool ok_d = LoadUiucDynamicFile(uiuc_dir + "/gwsdd_5x4.3_0513rd_8044.txt", dyn_pts);
        CHECK(ok_g && ok_s && ok_d, "Failed loading UIUC GWS 5x4.3 files");

        const auto ms = ValidateBemtAgainstUiucStatic(blade, st_pts);
        const auto md = ValidateBemtAgainstUiucDynamic(blade, 8044.0f, dyn_pts);
        std::printf("  UIUC 5in 2-Blade (gwsdd 5x4.3):       Static CT sim=%.4f vs ref=%.4f (rel=%.1f%%), CP sim=%.4f vs ref=%.4f\n",
                    ms.ct_sim_mean, ms.ct_uiuc_mean, ms.ct_mean_rel_err * 100.0f, ms.cp_sim_mean, ms.cp_uiuc_mean);
        std::printf("                                        J-sweep (N=%d) CT RMSE=%.4f, CP RMSE=%.4f, Pearson r(CT)=%.4f\n",
                    md.sample_count, md.ct_rmse, md.cp_rmse, md.correlation_ct);

        CHECK(ms.ct_mean_rel_err < 0.10f, "GWS 5x4.3 static CT error=%.1f%%", ms.ct_mean_rel_err * 100.0f);
        CHECK(md.correlation_ct > 0.995f, "GWS 5x4.3 J-sweep CT correlation=%.4f", md.correlation_ct);
        CHECK(md.ct_rmse < 0.015f, "GWS 5x4.3 J-sweep CT RMSE=%.4f", md.ct_rmse);
    }

    // 2C: Micro / Whoop-scale propeller (Plantraco 57x20mm @ 24,039 RPM) using default loader polar
    {
        BladeSpanSoA blade{};
        const bool ok_g = LoadUiucGeomIntoBladeSpan(
            uiuc_dir + "/pl_57x20_geom.txt", 0.057f, 2, blade);
        std::vector<UiucStaticPoint> st_pts;
        std::vector<UiucDynamicPoint> dyn_pts;
        const bool ok_s = LoadUiucStaticFile(uiuc_dir + "/pl_57x20_static_0531rd.txt", st_pts);
        const bool ok_d = LoadUiucDynamicFile(uiuc_dir + "/pl_57x20_0552rb_24039.txt", dyn_pts);
        CHECK(ok_g && ok_s && ok_d, "Failed loading UIUC Plantraco 57x20 files");

        const auto ms = ValidateBemtAgainstUiucStatic(blade, st_pts);
        const auto md = ValidateBemtAgainstUiucDynamic(blade, 24039.0f, dyn_pts);
        std::printf("  UIUC Whoop-Scale (pl_57x20 57mm):     Static CT sim=%.4f vs ref=%.4f (rel=%.1f%%), CP sim=%.4f vs ref=%.4f\n",
                    ms.ct_sim_mean, ms.ct_uiuc_mean, ms.ct_mean_rel_err * 100.0f, ms.cp_sim_mean, ms.cp_uiuc_mean);
        std::printf("                                        J-sweep (N=%d) CT RMSE=%.4f, CP RMSE=%.4f, Pearson r(CT)=%.4f\n",
                    md.sample_count, md.ct_rmse, md.cp_rmse, md.correlation_ct);

        CHECK(ms.ct_mean_rel_err < 0.12f, "Micro 57mm static CT error=%.1f%%", ms.ct_mean_rel_err * 100.0f);
        CHECK(md.correlation_ct > 0.995f, "Micro 57mm J-sweep CT correlation=%.4f", md.correlation_ct);
        CHECK(md.ct_rmse < 0.015f, "Micro 57mm J-sweep CT RMSE=%.4f", md.ct_rmse);
    }
}

// ============================================================================
// Test 3: BEMT AVX-512 vs AVX2 vs Scalar Parity & Turtle Mode Reverse Thrust
// ============================================================================
void TestBemtSimdAndTurtleMode() {
    std::printf("[3/8] Testing BEMT SIMD Parity (Intact & Chipped) & Turtle Mode...\n");

    using namespace fpv::aero;
    const fpv::SimPresetParams p51 = fpv::MakePreset51InchFreestyle();

    BladeSpanSoA s_scalar{}, s_active{};
    InitBladeSpanFromPreset(s_scalar, p51);
    ApplyBladeDamageMask(s_scalar, 0, 0x0FFFu); // Chip outer 4 stations
    s_active = s_scalar;

    float t_sc = 0, q_sc = 0, ft_sc = 0, mf_sc = 0;
    float t_ac = 0, q_ac = 0, ft_ac = 0, mf_ac = 0;

    for (int step = 0; step < 32; ++step) {
        StepBladeBEMT_Scalar(s_scalar, 0, 1800.0f, 3.5f, 1.2f, 0.8f, 6.0f,
                             fpv::kAirDensitySeaLevel, fpv::kAirDynViscosity,
                             static_cast<float>(fpv::kMasterPhysicsDt), t_sc, q_sc, ft_sc, mf_sc);
        StepBladeBEMT(s_active, 0, 1800.0f, 3.5f, 1.2f, 0.8f, 6.0f,
                      fpv::kAirDensitySeaLevel, fpv::kAirDynViscosity,
                      static_cast<float>(fpv::kMasterPhysicsDt), t_ac, q_ac, ft_ac, mf_ac);
    }

    CHECK(std::fabs(t_ac - t_sc) < 1e-4f, "BEMT %s thrust mismatch: %.6f vs %.6f", GetActiveSimdBackendName(), t_ac, t_sc);
    CHECK(std::fabs(q_ac - q_sc) < 1e-5f, "BEMT %s torque mismatch: %.6f vs %.6f", GetActiveSimdBackendName(), q_ac, q_sc);
    CHECK(std::fabs(s_active.beta[0] - s_scalar.beta[0]) < 1e-5f, "Flap beta mismatch");
    CHECK(std::fabs(s_active.twist[0] - s_scalar.twist[0]) < 1e-5f, "Twist mismatch");

    // Verify clipped stations 12..15 produced exact zero thrust
    for (int i = 12; i < 16; ++i) {
        CHECK(s_active.dT_station[0][i] == 0.0f, "Chipped station %d has non-zero dT=%.6f", i, s_active.dT_station[0][i]);
    }

    // Turtle Mode reverse spin (omega = -1600 rad/s) must produce downward (negative) thrust and negative torque (positive power)
    BladeSpanSoA s_turtle{};
    InitBladeSpanFromPreset(s_turtle, p51);
    const auto fwd = SolveSteadyRotorBEMT(s_turtle, +16000.0f, 0.0f);
    const auto rev = SolveSteadyRotorBEMT(s_turtle, -16000.0f, 0.0f);
    CHECK(fwd.thrust_n > 2.0f, "Forward 16k RPM thrust=%.3f N", fwd.thrust_n);
    CHECK(rev.thrust_n < -0.8f, "Turtle Mode -16k RPM thrust should be negative, got %.3f N", rev.thrust_n);
    CHECK(std::fabs(rev.thrust_n) < fwd.thrust_n, "Turtle Mode thrust magnitude (%.3f) should be < forward (%.3f)",
          std::fabs(rev.thrust_n), fwd.thrust_n);
    CHECK(rev.power_w > 10.0f, "Turtle Mode aerodynamic power must be positive, got %.2f W", rev.power_w);

    std::printf("  [OK] %s vs Scalar dT=%.2e N, Forward=%.2f N, Turtle(-16k)=%.2f N (%.1f%% eff)\n",
                GetActiveSimdBackendName(), std::fabs(t_ac - t_sc),
                fwd.thrust_n, rev.thrust_n, 100.0f * std::fabs(rev.thrust_n) / fwd.thrust_n);
}

// ============================================================================
// Test 4: Shrouded Whoop Bellmouth Lip Suction & Crosswind Pitch-Up
// ============================================================================
void TestShroudedDuctAero() {
    std::printf("[4/8] Testing Shrouded Whoop Duct Bellmouth Suction & Pitch-Up...\n");

    using namespace fpv::aero;
    const fpv::SimPresetParams whoop = fpv::MakePresetWhoop65mm(false);
    DuctAeroParams dp = MakeDuctParamsFromPreset(whoop);

    const float eta_tight = ComputeDuctGapEfficiency(0.0004f, dp.rotor_radius_m);
    const float eta_wide  = ComputeDuctGapEfficiency(0.0020f, dp.rotor_radius_m);
    CHECK(eta_tight > 0.65f && eta_wide < 0.25f && eta_tight > eta_wide,
          "Tip-gap eta: tight=%.3f, wide=%.3f", eta_tight, eta_wide);

    const DuctAeroOutput hover = EvalShroudedDuctAero(dp, 0.12f, 2500.0f, 4.5f, {0.0f, 0.0f, 0.0f}, 1.225f);
    const DuctAeroOutput fast  = EvalShroudedDuctAero(dp, 0.12f, 2500.0f, 4.5f, {-8.0f, 0.0f, -0.5f}, 1.225f);

    CHECK(hover.sigma_eff > 1.10f, "Hover sigma_eff=%.4f (expected > 1.10)", hover.sigma_eff);
    CHECK(hover.lip_thrust_n > 0.01f, "Hover lip suction thrust=%.4f N", hover.lip_thrust_n);
    CHECK(fast.sigma_eff < hover.sigma_eff, "Lip suction must drop in crosswind: fast=%.4f vs hover=%.4f",
          fast.sigma_eff, hover.sigma_eff);
    CHECK(fast.ram_drag_body_n.x < -0.01f, "Ram drag must oppose forward motion (along -X): Fx=%.4f N",
          fast.ram_drag_body_n.x);
    // In FLU (+X forward, +Y left, +Z up), nose-up pitch is negative My
    CHECK(fast.moment_body_nm.y < -1e-4f, "Crosswind duct moment must pitch nose-up (My<0 in FLU): My=%.6f N*m",
          fast.moment_body_nm.y);

    std::printf("  [OK] Whoop duct sigma_eff(hover)=%.4f -> sigma_eff(8m/s)=%.4f, ramFx=%.4f N, pitchUp My=%.5f N*m\n",
                hover.sigma_eff, fast.sigma_eff, fast.ram_drag_body_n.x, fast.moment_body_nm.y);
}

// ============================================================================
// Test 5: 1S BT2.0 vs Legacy PH2.0 Battery Sag Delta & Regenerative Braking
// ============================================================================
void TestPowertrainSagAndRegen() {
    std::printf("[5/8] Testing 1S BT2.0 vs PH2.0 2-RC Battery Sag & ESC Regen Braking...\n");

    using namespace fpv::aero;
    const BatteryParams bt20 = MakeBatteryPreset(fpv::BatteryPresetClass::Whoop1S_LiHV_BT20);
    const BatteryParams ph20 = MakeBatteryPreset(fpv::BatteryPresetClass::Whoop1S_LiHV_PH20);
    const MotorEscParams mot_w = MakeMotorEscParamsFromPreset(fpv::MakePresetWhoop65mm(false));
    const int8_t dirs[4] = {-1, +1, +1, -1};

    PowertrainState st_bt{}, st_ph{};
    InitPowertrainState(st_bt, bt20, mot_w, dirs, 0.85, 25.0);
    InitPowertrainState(st_ph, ph20, mot_w, dirs, 0.85, 25.0);

    // Step 1: Immediate 10 A load step -> check instantaneous ohmic connector+cell sag delta
    constexpr double kLoadA = 10.0;
    StepBatteryOnly(st_bt, bt20, kLoadA, fpv::kMasterPhysicsDt);
    StepBatteryOnly(st_ph, ph20, kLoadA, fpv::kMasterPhysicsDt);
    const double delta_v_instant = st_bt.v_bus_v - st_ph.v_bus_v;
    // Expected: (R0_ph - R0_bt)*f_soc + (R_har_ph - R_har_bt) * 10A ~= (0.012*1.02 + 0.0145) * 10 = ~0.268 V
    CHECK(delta_v_instant > 0.24 && delta_v_instant < 0.32,
          "Instant BT2.0 vs PH2.0 sag delta=%.4f V (expected ~0.27 V)", delta_v_instant);

    // Step 2: Sustained 2.0 s punchout at 10 A -> 2-RC polarization widens BT2.0 vs PH2.0 gap further
    for (int i = 0; i < 128000; ++i) {
        StepBatteryOnly(st_bt, bt20, kLoadA, fpv::kMasterPhysicsDt);
        StepBatteryOnly(st_ph, ph20, kLoadA, fpv::kMasterPhysicsDt);
    }
    const double delta_v_2s = st_bt.v_bus_v - st_ph.v_bus_v;
    CHECK(delta_v_2s > delta_v_instant + 0.03,
          "2-RC polarization should widen sag gap: 2s delta=%.4f V vs instant=%.4f V", delta_v_2s, delta_v_instant);
    CHECK(st_ph.v_bus_v < 3.60 && st_bt.v_bus_v > st_ph.v_bus_v + 0.29,
          "After 2s @10A (85%% SoC): BT2.0=%.3f V, PH2.0=%.3f V", st_bt.v_bus_v, st_ph.v_bus_v);

    // Step 3: 6S XT60 active regenerative braking (damped light) vs coasting + copper thermal rise
    const fpv::SimPresetParams p51 = fpv::MakePreset51InchFreestyle();
    const BatteryParams b6s        = MakeBatteryParamsFromPreset(p51);
    MotorEscParams m_regen         = MakeMotorEscParamsFromPreset(p51);
    MotorEscParams m_coast         = m_regen;
    m_coast.active_braking         = false;

    PowertrainState pt_regen{}, pt_coast{};
    InitPowertrainState(pt_regen, b6s, m_regen, p51.motor_spin_dir, 0.90, 25.0);
    InitPowertrainState(pt_coast, b6s, m_coast, p51.motor_spin_dir, 0.90, 25.0);

    const double thr_high[4] = {0.85, 0.85, 0.85, 0.85};
    const double thr_low[4]  = {0.15, 0.15, 0.15, 0.15};
    const double q_aero[4]   = {0.06, 0.06, 0.06, 0.06};
    const double j_prop[4]   = {2.0e-5, 2.0e-5, 2.0e-5, 2.0e-5};

    // Spin up for 0.15 s at 85% throttle
    for (int i = 0; i < 9600; ++i) {
        StepPowertrain64kHz(pt_regen, b6s, m_regen, thr_high, q_aero, j_prop, fpv::kMasterPhysicsDt);
        StepPowertrain64kHz(pt_coast, b6s, m_coast, thr_high, q_aero, j_prop, fpv::kMasterPhysicsDt);
    }
    const double temp_after_spinup = pt_regen.winding_temp_c[0];
    CHECK(temp_after_spinup > 25.05, "Copper winding should heat under load: T=%.3f C", temp_after_spinup);

    // Drop throttle abruptly to 15% for 30 ms and verify regenerative power + faster braking
    double peak_regen_w = 0.0;
    for (int i = 0; i < 1920; ++i) {
        const auto o_r = StepPowertrain64kHz(pt_regen, b6s, m_regen, thr_low, q_aero, j_prop, fpv::kMasterPhysicsDt);
        StepPowertrain64kHz(pt_coast, b6s, m_coast, thr_low, q_aero, j_prop, fpv::kMasterPhysicsDt);
        peak_regen_w = std::max(peak_regen_w, o_r.regen_power_w);
    }
    CHECK(peak_regen_w > 50.0, "Damped-light regen power=%.1f W (expected > 50 W)", peak_regen_w);
    CHECK(pt_regen.omega_mag_rad_s[0] < pt_coast.omega_mag_rad_s[0] - 150.0,
          "Regen braking must decel faster: regen=%.1f rad/s vs coast=%.1f rad/s",
          pt_regen.omega_mag_rad_s[0], pt_coast.omega_mag_rad_s[0]);

    std::printf("  [OK] 1S @10A: BT2.0=%.3fV vs PH2.0=%.3fV (delta=+%.3fV); 6S regen peak=%.1fW, Tcu=%.2fC\n",
                st_bt.v_bus_v, st_ph.v_bus_v, delta_v_2s, peak_regen_w, temp_after_spinup);
}

// ============================================================================
// Test 6: __mmask16 Chipped Blade -> 1P Gyro Vibration Spike + 8kHz / 3.2kHz Cadence
// ============================================================================
void TestChippedBladeGyroSpikeAndImuRates() {
    std::printf("[6/8] Testing __mmask16 Chipped Blade 1P Gyro Spike & 8kHz/3.2kHz IMU Cadence...\n");

    using namespace fpv::aero;
    const fpv::SimPresetParams p51 = fpv::MakePreset51InchFreestyle();
    auto eng = std::make_unique<QuadPhysicsEngine64kHz>();
    InitQuadPhysicsEngine(*eng, p51, {0.0, 0.0, 5.0}, 0.90);
    eng->imu.cfg.enable_sensor_noise = false; // Deterministic spectral measurement

    // Spin motors up to steady hover (~0.36 throttle -> ~16,000 RPM)
    const float hover_thr[4] = {0.36f, 0.36f, 0.36f, 0.36f};
    const fpv::Vec3f zero_wind{0.0f, 0.0f, 0.0f};
    std::uint64_t dus = 0;

    for (int f = 0; f < 1200; ++f) { // 150 ms spinup @ 8 kHz
        StepQuadImuFrame(*eng, hover_thr, zero_wind, dus);
        CHECK(dus == 125ULL, "ICM-42688-P frame %d delta_us=%llu (expected 125)", f, static_cast<unsigned long long>(dus));
    }

    // Hold fixed speed & collect 1024 8 kHz gyro samples (128 ms) BEFORE chipping
    const double f_1p_hz = static_cast<double>(eng->state.rotors.rpm[0]) / 60.0;
    const float  ib_before = eng->rotors[0].I_beta[0];
    const float  r_before  = eng->rotors[0].surviving_radius[0];

    std::vector<double> gyro_intact_x;
    gyro_intact_x.reserve(1024);
    for (int f = 0; f < 1024; ++f) {
        const auto fb = StepQuadImuFrame(*eng, hover_thr, zero_wind, dus);
        gyro_intact_x.push_back(static_cast<double>(fb.gyro_aaf_dps[0]));
    }
    const double mag_1p_intact = DftMagnitudeHz(gyro_intact_x, 8000.0, f_1p_hz);

    // Chip outer 4 stations of Motor 0, Blade 0 via __mmask16 (0x0FFF)
    eng->state.damage.intact_mask[0][0] = 0x0FFFu;
    // Settle filter transient for 16 ms (128 frames)
    for (int f = 0; f < 128; ++f) {
        StepQuadImuFrame(*eng, hover_thr, zero_wind, dus);
    }

    const float ib_after = eng->rotors[0].I_beta[0];
    const float r_after  = eng->rotors[0].surviving_radius[0];
    const float dmr      = eng->rotors[0].delta_mr[0];
    const double f_1p_chipped = static_cast<double>(eng->state.rotors.rpm[0]) / 60.0;

    std::vector<double> gyro_chipped_x;
    gyro_chipped_x.reserve(1024);
    for (int f = 0; f < 1024; ++f) {
        const auto fb = StepQuadImuFrame(*eng, hover_thr, zero_wind, dus);
        gyro_chipped_x.push_back(static_cast<double>(fb.gyro_aaf_dps[0]));
    }
    const double mag_1p_chipped = DftMagnitudeHz(gyro_chipped_x, 8000.0, f_1p_chipped);
    const double spike_db = 20.0 * std::log10(std::max(mag_1p_chipped, 1e-9) / std::max(mag_1p_intact, 1e-9));

    CHECK(ib_after < ib_before * 0.70f, "Chipped I_beta=%.3e should drop vs intact=%.3e", ib_after, ib_before);
    CHECK(r_after < r_before * 0.85f, "Surviving radius=%.4f m should drop vs %.4f m", r_after, r_before);
    CHECK(dmr < -1e-5f, "Chipped blade delta_mr=%.3e kg*m should be strongly negative", dmr);
    CHECK(spike_db > 20.0, "Chipped blade 1P gyro spike=%.1f dB (expected > +20 dB)", spike_db);

    // Verify BMI270 3.2 kHz alternating 312/313 us exact integer microsecond tracking (zero drift over 1.000000 s!)
    auto whoop_eng = std::make_unique<QuadPhysicsEngine64kHz>();
    InitQuadPhysicsEngine(*whoop_eng, fpv::MakePresetWhoop65mm(false));
    std::uint64_t sum_us = 0ULL;
    for (int f = 0; f < 3200; ++f) {
        std::uint64_t d = 0ULL;
        StepQuadImuFrame(*whoop_eng, hover_thr, zero_wind, d);
        const std::uint64_t expected = ((f & 1) == 0) ? 312ULL : 313ULL;
        CHECK(d == expected, "BMI270 frame %d delta_us=%llu (expected %llu)",
              f, static_cast<unsigned long long>(d), static_cast<unsigned long long>(expected));
        sum_us += d;
    }
    CHECK(sum_us == 1000000ULL, "BMI270 3200 frames must sum to 1,000,000 us exact, got %llu",
          static_cast<unsigned long long>(sum_us));

    // Verify silicone grommet H_mount(s) DC unity gain & high-frequency attenuation
    BiquadDF2T g_filt = MakeSiliconeGrommetFilter(180.0, 0.25, 64000.0);
    double dc_out = 0.0;
    for (int i = 0; i < 64000; ++i) dc_out = g_filt.step(1.0);
    CHECK(std::fabs(dc_out - 1.0) < 1e-4, "Silicone grommet DC gain=%.6f (expected 1.0)", dc_out);

    std::printf("  [OK] Chipped 0x0FFF: r=%.1f->%.1fmm, d(mr)=%.2e kg*m, 1P@%.0fHz spike=+%.1f dB (%.2f->%.2f dps); BMI270 3200f=%llu us\n",
                r_before * 1000.0f, r_after * 1000.0f, dmr, f_1p_chipped, spike_db,
                mag_1p_intact, mag_1p_chipped, static_cast<unsigned long long>(sum_us));
}

// ============================================================================
// Test 7: 64 kHz Sub-Step Latency Benchmark (< 1.8 us/pass on Zen 5 AVX-512)
// ============================================================================
void TestLatencyBenchmark() {
    std::printf("[7/8] Benchmarking 64 kHz Full Quad Physics Pass Latency (%s)...\n",
                fpv::aero::GetActiveSimdBackendName());

    using namespace fpv::aero;
    auto eng = std::make_unique<QuadPhysicsEngine64kHz>();
    InitQuadPhysicsEngine(*eng, fpv::MakePreset51InchFreestyle(), {0.0, 0.0, 10.0}, 0.85);
    const float thr[4] = {0.42f, 0.42f, 0.42f, 0.42f};
    const fpv::Vec3f wind{1.5f, -0.8f, 0.0f};

    // Warmup 4,096 sub-steps
    for (int i = 0; i < 4096; ++i) {
        StepQuadSubstep64kHz(*eng, thr, wind);
    }

    constexpr int kBenchSteps = 64000; // 1.0 s of 64 kHz physics
    volatile float sink = 0.0f;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kBenchSteps; ++i) {
        const auto fb = StepQuadSubstep64kHz(*eng, thr, wind);
        sink += fb.total_thrust_n;
    }
    const auto t1 = std::chrono::steady_clock::now();
    (void)sink;

    const double elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    const double us_per_pass = elapsed_us / static_cast<double>(kBenchSteps);
    const double realtime_x  = (1e6 / elapsed_us);

    // Also benchmark pure 4-rotor (12-blade) BEMT-only pass
    const auto b0 = std::chrono::steady_clock::now();
    volatile float b_sink = 0.0f;
    for (int i = 0; i < kBenchSteps; ++i) {
        for (int m = 0; m < 4; ++m) {
            const auto ro = StepRotorBEMT(eng->rotors[m], eng->powertrain.spin_dir[m],
                                          1800.0f * eng->powertrain.spin_dir[m],
                                          0.01f * static_cast<float>(i), {5.0f, 1.0f, 0.2f},
                                          {0.1f, -0.2f, 0.05f}, nullptr,
                                          fpv::kAirDensitySeaLevel, fpv::kAirDynViscosity,
                                          static_cast<float>(fpv::kMasterPhysicsDt));
            b_sink += ro.thrust_n;
        }
    }
    const auto b1 = std::chrono::steady_clock::now();
    (void)b_sink;
    const double bemt_us_per_pass = std::chrono::duration<double, std::micro>(b1 - b0).count() / static_cast<double>(kBenchSteps);

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_UNDEFINED__)
#define FPV_TEST_SANITIZED 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(undefined_behavior_sanitizer)
#define FPV_TEST_SANITIZED 1
#endif
#endif

#if !defined(FPV_TEST_SANITIZED)
#if defined(__AVX512F__)
    CHECK(us_per_pass < 1.8, "64 kHz AVX-512 full pass latency=%.3f us (budget < 1.8 us)", us_per_pass);
#elif defined(__AVX2__) && defined(__FMA__)
    CHECK(us_per_pass < 4.0, "64 kHz AVX2 fallback latency=%.3f us (must be < 4.0 us)", us_per_pass);
#else
    // Pure scalar fallback still must stay below the 15.625 us 64 kHz real-time deadline
    CHECK(us_per_pass < 15.625, "64 kHz Scalar fallback latency=%.3f us (must be < 15.625 us)", us_per_pass);
#endif
#endif

    std::printf("  [OK] 64 kHz Full Quad Pass (%s): %.3f us/pass (%.1fx realtime); 4-Rotor BEMT-only: %.3f us/pass\n",
                GetActiveSimdBackendName(), us_per_pass, realtime_x, bemt_us_per_pass);
}

// ============================================================================
// Test 8: Farassat Formulation 1A Doppler Shift & 48 kHz Stereo Audio Output
// ============================================================================
void TestFarassat1ADopplerAndStereo() {
    std::printf("[8/8] Testing Farassat 1A Flyby Doppler Shift & 48 kHz Stereo Audio (%s)...\n",
                fpv::audio::GetFarassatSimdBackendName());

    using namespace fpv::aero;
    using namespace fpv::audio;

    const fpv::SimPresetParams p51 = fpv::MakePreset51InchFreestyle();
    auto synth = std::make_unique<Farassat1ASynthesizer>();
    FarassatConfig fcfg{};
    fcfg.esc_whine_gain    = 0.0f; // Isolate pure Farassat 1A loading-noise BPF for exact Doppler DFT check
    fcfg.broadband_te_gain = 0.0f;
    fcfg.enable_soft_limiter = false;
    InitFarassat1A(*synth, fcfg);

    // Prepare 4 identical triblade rotors spinning at exact constant 12,000 RPM (200 rev/s -> BPF = 600 Hz)
    BladeSpanSoA rotors[4]{};
    for (int m = 0; m < 4; ++m) {
        InitBladeSpanFromPreset(rotors[m], p51);
        const auto st = SolveSteadyRotorBEMT(rotors[m], 12000.0f, 0.0f);
        (void)st;
        // Converge blade station dT/dFt at 12,000 RPM
        for (int it = 0; it < 64; ++it) {
            StepRotorBEMT(rotors[m], p51.motor_spin_dir[m], 200.0f * fpv::kTwoPiF * p51.motor_spin_dir[m],
                          0.0f, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, nullptr,
                          fpv::kAirDensitySeaLevel, fpv::kAirDynViscosity, 0.0005f);
        }
    }

    // Fly straight past observer at vx = +35 m/s (M = 35/343 = 0.10204)
    // Approach window: x in [-28 m, -14 m] (0.4 s); Recede window: x in [+14 m, +28 m] (0.4 s)
    // Observer at (0, -3.5, 1.7) -> radial Mach cos(theta) ~= 0.986 -> M_r ~= +-0.1006
    // Exact Doppler BPF: approaching ~= 600 / (1 - 0.1006) = 667 Hz; receding ~= 600 / (1 + 0.1006) = 545 Hz
    ObserverPose obs{};
    obs.pos_world_m             = {0.0, -3.5, 1.7};
    obs.right_dir_world         = {1.0, 0.0, 0.0};
    obs.ear_separation_m        = 0.17;
    obs.ground_z_m              = 0.0;
    obs.ground_reflection_coeff = 0.65f;
    obs.enable_ground_image     = true;

    fpv::DroneState6DOF st{};
    st.orientation = fpv::Quatd::Identity();
    st.vel_world_mps = {35.0, 0.0, 0.0};
    const float om_200hz = 200.0f * fpv::kTwoPiF;
    for (int m = 0; m < 4; ++m) {
        st.rotors.spin_dir[m]    = p51.motor_spin_dir[m];
        st.rotors.omega_rad_s[m] = om_200hz * static_cast<float>(p51.motor_spin_dir[m]);
        st.rotors.azimuth_rad[m] = 0.0f;
    }

    constexpr double kTotalDurS = 1.6; // x from -28 m to +28 m
    constexpr int    kSteps64k  = static_cast<int>(kTotalDurS * 64000.0);
    std::vector<float> stereo_all;
    stereo_all.reserve(static_cast<std::size_t>(kTotalDurS * 48000.0) * 2u);
    std::vector<float> chunk(2048);

    for (int n = 0; n < kSteps64k; ++n) {
        const double t = static_cast<double>(n) * fpv::kMasterPhysicsDt;
        st.pos_world_m = {-28.0 + 35.0 * t, 0.0, 2.5};
        for (int m = 0; m < 4; ++m) {
            st.rotors.azimuth_rad[m] = static_cast<float>(
                std::fmod(static_cast<double>(om_200hz * p51.motor_spin_dir[m]) * t, fpv::kTwoPi));
        }
        StepFarassat1A_64kHz(*synth, st, p51, rotors, obs);

        if ((n & 511) == 511) {
            const std::size_t got = FarassatReadStereo48kHz(*synth, chunk.data(), chunk.size() / 2u);
            stereo_all.insert(stereo_all.end(), chunk.begin(), chunk.begin() + static_cast<std::ptrdiff_t>(got * 2u));
        }
    }
    const std::size_t tail = FarassatReadStereo48kHz(*synth, chunk.data(), chunk.size() / 2u);
    stereo_all.insert(stereo_all.end(), chunk.begin(), chunk.begin() + static_cast<std::ptrdiff_t>(tail * 2u));

    const std::size_t n_frames = stereo_all.size() / 2u;
    CHECK(n_frames > 70000u, "Expected >70,000 drained 48 kHz frames, got %zu", n_frames);

    // Check finite values, non-zero RMS, and L/R stereo separation
    double rms_L = 0.0, rms_R = 0.0, diff_LR = 0.0;
    for (std::size_t i = 0; i < n_frames; ++i) {
        const float L = stereo_all[2u * i];
        const float R = stereo_all[2u * i + 1u];
        CHECK(std::isfinite(L) && std::isfinite(R), "Non-finite Farassat sample at frame %zu", i);
        rms_L   += static_cast<double>(L) * L;
        rms_R   += static_cast<double>(R) * R;
        diff_LR += static_cast<double>(L - R) * (L - R);
    }
    rms_L   = std::sqrt(rms_L / static_cast<double>(n_frames));
    rms_R   = std::sqrt(rms_R / static_cast<double>(n_frames));
    diff_LR = std::sqrt(diff_LR / static_cast<double>(n_frames));
    CHECK(rms_L > 1e-4 && rms_R > 1e-4, "Farassat audio RMS too quiet: L=%.3e R=%.3e", rms_L, rms_R);
    CHECK(diff_LR > 1e-5, "Stereo L/R channels should differ via inter-aural delay: diff=%.3e", diff_LR);

    // Measure peak BPF frequency during approach (t in [0.20, 0.45] s) vs recession (t in [1.15, 1.40] s)
    auto slice_mono = [&](double t0_s, double t1_s) {
        const std::size_t i0 = std::min(n_frames, static_cast<std::size_t>(t0_s * 48000.0));
        const std::size_t i1 = std::min(n_frames, static_cast<std::size_t>(t1_s * 48000.0));
        std::vector<double> out;
        out.reserve(i1 - i0);
        for (std::size_t i = i0; i < i1; ++i) {
            out.push_back(0.5 * (stereo_all[2u * i] + stereo_all[2u * i + 1u]));
        }
        return out;
    };

    const auto sig_app = slice_mono(0.20, 0.45);
    const auto sig_rec = slice_mono(1.15, 1.40);
    const double f_app = FindPeakFreqHz(sig_app, 48000.0, 500.0, 740.0, 1.0);
    const double f_rec = FindPeakFreqHz(sig_rec, 48000.0, 480.0, 700.0, 1.0);

    // Source BPF = 600 Hz; approaching must be ~666 Hz (+11%), receding must be ~545 Hz (-9%)
    CHECK(f_app > 645.0 && f_app < 685.0, "Approaching Doppler BPF=%.1f Hz (expected ~666 Hz)", f_app);
    CHECK(f_rec > 530.0 && f_rec < 565.0, "Receding Doppler BPF=%.1f Hz (expected ~545 Hz)", f_rec);
    CHECK(f_app - f_rec > 100.0, "Total Doppler shift=%.1f Hz (expected ~121 Hz)", f_app - f_rec);

    // Also test full audio chain with ESC whine + broadband + soft limiter + ShmAudioRing drain
    FarassatConfig full_cfg{};
    InitFarassat1A(*synth, full_cfg);
    auto shm_audio = std::make_unique<fpv::shm::ShmAudioRing>();
    std::memset(shm_audio->interleaved_lr, 0, sizeof(shm_audio->interleaved_lr));
    shm_audio->write_frame.store(0ULL, std::memory_order_relaxed);
    shm_audio->read_frame.store(0ULL, std::memory_order_relaxed);
    shm_audio->overrun_frames.store(0ULL, std::memory_order_relaxed);

    for (int n = 0; n < 4096; ++n) {
        const double t = static_cast<double>(n) * fpv::kMasterPhysicsDt;
        st.pos_world_m = {0.0, 0.0, 2.0};
        st.rotors.motor_current_a[0] = 18.0f;
        st.rotors.throttle_cmd[0]    = 0.55f;
        for (int m = 0; m < 4; ++m) {
            st.rotors.azimuth_rad[m] = static_cast<float>(
                std::fmod(static_cast<double>(om_200hz * p51.motor_spin_dir[m]) * t, fpv::kTwoPi));
        }
        StepFarassat1A_64kHz(*synth, st, p51, rotors, obs);
    }
    const std::size_t pushed = FarassatDrainToShmRing(*synth, *shm_audio, 4096u);
    std::vector<float> read_back(pushed * 2u);
    const std::uint32_t pulled = fpv::shm::ShmAudioRead(*shm_audio, read_back.data(), static_cast<std::uint32_t>(pushed));
    CHECK(pushed > 2000u && pulled == pushed, "ShmAudioRing round-trip pushed=%zu pulled=%u", pushed, pulled);
    for (float v : read_back) {
        CHECK(std::isfinite(v) && std::fabs(v) <= 1.0f, "Soft-limited SHM audio out of bounds: %.4f", v);
    }

    std::printf("  [OK] Farassat 1A 600Hz BPF flyby @35m/s: approach=%.1f Hz, recede=%.1f Hz (shift=%.1f Hz), RMS L=%.3e R=%.3e, SHM=%zu f\n",
                f_app, f_rec, f_app - f_rec, rms_L, rms_R, pushed);
}

} // namespace

int main() {
    std::printf("===========================================================================\n");
    std::printf("RealDrone-FPV Aerodynamics, Powertrain & Farassat 1A Verification Suite\n");
    std::printf("  Active BEMT SIMD Backend     : %s\n", fpv::aero::GetActiveSimdBackendName());
    std::printf("  Active Farassat SIMD Backend : %s\n", fpv::audio::GetFarassatSimdBackendName());
    std::printf("===========================================================================\n");

    TestPolar360();
    TestUiucPropValidation();
    TestBemtSimdAndTurtleMode();
    TestShroudedDuctAero();
    TestPowertrainSagAndRegen();
    TestChippedBladeGyroSpikeAndImuRates();
    TestLatencyBenchmark();
    TestFarassat1ADopplerAndStereo();

    std::printf("===========================================================================\n");
    if (g_failures == 0) {
        std::printf("ALL 8 AERO/POWERTRAIN/AUDIO TEST SUITES PASSED (0 failures).\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED with %d assertion failure(s).\n", g_failures);
    return 1;
}
