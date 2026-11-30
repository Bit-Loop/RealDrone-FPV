// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// Copyright (c) 2026 RealDrone-FPV (libfpv-hetero)
//
// Workstream 2.1: C^1-Smooth 360-Degree Re-Scaled Laminar + Viterna-Corrigan
// Airfoil Polars across [-pi, pi] with Turtle Mode Reverse Factor (0.72)
// and AVX-512 / AVX2 / Scalar SIMD Evaluators.

#pragma once

#include "libfpv_hetero/types.h"

#include <cmath>
#include <cstdint>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace fpv::aero {

enum class PolarPresetId : std::uint8_t {
    Whoop31to40mm = 0,     // Re_ref = 15,000, AR = 3.2
    Freestyle35In = 1,     // Re_ref = 55,000, AR = 4.8
    Triblade51In  = 2,     // Re_ref = 110,000, AR = 5.6
    Custom        = 3
};

struct alignas(64) Polar360Params {
    float re_ref;               // Reference Reynolds number at 75% R
    float aspect_ratio;         // Blade aspect ratio AR
    float alpha0_rad;           // Zero-lift angle of attack [rad] (negative for cambered airfoils)
    float alpha_s_ref_rad;      // Reference stall AoA at Re_ref [rad]
    float cl_s_ref;             // Reference stall CL at Re_ref
    float cd_s_ref;             // Reference stall CD at Re_ref
    float cd0_ref;              // Reference zero-lift drag CD0 at Re_ref
    float k_bubble_ref;         // Laminar separation bubble drag factor at Re_ref
    float c_sep_stall;          // Kirchhoff cubic separation roll-off at stall (exact Eq. 383 slope at AoA=0)
    float ln_re_ref;            // Precomputed std::log(re_ref) for zero-overhead SIMD hot path
    float cm0;                  // Quarter-chord attached pitching moment coefficient
    float reverse_lift_factor;  // Turtle Mode trailing-edge-first lift factor (default 0.72)
    float stall_blend_k;        // Sigmoid steepness across stall (default 35.0 rad^-1)

    // Precomputed reference Viterna-Corrigan constants at Re_ref (matches ARCHITECTURE_AND_MATH.md table)
    float cd_max;               // 1.11 + 0.018 * AR
    float A1_ref;               // cd_max / 2
    float A2_ref;               // (CL_s - cd_max * sin(a_s)*cos(a_s)) * sin(a_s) / cos^2(a_s)
    float B1_ref;               // cd_max
    float B2_ref;               // (CD_s - cd_max * sin^2(a_s)) / cos(a_s)
};

// Construct canonical presets matching docs/ARCHITECTURE_AND_MATH.md Section 2.1
Polar360Params MakePolarPreset(PolarPresetId id) noexcept;

// Construct polar parameters directly from canonical SimPresetParams
Polar360Params MakePolarFromPresetParams(const fpv::SimPresetParams& preset) noexcept;

// Construct custom polar parameters and automatically compute consistent
// eta_cl_alpha, k_bubble_ref, and Viterna-Corrigan reference coefficients.
Polar360Params MakeCustomPolarParams(
    float re_ref,
    float aspect_ratio,
    float alpha0_deg,
    float alpha_s_ref_deg,
    float cl_s_ref,
    float cd_s_ref,
    float cd0_ref,
    float cm0 = -0.035f,
    float reverse_lift_factor = 0.72f,
    float stall_blend_k = 35.0f) noexcept;

// Scalar evaluation of a single station across [-pi, pi]
void EvalAirfoilPolar360_Scalar(
    float alpha_rad,
    float reynolds,
    const Polar360Params& p,
    float& out_CL,
    float& out_CD,
    float& out_CM) noexcept;

// Batch 16-station evaluation (always available; uses scalar loop)
void EvalAirfoilPolar360_Batch16_Scalar(
    const float* alpha_rad,
    const float* reynolds,
    const Polar360Params& p,
    float* out_CL,
    float* out_CD,
    float* out_CM) noexcept;

#if defined(__AVX2__) && defined(__FMA__)
// 8-wide AVX2+FMA evaluation
void EvalAirfoilPolar360_AVX2(
    __m256 alpha_rad,
    __m256 reynolds,
    const Polar360Params& p,
    __m256& out_CL,
    __m256& out_CD,
    __m256& out_CM) noexcept;

// Shared AVX2 fast math primitives (reused by bemt_solver & farassat1a)
__m256 FastExp_AVX2(__m256 x) noexcept;
__m256 FastLog_AVX2(__m256 x) noexcept;
void   FastSinCos_AVX2(__m256 x, __m256& out_sin, __m256& out_cos) noexcept;
__m256 FastAtan2_AVX2(__m256 y, __m256 x) noexcept;
__m256 FastAcos01_AVX2(__m256 x) noexcept;
#endif

#if defined(__AVX512F__)
// 16-wide AVX-512 evaluation (primary Zen 5 hot path)
void EvalAirfoilPolar360_AVX512(
    __m512 alpha_rad,
    __m512 reynolds,
    const Polar360Params& p,
    __m512& out_CL,
    __m512& out_CD,
    __m512& out_CM) noexcept;

// Convenience signature matching docs/ARCHITECTURE_AND_MATH.md Section 1.3
void EvalAirfoilPolar360_AVX512(
    __m512 alpha_rad,
    __m512 reynolds,
    float aspect_ratio,
    __m512& out_CL,
    __m512& out_CD,
    __m512& out_CM) noexcept;

// Shared AVX-512 fast math primitives (reused by bemt_solver & farassat1a)
__m512 FastExp_AVX512(__m512 x) noexcept;
__m512 FastLog_AVX512(__m512 x) noexcept;
void   FastSinCos_AVX512(__m512 x, __m512& out_sin, __m512& out_cos) noexcept;
__m512 FastAtan2_AVX512(__m512 y, __m512 x) noexcept;
__m512 FastAcos01_AVX512(__m512 x) noexcept;
#endif

// Auto-dispatched 16-station batch evaluator (AVX-512 -> AVX2 -> Scalar)
void EvalAirfoilPolar360_Batch16(
    const float* alpha_rad,
    const float* reynolds,
    const Polar360Params& p,
    float* out_CL,
    float* out_CD,
    float* out_CM) noexcept;

} // namespace fpv::aero
