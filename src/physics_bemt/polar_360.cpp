// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// Copyright (c) 2026 RealDrone-FPV (libfpv-hetero)

#include "polar_360.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace fpv::aero {

namespace {

constexpr float kPi       = 3.14159265358979323846f;
constexpr float kTwoPi    = 6.28318530717958647692f;
constexpr float kHalfPi   = 1.57079632679489661923f;
constexpr float kInvTwoPi = 0.15915494309189533577f;
constexpr float kDegToRad = 0.01745329251994329577f;

inline float Clampf(float v, float lo, float hi) noexcept {
    if (!std::isfinite(v)) return lo;
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline float WrapPiScalar(float a) noexcept {
    if (!std::isfinite(a)) return 0.0f;
    return a - kTwoPi * std::nearbyintf(a * kInvTwoPi);
}

} // namespace

Polar360Params MakeCustomPolarParams(
    float re_ref,
    float aspect_ratio,
    float alpha0_deg,
    float alpha_s_ref_deg,
    float cl_s_ref,
    float cd_s_ref,
    float cd0_ref,
    float cm0,
    float reverse_lift_factor,
    float stall_blend_k) noexcept
{
    Polar360Params p{};
    p.re_ref              = std::max(re_ref, 4000.0f);
    p.ln_re_ref           = std::log(p.re_ref);
    p.aspect_ratio        = std::max(aspect_ratio, 1.0f);
    p.alpha0_rad          = alpha0_deg * kDegToRad;
    p.alpha_s_ref_rad     = Clampf(alpha_s_ref_deg * kDegToRad, 0.10f, 0.45f);
    p.cl_s_ref            = std::max(cl_s_ref, 0.2f);
    p.cd_s_ref            = std::max(cd_s_ref, cd0_ref + 1e-4f);
    p.cd0_ref             = std::max(cd0_ref, 0.004f);
    p.cm0                 = cm0;
    p.reverse_lift_factor = Clampf(reverse_lift_factor, 0.3f, 1.0f);
    p.stall_blend_k       = std::max(stall_blend_k, 5.0f);

    // Exact Eq. (383) initial lift-curve slope C_L_alpha(Re) = 2*pi*(1 - 1.85 * Re^-0.40)
    // with Kirchhoff cubic trailing-edge roll-off c_sep so CL_att(alpha_s_ref, re_ref) == cl_s_ref
    const float cl_alpha_ref = kTwoPi * (1.0f - 1.85f * std::pow(p.re_ref, -0.40f));
    const float cl_lin_s     = std::max(cl_alpha_ref * p.alpha_s_ref_rad, 1e-4f);
    p.c_sep_stall            = Clampf(1.0f - p.cl_s_ref / cl_lin_s, 0.0f, 0.42f);

    // Calibrate bubble drag coefficient so CD_att(alpha_s_ref, re_ref) == cd_s_ref
    const float cl_s_eff = cl_lin_s * (1.0f - p.c_sep_stall);
    p.k_bubble_ref       = (p.cd_s_ref - p.cd0_ref) / (cl_s_eff * cl_s_eff);

    // Reference Viterna-Corrigan matching constants (ARCHITECTURE_AND_MATH.md Section 2.1)
    p.cd_max = 1.11f + 0.018f * p.aspect_ratio;
    p.B1_ref = p.cd_max;
    p.A1_ref = 0.5f * p.cd_max;

    const float sin_as = std::sin(p.alpha_s_ref_rad);
    const float cos_as = std::cos(p.alpha_s_ref_rad);
    p.A2_ref = (p.cl_s_ref - p.cd_max * sin_as * cos_as) * (sin_as / (cos_as * cos_as));
    p.B2_ref = (p.cd_s_ref - p.cd_max * sin_as * sin_as) / cos_as;
    return p;
}

Polar360Params MakePolarFromPresetParams(const fpv::SimPresetParams& preset) noexcept {
    constexpr float kRadToDeg = 180.0f / kPi;
    return MakeCustomPolarParams(
        preset.re_ref,
        preset.aspect_ratio,
        preset.alpha_zero_lift_rad * kRadToDeg,
        preset.alpha_stall_ref_rad * kRadToDeg,
        preset.cl_stall,
        preset.cd_stall,
        preset.cd0_ref,
        -0.038f,
        preset.reverse_eff_factor,
        35.0f);
}

Polar360Params MakePolarPreset(PolarPresetId id) noexcept {
    switch (id) {
        case PolarPresetId::Whoop31to40mm:
            return MakeCustomPolarParams(15000.0f, 3.2f, -2.2f, 11.5f, 0.78f, 0.065f, 0.028f, -0.030f, 0.72f, 35.0f);

        case PolarPresetId::Freestyle35In:
            return MakeCustomPolarParams(55000.0f, 4.8f, -2.8f, 13.0f, 1.02f, 0.038f, 0.017f, -0.038f, 0.72f, 35.0f);

        case PolarPresetId::Triblade51In:
        case PolarPresetId::Custom:
        default:
            return MakeCustomPolarParams(110000.0f, 5.6f, -3.2f, 14.0f, 1.15f, 0.028f, 0.013f, -0.042f, 0.72f, 35.0f);
    }
}

void EvalAirfoilPolar360_Scalar(
    float alpha_rad,
    float reynolds,
    const Polar360Params& p,
    float& out_CL,
    float& out_CD,
    float& out_CM) noexcept
{
    const float alpha_safe = (std::isfinite(alpha_rad) && std::fabs(alpha_rad) < 1e6f) ? alpha_rad : 0.0f;
    const float a     = WrapPiScalar(alpha_safe - p.alpha0_rad);
    const float abs_a = std::fabs(a);

    const float tilde_a = std::min(abs_a, kPi - abs_a);
    const float s_att   = (abs_a <= kHalfPi) ? a : (a - std::copysign(kPi, a));

    // Smooth Turtle Mode reverse-flow efficiency factor (1.0 forward -> 0.72 reversed)
    const float rev_sig = 1.0f / (1.0f + std::exp(-12.0f * (abs_a - kHalfPi)));
    const float eta_rev = 1.0f - (1.0f - p.reverse_lift_factor) * rev_sig;

    // Micro-Reynolds scaling (ARCHITECTURE_AND_MATH.md Eq. 383-385)
    const float re_c     = Clampf(reynolds, 4000.0f, 2000000.0f);
    const float ln_re    = std::log(re_c);
    const float ln_ratio = ln_re - p.ln_re_ref;

    const float cl_alpha = kTwoPi * (1.0f - 1.85f * std::exp(-0.40f * ln_re));
    const float alpha_s  = Clampf(p.alpha_s_ref_rad * std::exp(0.12f * ln_ratio), 0.10f, 0.45f);
    const float cd0      = p.cd0_ref * std::sqrt(p.re_ref / re_c);
    const float k_bub    = p.k_bubble_ref * Clampf(std::exp(-0.35f * ln_ratio), 0.35f, 3.0f);

    // Dynamic stall anchor with Kirchhoff trailing-edge roll-off (exact C^1 match at alpha_s)
    const float cl_s    = cl_alpha * alpha_s * (1.0f - p.c_sep_stall);
    const float cd0_dir = cd0 * (1.0f + 0.35f * rev_sig);
    const float cd_s    = cd0_dir + k_bub * cl_s * cl_s;

    // Fast accurate Taylor sin/cos for small alpha_s in [0.10, 0.45] rad (< 2e-5 error)
    const float as2    = alpha_s * alpha_s;
    const float sin_as = alpha_s * (1.0f - as2 * (1.0f / 6.0f - as2 * (1.0f / 120.0f)));
    const float cos_as = 1.0f - as2 * (0.5f - as2 * (1.0f / 24.0f));
    const float B1     = p.cd_max;
    const float A1     = 0.5f * B1;
    const float A2     = (cl_s - B1 * sin_as * cos_as) * (sin_as / (cos_as * cos_as));
    const float B2     = (cd_s - B1 * sin_as * sin_as) / cos_as;

    // Attached regime: exact 2*pi*(1 - 1.85 Re^-0.4) initial slope + C^inf Kirchhoff stall roll-off
    const float u_st    = tilde_a / alpha_s;
    const float u2      = u_st * u_st;
    const float sep_fac = 1.0f - p.c_sep_stall * (2.0f * u2 / (1.0f + u2));
    const float cl_att  = eta_rev * cl_alpha * s_att * sep_fac;
    const float cl_mag  = cl_alpha * tilde_a * sep_fac;
    const float cd_att  = cd0_dir + k_bub * cl_mag * cl_mag;

    // Single trig call: sin(tilde_a) == |sin(a)|, cos(tilde_a) == |cos(a)|
    const float sin_a    = std::sin(a);
    const float cos_a    = std::cos(a);
    const float sin_t    = std::fabs(sin_a);
    const float cos_t    = std::fabs(cos_a);
    const float sin_2t   = 2.0f * sin_t * cos_t;
    const float sin_safe = std::max(sin_t, 0.25f * sin_as);
    const float cl_vc    = A1 * sin_2t + A2 * (cos_t * cos_t) / sin_safe;
    const float cd_vc    = B1 * (sin_t * sin_t) + B2 * cos_t;

    // C^1 smooth stall blend with zero-gate near tilde_a == 0
    const float w_sig  = 1.0f / (1.0f + std::exp(-p.stall_blend_k * (tilde_a - alpha_s)));
    const float t_gate = Clampf(tilde_a / (0.5f * alpha_s), 0.0f, 1.0f);
    const float g_gate = t_gate * t_gate * (3.0f - 2.0f * t_gate);
    const float w      = g_gate * w_sig;
    const float one_mw = 1.0f - w;

    const float sgn_cl = std::copysign(1.0f, s_att);
    const float cl     = one_mw * cl_att + w * eta_rev * sgn_cl * cl_vc;
    const float cd     = std::max(0.004f, one_mw * cd_att + w * cd_vc);
    const float cm     = one_mw * p.cm0 * cos_a - 0.25f * (1.0f - cos_a) * (cl * cos_a + cd * sin_a);

    out_CL = cl;
    out_CD = cd;
    out_CM = cm;
}

void EvalAirfoilPolar360_Batch16_Scalar(
    const float* alpha_rad,
    const float* reynolds,
    const Polar360Params& p,
    float* out_CL,
    float* out_CD,
    float* out_CM) noexcept
{
    for (int i = 0; i < 16; ++i) {
        EvalAirfoilPolar360_Scalar(alpha_rad[i], reynolds[i], p, out_CL[i], out_CD[i], out_CM[i]);
    }
}

// ============================================================================
// AVX2 + FMA 8-wide SIMD Implementation
// ============================================================================
#if defined(__AVX2__) && defined(__FMA__)

__m256 FastExp_AVX2(__m256 x) noexcept {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0f)), _mm256_set1_ps(87.0f));

    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(0.693359375f), x);
    r        = _mm256_fnmadd_ps(kf, _mm256_set1_ps(-2.12194440e-4f), r);

    __m256 p = _mm256_set1_ps(1.38888889e-3f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.33333333e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.16666667e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.66666667e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.00000000e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.00000000f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.00000000f));

    const __m256i ki   = _mm256_cvtps_epi32(kf);
    const __m256i pow2 = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(pow2));
}

__m256 FastLog_AVX2(__m256 x) noexcept {
    x = _mm256_max_ps(x, _mm256_set1_ps(1e-30f));

    const __m256i xi     = _mm256_castps_si256(x);
    const __m256i sqrt05 = _mm256_set1_epi32(0x3F3504F3);
    const __m256i diff   = _mm256_sub_epi32(xi, sqrt05);
    const __m256i e_int  = _mm256_srai_epi32(diff, 23);
    const __m256i m_bits = _mm256_add_epi32(_mm256_and_si256(diff, _mm256_set1_epi32(0x007FFFFF)), sqrt05);
    const __m256  m      = _mm256_castsi256_ps(m_bits);
    const __m256  e      = _mm256_cvtepi32_ps(e_int);

    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 y   = _mm256_div_ps(_mm256_sub_ps(m, one), _mm256_add_ps(m, one));
    const __m256 y2  = _mm256_mul_ps(y, y);

    __m256 poly = _mm256_set1_ps(1.0f / 7.0f);
    poly = _mm256_fmadd_ps(poly, y2, _mm256_set1_ps(1.0f / 5.0f));
    poly = _mm256_fmadd_ps(poly, y2, _mm256_set1_ps(1.0f / 3.0f));
    poly = _mm256_fmadd_ps(poly, y2, one);
    const __m256 ln_m = _mm256_mul_ps(_mm256_add_ps(y, y), poly);

    return _mm256_fmadd_ps(e, _mm256_set1_ps(0.69314718056f), ln_m);
}

void FastSinCos_AVX2(__m256 x, __m256& out_sin, __m256& out_cos) noexcept {
    const __m256 qf  = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(0.63661977236758134308f)),
                                       _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256i qi = _mm256_cvtps_epi32(qf);

    __m256 r = _mm256_fnmadd_ps(qf, _mm256_set1_ps(1.5703125f), x);
    r        = _mm256_fnmadd_ps(qf, _mm256_set1_ps(4.83751297e-4f), r);
    r        = _mm256_fnmadd_ps(qf, _mm256_set1_ps(7.54978995e-8f), r);

    const __m256 r2 = _mm256_mul_ps(r, r);
    const __m256 r3 = _mm256_mul_ps(r2, r);

    __m256 ps = _mm256_set1_ps(-1.95152959e-4f);
    ps = _mm256_fmadd_ps(ps, r2, _mm256_set1_ps(8.33216087e-3f));
    ps = _mm256_fmadd_ps(ps, r2, _mm256_set1_ps(-1.66666546e-1f));
    const __m256 s_val = _mm256_fmadd_ps(ps, r3, r);

    __m256 pc = _mm256_set1_ps(-1.38873163e-3f);
    pc = _mm256_fmadd_ps(pc, r2, _mm256_set1_ps(4.16666457e-2f));
    pc = _mm256_fmadd_ps(pc, r2, _mm256_set1_ps(-5.00000000e-1f));
    const __m256 c_val = _mm256_fmadd_ps(pc, r2, _mm256_set1_ps(1.0f));

    const __m256 swap_mask = _mm256_castsi256_ps(
        _mm256_cmpeq_epi32(_mm256_and_si256(qi, _mm256_set1_epi32(1)), _mm256_set1_epi32(1)));
    const __m256 sin_raw = _mm256_blendv_ps(s_val, c_val, swap_mask);
    const __m256 cos_raw = _mm256_blendv_ps(c_val, s_val, swap_mask);

    const __m256 sin_sign = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(qi, _mm256_set1_epi32(2)), 30));
    const __m256 cos_sign = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_and_si256(_mm256_add_epi32(qi, _mm256_set1_epi32(1)), _mm256_set1_epi32(2)), 30));

    out_sin = _mm256_xor_ps(sin_raw, sin_sign);
    out_cos = _mm256_xor_ps(cos_raw, cos_sign);
}

__m256 FastAtan2_AVX2(__m256 y, __m256 x) noexcept {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 sgn_mask = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0x80000000u)));
    const __m256 ay       = _mm256_and_ps(y, abs_mask);
    const __m256 ax       = _mm256_and_ps(x, abs_mask);
    const __m256 swap_m   = _mm256_cmp_ps(ay, ax, _CMP_GT_OQ);

    const __m256 num = _mm256_blendv_ps(ay, ax, swap_m);
    const __m256 den = _mm256_max_ps(_mm256_blendv_ps(ax, ay, swap_m), _mm256_set1_ps(1e-12f));
    const __m256 z   = _mm256_div_ps(num, den);
    const __m256 z2  = _mm256_mul_ps(z, z);

    __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(-0.0464964749f), z2, _mm256_set1_ps(0.15931422f));
    p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(-0.327622764f));
    p = _mm256_fmadd_ps(_mm256_mul_ps(p, z2), z, z);

    p = _mm256_blendv_ps(p, _mm256_sub_ps(_mm256_set1_ps(kHalfPi), p), swap_m);
    const __m256 neg_x = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LT_OQ);
    p = _mm256_blendv_ps(p, _mm256_sub_ps(_mm256_set1_ps(kPi), p), neg_x);
    return _mm256_or_ps(p, _mm256_and_ps(y, sgn_mask));
}

__m256 FastAcos01_AVX2(__m256 x) noexcept {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one  = _mm256_set1_ps(1.0f);
    x = _mm256_min_ps(_mm256_max_ps(x, zero), one);

    __m256 p = _mm256_set1_ps(-0.0187293f);
    p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(0.0742610f));
    p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(-0.2121144f));
    p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(1.5707288f));
    return _mm256_mul_ps(_mm256_sqrt_ps(_mm256_max_ps(_mm256_sub_ps(one, x), zero)), p);
}

void EvalAirfoilPolar360_AVX2(
    __m256 alpha_rad,
    __m256 reynolds,
    const Polar360Params& p,
    __m256& out_CL,
    __m256& out_CD,
    __m256& out_CM) noexcept
{
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 sgn_mask = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0x80000000u)));
    const __m256 pi       = _mm256_set1_ps(kPi);
    const __m256 half_pi  = _mm256_set1_ps(kHalfPi);
    const __m256 two_pi   = _mm256_set1_ps(kTwoPi);
    const __m256 one      = _mm256_set1_ps(1.0f);

    // Sanitize NaN/Inf alpha_rad -> 0.0f before range reduction
    const __m256 a_finite = _mm256_cmp_ps(_mm256_and_ps(alpha_rad, abs_mask), _mm256_set1_ps(1e6f), _CMP_LT_OQ);
    const __m256 alpha_safe = _mm256_and_ps(alpha_rad, a_finite);

    __m256 a = _mm256_sub_ps(alpha_safe, _mm256_set1_ps(p.alpha0_rad));
    a = _mm256_fnmadd_ps(
        _mm256_round_ps(_mm256_mul_ps(a, _mm256_set1_ps(kInvTwoPi)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
        two_pi, a);

    const __m256 abs_a   = _mm256_and_ps(a, abs_mask);
    const __m256 tilde_a = _mm256_min_ps(abs_a, _mm256_sub_ps(pi, abs_a));

    const __m256 is_rev  = _mm256_cmp_ps(abs_a, half_pi, _CMP_GT_OQ);
    const __m256 sgn_pi  = _mm256_or_ps(pi, _mm256_and_ps(a, sgn_mask));
    const __m256 s_att   = _mm256_blendv_ps(a, _mm256_sub_ps(a, sgn_pi), is_rev);

    const __m256 rev_sig = _mm256_div_ps(
        one, _mm256_add_ps(one, FastExp_AVX2(_mm256_mul_ps(_mm256_set1_ps(-12.0f), _mm256_sub_ps(abs_a, half_pi)))));
    const __m256 eta_rev = _mm256_fnmadd_ps(_mm256_set1_ps(1.0f - p.reverse_lift_factor), rev_sig, one);

    const __m256 re_c     = _mm256_min_ps(_mm256_max_ps(reynolds, _mm256_set1_ps(4000.0f)), _mm256_set1_ps(2000000.0f));
    const __m256 ln_re    = FastLog_AVX2(re_c);
    const __m256 ln_ratio = _mm256_sub_ps(ln_re, _mm256_set1_ps(p.ln_re_ref));

    const __m256 cl_alpha = _mm256_mul_ps(
        two_pi,
        _mm256_fnmadd_ps(_mm256_set1_ps(1.85f), FastExp_AVX2(_mm256_mul_ps(_mm256_set1_ps(-0.40f), ln_re)), one));
    const __m256 alpha_s = _mm256_min_ps(
        _mm256_max_ps(_mm256_mul_ps(_mm256_set1_ps(p.alpha_s_ref_rad),
                                    FastExp_AVX2(_mm256_mul_ps(_mm256_set1_ps(0.12f), ln_ratio))),
                      _mm256_set1_ps(0.10f)),
        _mm256_set1_ps(0.45f));
    const __m256 cd0 = _mm256_mul_ps(_mm256_set1_ps(p.cd0_ref),
                                     _mm256_sqrt_ps(_mm256_div_ps(_mm256_set1_ps(p.re_ref), re_c)));
    const __m256 k_bub_scale = _mm256_min_ps(
        _mm256_max_ps(FastExp_AVX2(_mm256_mul_ps(_mm256_set1_ps(-0.35f), ln_ratio)), _mm256_set1_ps(0.35f)),
        _mm256_set1_ps(3.0f));
    const __m256 k_bub = _mm256_mul_ps(_mm256_set1_ps(p.k_bubble_ref), k_bub_scale);

    const __m256 v_csep  = _mm256_set1_ps(p.c_sep_stall);
    const __m256 cl_s    = _mm256_mul_ps(_mm256_mul_ps(cl_alpha, alpha_s), _mm256_set1_ps(1.0f - p.c_sep_stall));
    const __m256 cd0_dir = _mm256_mul_ps(cd0, _mm256_fmadd_ps(_mm256_set1_ps(0.35f), rev_sig, one));
    const __m256 cd_s    = _mm256_fmadd_ps(k_bub, _mm256_mul_ps(cl_s, cl_s), cd0_dir);

    const __m256 as2    = _mm256_mul_ps(alpha_s, alpha_s);
    const __m256 sin_as = _mm256_mul_ps(alpha_s,
        _mm256_fnmadd_ps(as2, _mm256_fnmadd_ps(as2, _mm256_set1_ps(1.0f / 120.0f), _mm256_set1_ps(1.0f / 6.0f)), one));
    const __m256 cos_as = _mm256_fnmadd_ps(as2,
        _mm256_fnmadd_ps(as2, _mm256_set1_ps(1.0f / 24.0f), _mm256_set1_ps(0.5f)), one);

    const __m256 B1 = _mm256_set1_ps(p.cd_max);
    const __m256 A1 = _mm256_set1_ps(0.5f * p.cd_max);
    const __m256 A2 = _mm256_div_ps(
        _mm256_mul_ps(_mm256_fnmadd_ps(B1, _mm256_mul_ps(sin_as, cos_as), cl_s), sin_as),
        _mm256_mul_ps(cos_as, cos_as));
    const __m256 B2 = _mm256_div_ps(_mm256_fnmadd_ps(B1, _mm256_mul_ps(sin_as, sin_as), cd_s), cos_as);

    const __m256 u_st    = _mm256_div_ps(tilde_a, alpha_s);
    const __m256 u2      = _mm256_mul_ps(u_st, u_st);
    const __m256 sep_fac = _mm256_fnmadd_ps(v_csep, _mm256_div_ps(_mm256_add_ps(u2, u2), _mm256_add_ps(one, u2)), one);
    const __m256 cl_att  = _mm256_mul_ps(_mm256_mul_ps(eta_rev, cl_alpha), _mm256_mul_ps(s_att, sep_fac));
    const __m256 cl_mag  = _mm256_mul_ps(cl_alpha, _mm256_mul_ps(tilde_a, sep_fac));
    const __m256 cd_att  = _mm256_fmadd_ps(k_bub, _mm256_mul_ps(cl_mag, cl_mag), cd0_dir);

    __m256 sin_a, cos_a;
    FastSinCos_AVX2(a, sin_a, cos_a);
    const __m256 sin_t    = _mm256_and_ps(sin_a, abs_mask);
    const __m256 cos_t    = _mm256_and_ps(cos_a, abs_mask);
    const __m256 sin_2t   = _mm256_mul_ps(_mm256_set1_ps(2.0f), _mm256_mul_ps(sin_t, cos_t));
    const __m256 sin_safe = _mm256_max_ps(sin_t, _mm256_mul_ps(_mm256_set1_ps(0.25f), sin_as));
    const __m256 cl_vc    = _mm256_fmadd_ps(A1, sin_2t, _mm256_div_ps(_mm256_mul_ps(A2, _mm256_mul_ps(cos_t, cos_t)), sin_safe));
    const __m256 cd_vc    = _mm256_fmadd_ps(B1, _mm256_mul_ps(sin_t, sin_t), _mm256_mul_ps(B2, cos_t));

    const __m256 w_sig = _mm256_div_ps(
        one, _mm256_add_ps(one, FastExp_AVX2(_mm256_mul_ps(_mm256_set1_ps(-p.stall_blend_k),
                                                           _mm256_sub_ps(tilde_a, alpha_s)))));
    const __m256 t_gate = _mm256_min_ps(
        _mm256_max_ps(_mm256_div_ps(tilde_a, _mm256_mul_ps(_mm256_set1_ps(0.5f), alpha_s)), _mm256_setzero_ps()),
        one);
    const __m256 g_gate = _mm256_mul_ps(_mm256_mul_ps(t_gate, t_gate),
                                        _mm256_fnmadd_ps(_mm256_set1_ps(2.0f), t_gate, _mm256_set1_ps(3.0f)));
    const __m256 w      = _mm256_mul_ps(g_gate, w_sig);
    const __m256 one_mw = _mm256_sub_ps(one, w);

    const __m256 sgn_cl = _mm256_or_ps(one, _mm256_and_ps(s_att, sgn_mask));
    const __m256 cl     = _mm256_fmadd_ps(one_mw, cl_att, _mm256_mul_ps(w, _mm256_mul_ps(eta_rev, _mm256_mul_ps(sgn_cl, cl_vc))));
    const __m256 cd     = _mm256_max_ps(_mm256_set1_ps(0.004f), _mm256_fmadd_ps(one_mw, cd_att, _mm256_mul_ps(w, cd_vc)));

    const __m256 cn = _mm256_fmadd_ps(cl, cos_a, _mm256_mul_ps(cd, sin_a));
    const __m256 cm = _mm256_fnmadd_ps(
        _mm256_mul_ps(_mm256_set1_ps(0.25f), _mm256_sub_ps(one, cos_a)),
        cn,
        _mm256_mul_ps(_mm256_mul_ps(one_mw, _mm256_set1_ps(p.cm0)), cos_a));

    out_CL = cl;
    out_CD = cd;
    out_CM = cm;
}
#endif // __AVX2__ && __FMA__

// ============================================================================
// AVX-512 16-wide SIMD Implementation (Zen 5 Primary Path)
// ============================================================================
#if defined(__AVX512F__)

__m512 FastExp_AVX512(__m512 x) noexcept {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.0f)), _mm512_set1_ps(87.0f));

    const __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT);
    __m512 r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(0.693359375f), x);
    r        = _mm512_fnmadd_ps(kf, _mm512_set1_ps(-2.12194440e-4f), r);

    __m512 p = _mm512_set1_ps(1.38888889e-3f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.33333333e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.16666667e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.66666667e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.00000000e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.00000000f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.00000000f));

    return _mm512_scalef_ps(p, kf);
}

__m512 FastLog_AVX512(__m512 x) noexcept {
    x = _mm512_max_ps(x, _mm512_set1_ps(1e-30f));

    const __m512i xi     = _mm512_castps_si512(x);
    const __m512i sqrt05 = _mm512_set1_epi32(0x3F3504F3);
    const __m512i diff   = _mm512_sub_epi32(xi, sqrt05);
    const __m512i e_int  = _mm512_srai_epi32(diff, 23);
    const __m512i m_bits = _mm512_add_epi32(_mm512_and_si512(diff, _mm512_set1_epi32(0x007FFFFF)), sqrt05);
    const __m512  m      = _mm512_castsi512_ps(m_bits);
    const __m512  e      = _mm512_cvtepi32_ps(e_int);

    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 y   = _mm512_div_ps(_mm512_sub_ps(m, one), _mm512_add_ps(m, one));
    const __m512 y2  = _mm512_mul_ps(y, y);

    __m512 poly = _mm512_set1_ps(1.0f / 7.0f);
    poly = _mm512_fmadd_ps(poly, y2, _mm512_set1_ps(1.0f / 5.0f));
    poly = _mm512_fmadd_ps(poly, y2, _mm512_set1_ps(1.0f / 3.0f));
    poly = _mm512_fmadd_ps(poly, y2, one);
    const __m512 ln_m = _mm512_mul_ps(_mm512_add_ps(y, y), poly);

    return _mm512_fmadd_ps(e, _mm512_set1_ps(0.69314718056f), ln_m);
}

void FastSinCos_AVX512(__m512 x, __m512& out_sin, __m512& out_cos) noexcept {
    const __m512  qf = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(0.63661977236758134308f)), _MM_FROUND_TO_NEAREST_INT);
    const __m512i qi = _mm512_cvtps_epi32(qf);

    __m512 r = _mm512_fnmadd_ps(qf, _mm512_set1_ps(1.5703125f), x);
    r        = _mm512_fnmadd_ps(qf, _mm512_set1_ps(4.83751297e-4f), r);
    r        = _mm512_fnmadd_ps(qf, _mm512_set1_ps(7.54978995e-8f), r);

    const __m512 r2 = _mm512_mul_ps(r, r);
    const __m512 r3 = _mm512_mul_ps(r2, r);

    __m512 ps = _mm512_set1_ps(-1.95152959e-4f);
    ps = _mm512_fmadd_ps(ps, r2, _mm512_set1_ps(8.33216087e-3f));
    ps = _mm512_fmadd_ps(ps, r2, _mm512_set1_ps(-1.66666546e-1f));
    const __m512 s_val = _mm512_fmadd_ps(ps, r3, r);

    __m512 pc = _mm512_set1_ps(-1.38873163e-3f);
    pc = _mm512_fmadd_ps(pc, r2, _mm512_set1_ps(4.16666457e-2f));
    pc = _mm512_fmadd_ps(pc, r2, _mm512_set1_ps(-5.00000000e-1f));
    const __m512 c_val = _mm512_fmadd_ps(pc, r2, _mm512_set1_ps(1.0f));

    const __mmask16 swap_m  = _mm512_test_epi32_mask(qi, _mm512_set1_epi32(1));
    const __m512    sin_raw = _mm512_mask_blend_ps(swap_m, s_val, c_val);
    const __m512    cos_raw = _mm512_mask_blend_ps(swap_m, c_val, s_val);

    const __m512i sin_sign = _mm512_slli_epi32(_mm512_and_si512(qi, _mm512_set1_epi32(2)), 30);
    const __m512i cos_sign = _mm512_slli_epi32(
        _mm512_and_si512(_mm512_add_epi32(qi, _mm512_set1_epi32(1)), _mm512_set1_epi32(2)), 30);

    out_sin = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(sin_raw), sin_sign));
    out_cos = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(cos_raw), cos_sign));
}

__m512 FastAtan2_AVX512(__m512 y, __m512 x) noexcept {
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i sgn_mask = _mm512_set1_epi32(static_cast<int>(0x80000000u));
    const __m512  ay       = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(y), abs_mask));
    const __m512  ax       = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x), abs_mask));
    const __mmask16 swap_m = _mm512_cmp_ps_mask(ay, ax, _CMP_GT_OQ);

    const __m512 num = _mm512_mask_blend_ps(swap_m, ay, ax);
    const __m512 den = _mm512_max_ps(_mm512_mask_blend_ps(swap_m, ax, ay), _mm512_set1_ps(1e-12f));
    const __m512 z   = _mm512_div_ps(num, den);
    const __m512 z2  = _mm512_mul_ps(z, z);

    __m512 p = _mm512_fmadd_ps(_mm512_set1_ps(-0.0464964749f), z2, _mm512_set1_ps(0.15931422f));
    p = _mm512_fmadd_ps(p, z2, _mm512_set1_ps(-0.327622764f));
    p = _mm512_fmadd_ps(_mm512_mul_ps(p, z2), z, z);

    p = _mm512_mask_sub_ps(p, swap_m, _mm512_set1_ps(kHalfPi), p);
    const __mmask16 neg_x = _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_LT_OQ);
    p = _mm512_mask_sub_ps(p, neg_x, _mm512_set1_ps(kPi), p);
    return _mm512_castsi512_ps(
        _mm512_or_si512(_mm512_castps_si512(p), _mm512_and_si512(_mm512_castps_si512(y), sgn_mask)));
}

__m512 FastAcos01_AVX512(__m512 x) noexcept {
    const __m512 zero = _mm512_setzero_ps();
    const __m512 one  = _mm512_set1_ps(1.0f);
    x = _mm512_min_ps(_mm512_max_ps(x, zero), one);

    __m512 p = _mm512_set1_ps(-0.0187293f);
    p = _mm512_fmadd_ps(p, x, _mm512_set1_ps(0.0742610f));
    p = _mm512_fmadd_ps(p, x, _mm512_set1_ps(-0.2121144f));
    p = _mm512_fmadd_ps(p, x, _mm512_set1_ps(1.5707288f));
    return _mm512_mul_ps(_mm512_sqrt_ps(_mm512_max_ps(_mm512_sub_ps(one, x), zero)), p);
}

void EvalAirfoilPolar360_AVX512(
    __m512 alpha_rad,
    __m512 reynolds,
    const Polar360Params& p,
    __m512& out_CL,
    __m512& out_CD,
    __m512& out_CM) noexcept
{
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i sgn_mask = _mm512_set1_epi32(static_cast<int>(0x80000000u));
    const __m512  pi       = _mm512_set1_ps(kPi);
    const __m512  half_pi  = _mm512_set1_ps(kHalfPi);
    const __m512  two_pi   = _mm512_set1_ps(kTwoPi);
    const __m512  one      = _mm512_set1_ps(1.0f);

    // Sanitize NaN/Inf alpha_rad -> 0.0f before range reduction
    const __m512 abs_in = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(alpha_rad), abs_mask));
    const __mmask16 a_finite = _mm512_cmp_ps_mask(abs_in, _mm512_set1_ps(1e6f), _CMP_LT_OQ);
    const __m512 alpha_safe  = _mm512_maskz_mov_ps(a_finite, alpha_rad);

    __m512 a = _mm512_sub_ps(alpha_safe, _mm512_set1_ps(p.alpha0_rad));
    a = _mm512_fnmadd_ps(
        _mm512_roundscale_ps(_mm512_mul_ps(a, _mm512_set1_ps(kInvTwoPi)), _MM_FROUND_TO_NEAREST_INT),
        two_pi, a);

    const __m512 abs_a   = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(a), abs_mask));
    const __m512 tilde_a = _mm512_min_ps(abs_a, _mm512_sub_ps(pi, abs_a));

    const __mmask16 is_rev = _mm512_cmp_ps_mask(abs_a, half_pi, _CMP_GT_OQ);
    const __m512    sgn_pi = _mm512_castsi512_ps(
        _mm512_or_si512(_mm512_castps_si512(pi), _mm512_and_si512(_mm512_castps_si512(a), sgn_mask)));
    const __m512 s_att = _mm512_mask_sub_ps(a, is_rev, a, sgn_pi);

    const __m512 rev_sig = _mm512_div_ps(
        one, _mm512_add_ps(one, FastExp_AVX512(_mm512_mul_ps(_mm512_set1_ps(-12.0f), _mm512_sub_ps(abs_a, half_pi)))));
    const __m512 eta_rev = _mm512_fnmadd_ps(_mm512_set1_ps(1.0f - p.reverse_lift_factor), rev_sig, one);

    const __m512 re_c     = _mm512_min_ps(_mm512_max_ps(reynolds, _mm512_set1_ps(4000.0f)), _mm512_set1_ps(2000000.0f));
    const __m512 ln_re    = FastLog_AVX512(re_c);
    const __m512 ln_ratio = _mm512_sub_ps(ln_re, _mm512_set1_ps(p.ln_re_ref));

    const __m512 cl_alpha = _mm512_mul_ps(
        two_pi,
        _mm512_fnmadd_ps(_mm512_set1_ps(1.85f), FastExp_AVX512(_mm512_mul_ps(_mm512_set1_ps(-0.40f), ln_re)), one));
    const __m512 alpha_s = _mm512_min_ps(
        _mm512_max_ps(_mm512_mul_ps(_mm512_set1_ps(p.alpha_s_ref_rad),
                                    FastExp_AVX512(_mm512_mul_ps(_mm512_set1_ps(0.12f), ln_ratio))),
                      _mm512_set1_ps(0.10f)),
        _mm512_set1_ps(0.45f));
    const __m512 cd0 = _mm512_mul_ps(_mm512_set1_ps(p.cd0_ref),
                                     _mm512_sqrt_ps(_mm512_div_ps(_mm512_set1_ps(p.re_ref), re_c)));
    const __m512 k_bub_scale = _mm512_min_ps(
        _mm512_max_ps(FastExp_AVX512(_mm512_mul_ps(_mm512_set1_ps(-0.35f), ln_ratio)), _mm512_set1_ps(0.35f)),
        _mm512_set1_ps(3.0f));
    const __m512 k_bub = _mm512_mul_ps(_mm512_set1_ps(p.k_bubble_ref), k_bub_scale);

    const __m512 v_csep  = _mm512_set1_ps(p.c_sep_stall);
    const __m512 cl_s    = _mm512_mul_ps(_mm512_mul_ps(cl_alpha, alpha_s), _mm512_set1_ps(1.0f - p.c_sep_stall));
    const __m512 cd0_dir = _mm512_mul_ps(cd0, _mm512_fmadd_ps(_mm512_set1_ps(0.35f), rev_sig, one));
    const __m512 cd_s    = _mm512_fmadd_ps(k_bub, _mm512_mul_ps(cl_s, cl_s), cd0_dir);

    const __m512 as2    = _mm512_mul_ps(alpha_s, alpha_s);
    const __m512 sin_as = _mm512_mul_ps(alpha_s,
        _mm512_fnmadd_ps(as2, _mm512_fnmadd_ps(as2, _mm512_set1_ps(1.0f / 120.0f), _mm512_set1_ps(1.0f / 6.0f)), one));
    const __m512 cos_as = _mm512_fnmadd_ps(as2,
        _mm512_fnmadd_ps(as2, _mm512_set1_ps(1.0f / 24.0f), _mm512_set1_ps(0.5f)), one);

    const __m512 B1 = _mm512_set1_ps(p.cd_max);
    const __m512 A1 = _mm512_set1_ps(0.5f * p.cd_max);
    const __m512 A2 = _mm512_div_ps(
        _mm512_mul_ps(_mm512_fnmadd_ps(B1, _mm512_mul_ps(sin_as, cos_as), cl_s), sin_as),
        _mm512_mul_ps(cos_as, cos_as));
    const __m512 B2 = _mm512_div_ps(_mm512_fnmadd_ps(B1, _mm512_mul_ps(sin_as, sin_as), cd_s), cos_as);

    const __m512 u_st    = _mm512_div_ps(tilde_a, alpha_s);
    const __m512 u2      = _mm512_mul_ps(u_st, u_st);
    const __m512 sep_fac = _mm512_fnmadd_ps(v_csep, _mm512_div_ps(_mm512_add_ps(u2, u2), _mm512_add_ps(one, u2)), one);
    const __m512 cl_att  = _mm512_mul_ps(_mm512_mul_ps(eta_rev, cl_alpha), _mm512_mul_ps(s_att, sep_fac));
    const __m512 cl_mag  = _mm512_mul_ps(cl_alpha, _mm512_mul_ps(tilde_a, sep_fac));
    const __m512 cd_att  = _mm512_fmadd_ps(k_bub, _mm512_mul_ps(cl_mag, cl_mag), cd0_dir);

    __m512 sin_a, cos_a;
    FastSinCos_AVX512(a, sin_a, cos_a);
    const __m512 sin_t    = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(sin_a), abs_mask));
    const __m512 cos_t    = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(cos_a), abs_mask));
    const __m512 sin_2t   = _mm512_mul_ps(_mm512_set1_ps(2.0f), _mm512_mul_ps(sin_t, cos_t));
    const __m512 sin_safe = _mm512_max_ps(sin_t, _mm512_mul_ps(_mm512_set1_ps(0.25f), sin_as));
    const __m512 cl_vc    = _mm512_fmadd_ps(A1, sin_2t, _mm512_div_ps(_mm512_mul_ps(A2, _mm512_mul_ps(cos_t, cos_t)), sin_safe));
    const __m512 cd_vc    = _mm512_fmadd_ps(B1, _mm512_mul_ps(sin_t, sin_t), _mm512_mul_ps(B2, cos_t));

    const __m512 w_sig = _mm512_div_ps(
        one, _mm512_add_ps(one, FastExp_AVX512(_mm512_mul_ps(_mm512_set1_ps(-p.stall_blend_k),
                                                             _mm512_sub_ps(tilde_a, alpha_s)))));
    const __m512 t_gate = _mm512_min_ps(
        _mm512_max_ps(_mm512_div_ps(tilde_a, _mm512_mul_ps(_mm512_set1_ps(0.5f), alpha_s)), _mm512_setzero_ps()),
        one);
    const __m512 g_gate = _mm512_mul_ps(_mm512_mul_ps(t_gate, t_gate),
                                        _mm512_fnmadd_ps(_mm512_set1_ps(2.0f), t_gate, _mm512_set1_ps(3.0f)));
    const __m512 w      = _mm512_mul_ps(g_gate, w_sig);
    const __m512 one_mw = _mm512_sub_ps(one, w);

    const __m512 sgn_cl = _mm512_castsi512_ps(
        _mm512_or_si512(_mm512_castps_si512(one), _mm512_and_si512(_mm512_castps_si512(s_att), sgn_mask)));
    const __m512 cl = _mm512_fmadd_ps(one_mw, cl_att, _mm512_mul_ps(w, _mm512_mul_ps(eta_rev, _mm512_mul_ps(sgn_cl, cl_vc))));
    const __m512 cd = _mm512_max_ps(_mm512_set1_ps(0.004f), _mm512_fmadd_ps(one_mw, cd_att, _mm512_mul_ps(w, cd_vc)));

    const __m512 cn = _mm512_fmadd_ps(cl, cos_a, _mm512_mul_ps(cd, sin_a));
    const __m512 cm = _mm512_fnmadd_ps(
        _mm512_mul_ps(_mm512_set1_ps(0.25f), _mm512_sub_ps(one, cos_a)),
        cn,
        _mm512_mul_ps(_mm512_mul_ps(one_mw, _mm512_set1_ps(p.cm0)), cos_a));

    out_CL = cl;
    out_CD = cd;
    out_CM = cm;
}

void EvalAirfoilPolar360_AVX512(
    __m512 alpha_rad,
    __m512 reynolds,
    float aspect_ratio,
    __m512& out_CL,
    __m512& out_CD,
    __m512& out_CM) noexcept
{
    PolarPresetId id = PolarPresetId::Triblade51In;
    if (aspect_ratio < 4.0f) {
        id = PolarPresetId::Whoop31to40mm;
    } else if (aspect_ratio < 5.2f) {
        id = PolarPresetId::Freestyle35In;
    }
    const Polar360Params p = MakePolarPreset(id);
    EvalAirfoilPolar360_AVX512(alpha_rad, reynolds, p, out_CL, out_CD, out_CM);
}
#endif // __AVX512F__

void EvalAirfoilPolar360_Batch16(
    const float* alpha_rad,
    const float* reynolds,
    const Polar360Params& p,
    float* out_CL,
    float* out_CD,
    float* out_CM) noexcept
{
#if defined(__AVX512F__)
    __m512 cl, cd, cm;
    EvalAirfoilPolar360_AVX512(_mm512_loadu_ps(alpha_rad), _mm512_loadu_ps(reynolds), p, cl, cd, cm);
    _mm512_storeu_ps(out_CL, cl);
    _mm512_storeu_ps(out_CD, cd);
    _mm512_storeu_ps(out_CM, cm);
#elif defined(__AVX2__) && defined(__FMA__)
    for (int half = 0; half < 16; half += 8) {
        __m256 cl, cd, cm;
        EvalAirfoilPolar360_AVX2(_mm256_loadu_ps(alpha_rad + half), _mm256_loadu_ps(reynolds + half), p, cl, cd, cm);
        _mm256_storeu_ps(out_CL + half, cl);
        _mm256_storeu_ps(out_CD + half, cd);
        _mm256_storeu_ps(out_CM + half, cm);
    }
#else
    EvalAirfoilPolar360_Batch16_Scalar(alpha_rad, reynolds, p, out_CL, out_CD, out_CM);
#endif
}

} // namespace fpv::aero
