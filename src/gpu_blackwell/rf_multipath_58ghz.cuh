// SPDX-License-Identifier: GPL-3.0-or-later
// Volumetric 5.800 GHz (lambda = 0.051688 m) ITU-R P.2040-3 Multipath RF Solver:
// - Exact 8-material Table 3 complex permittivity eps_r = eps'_r - j * eps''_r
// - Complex Fresnel perpendicular/parallel & RHCP/LHCP co-sense (Gamma_same) /
//   cross-sense (Gamma_opp) Brewster flip + Antenna Axial Ratio Jones weights
// - Interior slab attenuation alpha_np & Fresnel-Kirchhoff single knife-edge L_KE_dB
// - 33-ray CUDA solver over SdfMaterialBrick Morton hash + 512x512 RGBA16F link map
#pragma once

#include "green_context.h"
#include "libfpv_hetero/gpu_types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace fpv::gpu {

// =============================================================================
// 5.800 GHz Physical Constants (ITU-R P.2040-3)
// =============================================================================
inline constexpr double kRfSpeedOfLightMps   = 299792458.0;
inline constexpr double kRfVacuumPermittivity = 8.8541878128e-12; // F/m
inline constexpr double kRfDefaultFreqGHz    = 5.800;
inline constexpr double kRfDefaultFreqHz     = 5.800e9;
inline constexpr double kRfDefaultLambdaM       = kRfSpeedOfLightMps / kRfDefaultFreqHz; // 0.0516883548 m
inline constexpr double kRfNpToDb               = 8.685889638065036553; // 20 / ln(10)
inline constexpr double kRfPi                   = 3.14159265358979323846;
inline constexpr double kRfCloverleafNullDbAnt  = -5.0; // -5.0 dB per antenna => -10.0 dB combined overhead/underneath null

// =============================================================================
// Compact Host+Device Complex Number (double for exact Fresnel/PEC stability)
// =============================================================================
struct ComplexD {
    double re;
    double im;

    __host__ __device__ constexpr ComplexD operator+(const ComplexD& o) const noexcept { return {re + o.re, im + o.im}; }
    __host__ __device__ constexpr ComplexD operator-(const ComplexD& o) const noexcept { return {re - o.re, im - o.im}; }
    __host__ __device__ constexpr ComplexD operator*(double s) const noexcept { return {re * s, im * s}; }
    __host__ __device__ constexpr ComplexD operator*(const ComplexD& o) const noexcept {
        return {re * o.re - im * o.im, re * o.im + im * o.re};
    }

    // Overflow-safe complex division (Smith's scaling for high-sigma PEC metal)
    __host__ __device__ inline ComplexD operator/(const ComplexD& o) const noexcept {
        const double abs_re = fabs(o.re);
        const double abs_im = fabs(o.im);
        if (abs_re >= abs_im) {
            if (abs_re == 0.0) return {0.0, 0.0};
            const double r = o.im / o.re;
            const double denom = o.re + o.im * r;
            return {(re + im * r) / denom, (im - re * r) / denom};
        } else {
            const double r = o.re / o.im;
            const double denom = o.im + o.re * r;
            return {(re * r + im) / denom, (im * r - re) / denom};
        }
    }

    __host__ __device__ inline double abs() const noexcept {
        const double a = fabs(re);
        const double b = fabs(im);
        const double hi = (a >= b) ? a : b;
        const double lo = (a >= b) ? b : a;
        if (hi == 0.0) return 0.0;
        const double r = lo / hi;
        return hi * sqrt(1.0 + r * r);
    }

    __host__ __device__ inline double normSq() const noexcept {
        return re * re + im * im;
    }
};

// Principal complex square root with Re(sqrt(z)) >= 0 (and Im <= 0 for Quadrant IV lossy media)
__host__ __device__ inline ComplexD ComplexSqrt(ComplexD z) noexcept {
    const double r = z.abs();
    if (r == 0.0) return {0.0, 0.0};
    if (z.re >= 0.0) {
        const double u = sqrt(0.5 * (r + z.re));
        const double v = (u > 0.0) ? (0.5 * z.im / u) : 0.0;
        return {u, v};
    } else {
        const double v_mag = sqrt(0.5 * (r - z.re));
        const double v = (z.im >= 0.0) ? v_mag : -v_mag;
        const double u = (v != 0.0) ? (0.5 * z.im / v) : 0.0;
        return {fabs(u), v};
    }
}

// =============================================================================
// ITU-R P.2040-3 Table 3 Material Parameters & Complex Permittivity Evaluator
// =============================================================================
struct ItuMaterialCoeffs {
    double a;
    double b;
    double c;
    double d;
};

// Indexed directly by static_cast<uint8_t>(ItuMaterialId) in [0..8]
inline constexpr ItuMaterialCoeffs kItuP2040Table3[9] = {
    { 1.00,  0.0, 0.0,    0.0000 }, // 0: Air
    { 5.24,  0.0, 0.0462, 0.7822 }, // 1: Concrete
    { 3.91,  0.0, 0.0238, 0.1600 }, // 2: Brick
    { 2.73,  0.0, 0.0085, 0.9395 }, // 3: Plasterboard
    { 1.99,  0.0, 0.0047, 1.0718 }, // 4: Wood / Foliage
    { 6.31,  0.0, 0.0036, 1.3394 }, // 5: Glass
    { 1.00,  0.0, 1.0e7,  0.0000 }, // 6: Metal (PEC approx)
    { 15.0, -0.1, 0.0350, 1.6300 }, // 7: Medium Dry Ground
    { 30.0, -0.4, 0.1500, 1.3000 }  // 8: Wet Ground
};

struct ItuMaterialProps {
    double   eps_r_real;  // eps'_r = a * f_GHz^b
    double   sigma_s_m;   // sigma  = c * f_GHz^d [S/m]
    double   eps_r_imag;  // eps''_r = sigma / (2 * pi * f_c * eps_0)
    double   alpha_np_m;  // Interior slab attenuation constant [Np/m]
    ComplexD eps_r;       // eps'_r - j * eps''_r
};

__host__ __device__ inline ItuMaterialCoeffs GetItuP2040Coeffs(uint8_t mat_id) noexcept {
    switch (mat_id) {
        case 0u: return { 1.00,  0.0, 0.0,    0.0000 }; // Air
        case 1u: return { 5.24,  0.0, 0.0462, 0.7822 }; // Concrete
        case 2u: return { 3.91,  0.0, 0.0238, 0.1600 }; // Brick
        case 3u: return { 2.73,  0.0, 0.0085, 0.9395 }; // Plasterboard
        case 4u: return { 1.99,  0.0, 0.0047, 1.0718 }; // Wood / Foliage
        case 5u: return { 6.31,  0.0, 0.0036, 1.3394 }; // Glass
        case 6u: return { 1.00,  0.0, 1.0e7,  0.0000 }; // Metal (PEC approx)
        case 7u: return { 15.0, -0.1, 0.0350, 1.6300 }; // Medium Dry Ground
        case 8u: return { 30.0, -0.4, 0.1500, 1.3000 }; // Wet Ground
        default: return { 5.24,  0.0, 0.0462, 0.7822 }; // Concrete fallback
    }
}

__host__ __device__ inline ItuMaterialProps EvalItuMaterial58GHz(
    uint8_t mat_id, double freq_ghz = kRfDefaultFreqGHz) noexcept
{
    const uint8_t clamped = (mat_id <= 8u) ? mat_id : 1u;
    const ItuMaterialCoeffs coeff = GetItuP2040Coeffs(clamped);

    const double f_ghz = (freq_ghz > 0.1) ? freq_ghz : kRfDefaultFreqGHz;
    const double f_hz  = f_ghz * 1.0e9;
    const double lambda_m = kRfSpeedOfLightMps / f_hz;

    const double eps_re = (coeff.b == 0.0) ? coeff.a : (coeff.a * pow(f_ghz, coeff.b));
    const double sigma  = (coeff.c == 0.0) ? 0.0 : ((coeff.d == 0.0) ? coeff.c : (coeff.c * pow(f_ghz, coeff.d)));
    const double eps_im = sigma / (2.0 * kRfPi * f_hz * kRfVacuumPermittivity);

    const ComplexD eps_c{eps_re, -eps_im};
    const ComplexD n_c = ComplexSqrt(eps_c);
    const double alpha_np = (2.0 * kRfPi / lambda_m) * fabs(n_c.im);

    return ItuMaterialProps{eps_re, sigma, eps_im, alpha_np, eps_c};
}

// =============================================================================
// Complex Fresnel Reflection (Linear R_perp, R_para & Circular Gamma_same/opp)
// =============================================================================
struct FresnelCircularResult {
    ComplexD r_perp;      // TE / s-pol reflection
    ComplexD r_para;      // TM / p-pol reflection
    ComplexD gamma_same;  // Co-sense circular reflection: 0.5 * (R_perp + R_para)
    ComplexD gamma_opp;   // Cross-sense circular reflection: 0.5 * (R_perp - R_para) (RHCP <-> LHCP flip!)
};

__host__ __device__ inline FresnelCircularResult ComputeFresnelCircular(
    ComplexD eps_r, double cos_theta_i) noexcept
{
    const double c = fmin(fmax(cos_theta_i, 0.0), 1.0);
    const double sin2 = fmax(0.0, 1.0 - c * c);

    // zeta = sqrt(eps_r - sin^2(theta_i))
    const ComplexD zeta = ComplexSqrt({eps_r.re - sin2, eps_r.im});
    const ComplexD c_c{c, 0.0};
    const ComplexD eps_c_cos = eps_r * c;

    // R_perp = (cos(theta_i) - zeta) / (cos(theta_i) + zeta)
    const ComplexD r_perp = (c_c - zeta) / (c_c + zeta);
    // R_para = (eps_r * cos(theta_i) - zeta) / (eps_r * cos(theta_i) + zeta)
    const ComplexD r_para = (eps_c_cos - zeta) / (eps_c_cos + zeta);

    // Circular polarization decomposition:
    // Gamma_same = 0.5 * (R_perp + R_para), Gamma_opp = 0.5 * (R_perp - R_para)
    const ComplexD gamma_same = (r_perp + r_para) * 0.5;
    const ComplexD gamma_opp  = (r_perp - r_para) * 0.5;

    return FresnelCircularResult{r_perp, r_para, gamma_same, gamma_opp};
}

// Normal-incidence reflection magnitude |R(0)| and 20*log10(|R(0)|) [dB]
__host__ __device__ inline double ComputeNormalReflectionMag(uint8_t mat_id, double freq_ghz = kRfDefaultFreqGHz) noexcept {
    const ItuMaterialProps props = EvalItuMaterial58GHz(mat_id, freq_ghz);
    const FresnelCircularResult f = ComputeFresnelCircular(props.eps_r, 1.0);
    return f.r_perp.abs();
}

__host__ __device__ inline double ComputeNormalReflectionDb(uint8_t mat_id, double freq_ghz = kRfDefaultFreqGHz) noexcept {
    const double mag = ComputeNormalReflectionMag(mat_id, freq_ghz);
    return (mag > 1e-15) ? (20.0 * log10(mag)) : -300.0;
}

// =============================================================================
// Antenna Circular Polarization Axial Ratio Jones Weights
// =============================================================================
struct CircularJonesWeights {
    double c_co; // Co-polar circular amplitude weight
    double c_x;  // Cross-polar circular leakage weight
};

// Converts antenna Axial Ratio [dB] (>= 0) into normalized Jones circular weights (|c_co|^2 + |c_x|^2 = 1)
__host__ __device__ inline CircularJonesWeights ComputeCircularJonesWeights(double axial_ratio_db) noexcept {
    const double ar_lin = pow(10.0, fmax(axial_ratio_db, 0.0) / 20.0);
    const double inv_norm = 1.0 / sqrt(2.0 * (ar_lin * ar_lin + 1.0));
    return {(ar_lin + 1.0) * inv_norm, (ar_lin - 1.0) * inv_norm};
}

// Complex scalar polarization transfer for 0 (LOS), 1, or 2 specular reflections (same nominal CP sense TX/RX)
__host__ __device__ inline ComplexD EvalCircularJonesLOS(
    CircularJonesWeights tx, CircularJonesWeights rx, bool same_sense = true) noexcept
{
    const double g = same_sense ? (rx.c_co * tx.c_co + rx.c_x * tx.c_x)
                                : (rx.c_co * tx.c_x  + rx.c_x * tx.c_co);
    return {g, 0.0};
}

__host__ __device__ inline ComplexD EvalCircularJones1Bounce(
    CircularJonesWeights tx, CircularJonesWeights rx,
    ComplexD gamma_same, ComplexD gamma_opp, bool same_sense = true) noexcept
{
    // After 1 reflection, circular basis undergoes M = [[gamma_same, gamma_opp], [gamma_opp, gamma_same]]
    const double w_same = same_sense ? (rx.c_co * tx.c_co + rx.c_x * tx.c_x)
                                     : (rx.c_co * tx.c_x  + rx.c_x * tx.c_co);
    const double w_opp  = same_sense ? (rx.c_co * tx.c_x  + rx.c_x * tx.c_co)
                                     : (rx.c_co * tx.c_co + rx.c_x * tx.c_x);
    return gamma_same * w_same + gamma_opp * w_opp;
}

__host__ __device__ inline ComplexD EvalCircularJones2Bounce(
    CircularJonesWeights tx, CircularJonesWeights rx,
    ComplexD gs1, ComplexD go1, ComplexD gs2, ComplexD go2, bool same_sense = true) noexcept
{
    // Two reflections: M2 * M1 has diagonal (gs2*gs1 + go2*go1) and off-diagonal (gs2*go1 + go2*gs1)
    // Note: double flip RHCP -> LHCP -> RHCP brings go2*go1 back into co-polar channel!
    const ComplexD gs_eff = gs2 * gs1 + go2 * go1;
    const ComplexD go_eff = gs2 * go1 + go2 * gs1;
    return EvalCircularJones1Bounce(tx, rx, gs_eff, go_eff, same_sense);
}

// =============================================================================
// Cloverleaf / Lollipop / Half-Wave Dipole Toroidal Antenna Elevation Pattern
// Produces 0.0 dB peak gain in the equatorial plane (ray perpendicular to axis)
// and a smooth ~-5.0 dB toroidal polar null per antenna along +/- ant_axis
// (~-10.0 dB combined TX+RX null when drone is directly overhead or underneath).
// =============================================================================
__host__ __device__ inline double EvalCloverleafElevationGainPow(
    Vec3f ray_dir, Vec3f ant_axis) noexcept
{
    const double r_sq = static_cast<double>(ray_dir.x) * static_cast<double>(ray_dir.x)
                      + static_cast<double>(ray_dir.y) * static_cast<double>(ray_dir.y)
                      + static_cast<double>(ray_dir.z) * static_cast<double>(ray_dir.z);
    if (!(r_sq > 1.0e-12)) return 1.0;
    const double inv_r = 1.0 / sqrt(r_sq);

    double ax = static_cast<double>(ant_axis.x);
    double ay = static_cast<double>(ant_axis.y);
    double az = static_cast<double>(ant_axis.z);
    const double a_sq = ax * ax + ay * ay + az * az;
    if (!(a_sq > 1.0e-12)) {
        ax = 0.0; ay = 0.0; az = 1.0; // Default vertical mast (+Z)
    } else {
        const double inv_a = 1.0 / sqrt(a_sq);
        ax *= inv_a; ay *= inv_a; az *= inv_a;
    }

    const double cos_theta = fmin(1.0, fabs(
        (static_cast<double>(ray_dir.x) * inv_r) * ax +
        (static_cast<double>(ray_dir.y) * inv_r) * ay +
        (static_cast<double>(ray_dir.z) * inv_r) * az));
    const double sin2_theta = fmax(0.0, 1.0 - cos_theta * cos_theta);

    // Exact half-wave dipole normalized E-field squared: [cos((pi/2)*cos(theta)) / sin(theta)]^2
    double e_dip_sq = 0.0;
    if (sin2_theta > 1.0e-8) {
        const double e_dip = cos(0.5 * kRfPi * cos_theta) / sqrt(sin2_theta);
        e_dip_sq = fmin(1.0, e_dip * e_dip);
    }

    // Physical cloverleaf/lollipop cross-coupled axial floor: 10^(-5.0 / 10) = 0.316227766
    const double g_min = pow(10.0, kRfCloverleafNullDbAnt / 10.0);
    return g_min + (1.0 - g_min) * e_dip_sq;
}

__host__ __device__ inline double EvalCloverleafElevationGainAmp(
    Vec3f ray_dir, Vec3f ant_axis) noexcept
{
    return sqrt(EvalCloverleafElevationGainPow(ray_dir, ant_axis));
}

// =============================================================================
// Fresnel-Kirchhoff Single Knife-Edge Diffraction (ITU-R P.526 / Architecture 6.1)
// =============================================================================
__host__ __device__ inline double ComputeFresnelDiffractionParamV(
    double h_clear_m, double s_m, double chord_d_m, double lambda_m = kRfDefaultLambdaM) noexcept
{
    if (s_m <= 1e-6 || (chord_d_m - s_m) <= 1e-6 || lambda_m <= 0.0) return -10.0;
    const double factor = sqrt((2.0 / lambda_m) * (1.0 / s_m + 1.0 / (chord_d_m - s_m)));
    return -h_clear_m * factor;
}

__host__ __device__ inline double ComputeKnifeEdgeLossDb(double v_max) noexcept {
    if (v_max <= -0.78) return 0.0;
    const double dv = v_max - 0.1;
    return 6.9 + 20.0 * log10(sqrt(dv * dv + 1.0) + dv);
}

// =============================================================================
// GPU Launchers for 33-Ray Multipath RF Solver & 512x512 RGBA16F Link Map
// (Implemented in rf_multipath_58ghz.cu)
// =============================================================================
cudaError_t LaunchSolveMultipath58GHz(
    LbmGreenEngine& eng,
    bool            update_link_map_512,
    cudaStream_t    stream);

} // namespace fpv::gpu
