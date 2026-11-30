// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// Copyright (c) 2026 RealDrone-FPV (libfpv-hetero)

#include "farassat1a.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace fpv::audio {

namespace {

constexpr float  kInvFourPi    = 1.0f / (4.0f * fpv::kPiF);
constexpr float  kDt64kF       = static_cast<float>(fpv::kMasterPhysicsDt);
constexpr float  kInvDt64kF    = static_cast<float>(fpv::kMasterPhysicsHz);
constexpr double kDt64kD       = fpv::kMasterPhysicsDt;
constexpr float  kRateRatio    = static_cast<float>(kOutputRateHz / kSourceRateHz); // 0.75f exact
constexpr std::uint64_t kCausalGuardFrames = 6ULL;

inline std::uint64_t NextRng(std::uint64_t& s) noexcept {
    std::uint64_t x = s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    s = x;
    return x * 2685821657736338717ULL;
}

inline float NextWhiteNoise(std::uint64_t& s) noexcept {
    const std::uint32_t u = static_cast<std::uint32_t>(NextRng(s) >> 40);
    return static_cast<float>(u) * (2.0f / 16777216.0f) - 1.0f;
}

// 4-tap cubic Lagrange forward-splat into a 65,536-sample circular ring buffer
inline void Splat4TapLagrange(
    float* ring,
    double arrival_sample_48k,
    float weighted_pressure_pa,
    std::uint64_t read_cursor_48k,
    std::uint64_t& accepted,
    std::uint64_t& dropped) noexcept
{
    if (!std::isfinite(weighted_pressure_pa) || !std::isfinite(arrival_sample_48k) || arrival_sample_48k < 1.0) {
        dropped++;
        return;
    }

    const std::uint64_t i0 = static_cast<std::uint64_t>(std::floor(arrival_sample_48k));
    // Protect against writing behind the drain cursor or wrapping around past ring capacity
    if (i0 < read_cursor_48k + 1ULL || i0 >= read_cursor_48k + static_cast<std::uint64_t>(kAudioRingSize - 4u)) {
        dropped++;
        return;
    }

    const float u   = static_cast<float>(arrival_sample_48k - static_cast<double>(i0));
    const float um1 = u - 1.0f;
    const float um2 = u - 2.0f;
    const float up1 = u + 1.0f;

    const float h_m1 = (-1.0f / 6.0f) * u   * um1 * um2;
    const float h_0  = ( 0.5f)        * up1 * um1 * um2;
    const float h_p1 = (-0.5f)        * up1 * u   * um2;
    const float h_p2 = ( 1.0f / 6.0f) * up1 * u   * um1;

    ring[(i0 - 1ULL) & kAudioRingMask] += h_m1 * weighted_pressure_pa;
    ring[(i0)        & kAudioRingMask] += h_0  * weighted_pressure_pa;
    ring[(i0 + 1ULL) & kAudioRingMask] += h_p1 * weighted_pressure_pa;
    ring[(i0 + 2ULL) & kAudioRingMask] += h_p2 * weighted_pressure_pa;
    accepted++;
}

// 16-station aligned SoA workspace for a single blade's world-frame dipoles
struct alignas(64) BladeDipoleSoA16 {
    alignas(64) float yx[16], yy[16], yz[16];
    alignas(64) float Fx[16], Fy[16], Fz[16];
    alignas(64) float dFx[16], dFy[16], dFz[16];
    alignas(64) float Mx[16], My[16], Mz[16];
    alignas(64) float dMx[16], dMy[16], dMz[16];
    alignas(64) float M2[16];
    alignas(64) float FdotM[16];
};

// Scalar 16-station Farassat 1A evaluation for one observer point
#if !defined(__AVX512F__) && !(defined(__AVX2__) && defined(__FMA__))
void EvalFarassat16_Scalar(
    const BladeDipoleSoA16& d,
    const fpv::Vec3f& obs_pos,
    float inv_c0,
    float r_min,
    float gain_scale,
    float out_weight_pa[16],
    float out_delay_s[16]) noexcept
{
    for (int i = 0; i < 16; ++i) {
        const float rx   = obs_pos.x - d.yx[i];
        const float ry   = obs_pos.y - d.yy[i];
        const float rz   = obs_pos.z - d.yz[i];
        const float r2   = std::max(rx * rx + ry * ry + rz * rz, r_min * r_min);
        const float r    = std::sqrt(r2);
        const float inv_r = 1.0f / r;
        const float rhat_x = rx * inv_r;
        const float rhat_y = ry * inv_r;
        const float rhat_z = rz * inv_r;

        const float Mr     = std::clamp(d.Mx[i] * rhat_x + d.My[i] * rhat_y + d.Mz[i] * rhat_z, -0.85f, 0.85f);
        const float D      = 1.0f - Mr;
        const float inv_D  = 1.0f / D;
        const float inv_D2 = inv_D * inv_D;
        const float inv_D3 = inv_D2 * inv_D;

        const float dF_r = d.dFx[i] * rhat_x + d.dFy[i] * rhat_y + d.dFz[i] * rhat_z;
        const float F_r  = d.Fx[i]  * rhat_x + d.Fy[i]  * rhat_y + d.Fz[i]  * rhat_z;
        const float dM_r = d.dMx[i] * rhat_x + d.dMy[i] * rhat_y + d.dMz[i] * rhat_z;

        const float inv_r2 = inv_r * inv_r;
        const float term1  = (dF_r * inv_c0 * inv_r) * inv_D2;
        const float term2  = (F_r * dM_r * inv_c0 * inv_r) * inv_D3;
        const float term3  = (F_r * (1.0f - d.M2[i]) * inv_r2) * inv_D3;
        const float term4  = (d.FdotM[i] * inv_r2) * inv_D2;

        const float A_kn = kInvFourPi * (term1 + term2 + term3 - term4);
        // Doppler Jacobian: A_kn * (dt_64k / dt_48k) * (1 - M_r) = A_kn * 0.75 * D
        out_weight_pa[i] = gain_scale * kRateRatio * D * A_kn;
        out_delay_s[i]   = r * inv_c0;
    }
}
#endif

#if !defined(__AVX512F__) && defined(__AVX2__) && defined(__FMA__)
void EvalFarassat16_AVX2(
    const BladeDipoleSoA16& d,
    const fpv::Vec3f& obs_pos,
    float inv_c0,
    float r_min,
    float gain_scale,
    float out_weight_pa[16],
    float out_delay_s[16]) noexcept
{
    const __m256 ox        = _mm256_set1_ps(obs_pos.x);
    const __m256 oy        = _mm256_set1_ps(obs_pos.y);
    const __m256 oz        = _mm256_set1_ps(obs_pos.z);
    const __m256 v_rmin2   = _mm256_set1_ps(r_min * r_min);
    const __m256 v_inv_c0  = _mm256_set1_ps(inv_c0);
    const __m256 v_one     = _mm256_set1_ps(1.0f);
    const __m256 v_mr_lo   = _mm256_set1_ps(-0.85f);
    const __m256 v_mr_hi   = _mm256_set1_ps(0.85f);
    const __m256 v_scale   = _mm256_set1_ps(gain_scale * kRateRatio * kInvFourPi);

    for (int half = 0; half < 16; half += 8) {
        const __m256 rx = _mm256_sub_ps(ox, _mm256_load_ps(d.yx + half));
        const __m256 ry = _mm256_sub_ps(oy, _mm256_load_ps(d.yy + half));
        const __m256 rz = _mm256_sub_ps(oz, _mm256_load_ps(d.yz + half));

        const __m256 r2    = _mm256_max_ps(_mm256_fmadd_ps(rx, rx, _mm256_fmadd_ps(ry, ry, _mm256_mul_ps(rz, rz))), v_rmin2);
        const __m256 r     = _mm256_sqrt_ps(r2);
        const __m256 inv_r = _mm256_div_ps(v_one, r);
        const __m256 rhatx = _mm256_mul_ps(rx, inv_r);
        const __m256 rhaty = _mm256_mul_ps(ry, inv_r);
        const __m256 rhatz = _mm256_mul_ps(rz, inv_r);

        __m256 Mr = _mm256_fmadd_ps(_mm256_load_ps(d.Mx + half), rhatx,
                    _mm256_fmadd_ps(_mm256_load_ps(d.My + half), rhaty,
                                    _mm256_mul_ps(_mm256_load_ps(d.Mz + half), rhatz)));
        Mr = _mm256_min_ps(_mm256_max_ps(Mr, v_mr_lo), v_mr_hi);

        const __m256 D      = _mm256_sub_ps(v_one, Mr);
        const __m256 inv_D  = _mm256_div_ps(v_one, D);
        const __m256 inv_D2 = _mm256_mul_ps(inv_D, inv_D);
        // Note: multiplying A_kn by D cancels one factor of inv_D:
        // D * inv_D2 = inv_D, D * inv_D3 = inv_D2!
        const __m256 dF_r = _mm256_fmadd_ps(_mm256_load_ps(d.dFx + half), rhatx,
                            _mm256_fmadd_ps(_mm256_load_ps(d.dFy + half), rhaty,
                                            _mm256_mul_ps(_mm256_load_ps(d.dFz + half), rhatz)));
        const __m256 F_r  = _mm256_fmadd_ps(_mm256_load_ps(d.Fx + half), rhatx,
                            _mm256_fmadd_ps(_mm256_load_ps(d.Fy + half), rhaty,
                                            _mm256_mul_ps(_mm256_load_ps(d.Fz + half), rhatz)));
        const __m256 dM_r = _mm256_fmadd_ps(_mm256_load_ps(d.dMx + half), rhatx,
                            _mm256_fmadd_ps(_mm256_load_ps(d.dMy + half), rhaty,
                                            _mm256_mul_ps(_mm256_load_ps(d.dMz + half), rhatz)));

        const __m256 inv_r2  = _mm256_mul_ps(inv_r, inv_r);
        const __m256 inv_c0r = _mm256_mul_ps(v_inv_c0, inv_r);

        const __m256 t1 = _mm256_mul_ps(_mm256_mul_ps(dF_r, inv_c0r), inv_D);
        const __m256 t2 = _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(F_r, dM_r), inv_c0r), inv_D2);
        const __m256 t3 = _mm256_mul_ps(_mm256_mul_ps(F_r, _mm256_sub_ps(v_one, _mm256_load_ps(d.M2 + half))),
                                        _mm256_mul_ps(inv_r2, inv_D2));
        const __m256 t4 = _mm256_mul_ps(_mm256_load_ps(d.FdotM + half), _mm256_mul_ps(inv_r2, inv_D));

        const __m256 W = _mm256_mul_ps(v_scale, _mm256_sub_ps(_mm256_add_ps(_mm256_add_ps(t1, t2), t3), t4));
        _mm256_storeu_ps(out_weight_pa + half, W);
        _mm256_storeu_ps(out_delay_s + half, _mm256_mul_ps(r, v_inv_c0));
    }
}
#endif

#if defined(__AVX512F__)
void EvalFarassat16_AVX512(
    const BladeDipoleSoA16& d,
    const fpv::Vec3f& obs_pos,
    float inv_c0,
    float r_min,
    float gain_scale,
    float out_weight_pa[16],
    float out_delay_s[16]) noexcept
{
    const __m512 ox       = _mm512_set1_ps(obs_pos.x);
    const __m512 oy       = _mm512_set1_ps(obs_pos.y);
    const __m512 oz       = _mm512_set1_ps(obs_pos.z);
    const __m512 v_rmin2  = _mm512_set1_ps(r_min * r_min);
    const __m512 v_inv_c0 = _mm512_set1_ps(inv_c0);
    const __m512 v_one    = _mm512_set1_ps(1.0f);
    const __m512 v_scale  = _mm512_set1_ps(gain_scale * kRateRatio * kInvFourPi);

    const __m512 rx = _mm512_sub_ps(ox, _mm512_load_ps(d.yx));
    const __m512 ry = _mm512_sub_ps(oy, _mm512_load_ps(d.yy));
    const __m512 rz = _mm512_sub_ps(oz, _mm512_load_ps(d.yz));

    const __m512 r2    = _mm512_max_ps(_mm512_fmadd_ps(rx, rx, _mm512_fmadd_ps(ry, ry, _mm512_mul_ps(rz, rz))), v_rmin2);
    const __m512 r     = _mm512_sqrt_ps(r2);
    const __m512 inv_r = _mm512_div_ps(v_one, r);
    const __m512 rhatx = _mm512_mul_ps(rx, inv_r);
    const __m512 rhaty = _mm512_mul_ps(ry, inv_r);
    const __m512 rhatz = _mm512_mul_ps(rz, inv_r);

    __m512 Mr = _mm512_fmadd_ps(_mm512_load_ps(d.Mx), rhatx,
                _mm512_fmadd_ps(_mm512_load_ps(d.My), rhaty,
                                _mm512_mul_ps(_mm512_load_ps(d.Mz), rhatz)));
    Mr = _mm512_min_ps(_mm512_max_ps(Mr, _mm512_set1_ps(-0.85f)), _mm512_set1_ps(0.85f));

    const __m512 D      = _mm512_sub_ps(v_one, Mr);
    const __m512 inv_D  = _mm512_div_ps(v_one, D);
    const __m512 inv_D2 = _mm512_mul_ps(inv_D, inv_D);

    const __m512 dF_r = _mm512_fmadd_ps(_mm512_load_ps(d.dFx), rhatx,
                        _mm512_fmadd_ps(_mm512_load_ps(d.dFy), rhaty,
                                        _mm512_mul_ps(_mm512_load_ps(d.dFz), rhatz)));
    const __m512 F_r  = _mm512_fmadd_ps(_mm512_load_ps(d.Fx), rhatx,
                        _mm512_fmadd_ps(_mm512_load_ps(d.Fy), rhaty,
                                        _mm512_mul_ps(_mm512_load_ps(d.Fz), rhatz)));
    const __m512 dM_r = _mm512_fmadd_ps(_mm512_load_ps(d.dMx), rhatx,
                        _mm512_fmadd_ps(_mm512_load_ps(d.dMy), rhaty,
                                        _mm512_mul_ps(_mm512_load_ps(d.dMz), rhatz)));

    const __m512 inv_r2  = _mm512_mul_ps(inv_r, inv_r);
    const __m512 inv_c0r = _mm512_mul_ps(v_inv_c0, inv_r);

    // Doppler Jacobian (1 - M_r) cancels one 1/(1 - M_r) factor across all 4 Farassat 1A terms
    const __m512 t1 = _mm512_mul_ps(_mm512_mul_ps(dF_r, inv_c0r), inv_D);
    const __m512 t2 = _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(F_r, dM_r), inv_c0r), inv_D2);
    const __m512 t3 = _mm512_mul_ps(_mm512_mul_ps(F_r, _mm512_sub_ps(v_one, _mm512_load_ps(d.M2))),
                                    _mm512_mul_ps(inv_r2, inv_D2));
    const __m512 t4 = _mm512_mul_ps(_mm512_load_ps(d.FdotM), _mm512_mul_ps(inv_r2, inv_D));

    const __m512 W = _mm512_mul_ps(v_scale, _mm512_sub_ps(_mm512_add_ps(_mm512_add_ps(t1, t2), t3), t4));
    _mm512_storeu_ps(out_weight_pa, W);
    _mm512_storeu_ps(out_delay_s, _mm512_mul_ps(r, v_inv_c0));
}
#endif

inline void EvalFarassat16(
    const BladeDipoleSoA16& d,
    const fpv::Vec3f& obs_pos,
    float inv_c0,
    float r_min,
    float gain_scale,
    float out_weight_pa[16],
    float out_delay_s[16]) noexcept
{
#if defined(__AVX512F__)
    EvalFarassat16_AVX512(d, obs_pos, inv_c0, r_min, gain_scale, out_weight_pa, out_delay_s);
#elif defined(__AVX2__) && defined(__FMA__)
    EvalFarassat16_AVX2(d, obs_pos, inv_c0, r_min, gain_scale, out_weight_pa, out_delay_s);
#else
    EvalFarassat16_Scalar(d, obs_pos, inv_c0, r_min, gain_scale, out_weight_pa, out_delay_s);
#endif
}

inline void SplatMonopolePoint(
    float* ring,
    const fpv::Vec3f& src_pos,
    const fpv::Vec3f& src_vel,
    const fpv::Vec3f& obs_pos,
    float source_amp_pa_m,
    double source_time_s,
    float inv_c0,
    float r_min,
    std::uint64_t read_cursor_48k,
    std::uint64_t& accepted,
    std::uint64_t& dropped) noexcept
{
    const float rx = obs_pos.x - src_pos.x;
    const float ry = obs_pos.y - src_pos.y;
    const float rz = obs_pos.z - src_pos.z;
    const float r  = std::sqrt(std::max(rx * rx + ry * ry + rz * rz, r_min * r_min));
    const float inv_r = 1.0f / r;
    const float Mr = std::clamp((src_vel.x * rx + src_vel.y * ry + src_vel.z * rz) * inv_r * inv_c0, -0.85f, 0.85f);
    const float D  = 1.0f - Mr;

    // Monopole pressure amplitude p = source_amp / (r * D^2); forward-splat Jacobian * 0.75 * D -> 0.75 / (r * D)
    const float weight_pa = kRateRatio * source_amp_pa_m * inv_r / D;
    const double arr_s    = (source_time_s + static_cast<double>(r * inv_c0)) * kOutputRateHz;
    Splat4TapLagrange(ring, arr_s, weight_pa, read_cursor_48k, accepted, dropped);
}

} // namespace

const char* GetFarassatSimdBackendName() noexcept {
#if defined(__AVX512F__)
    return "AVX-512";
#elif defined(__AVX2__) && defined(__FMA__)
    return "AVX2";
#else
    return "Scalar";
#endif
}

void InitFarassat1A(Farassat1ASynthesizer& synth, const FarassatConfig& cfg) noexcept {
    synth           = Farassat1ASynthesizer{};
    synth.cfg       = cfg;
    synth.rng_state = 0x51A7F10A48000ULL;
}

void StepFarassat1A_64kHz(
    Farassat1ASynthesizer& synth,
    const fpv::aero::QuadPhysicsEngine64kHz& phys,
    const ObserverPose& obs) noexcept
{
    StepFarassat1A_64kHz(synth, phys.state, phys.preset, phys.rotors, obs);
}

void StepFarassat1A_64kHz(
    Farassat1ASynthesizer& synth,
    const fpv::DroneState6DOF& state,
    const fpv::SimPresetParams& preset,
    const fpv::aero::BladeSpanSoA rotors[fpv::kMaxMotors],
    const ObserverPose& obs) noexcept
{
    const float c0     = std::max(synth.cfg.speed_of_sound_mps, 100.0f);
    const float inv_c0 = 1.0f / c0;
    const float r_min  = std::max(synth.cfg.min_distance_m, 0.02f);

    // Stereo observer Left & Right ear world positions + ground-reflection image ears
    const fpv::Vec3d r_dir    = obs.right_dir_world.normalized();
    const fpv::Vec3d half_ear = r_dir * (0.5 * obs.ear_separation_m);
    const fpv::Vec3d ear_L_d  = obs.pos_world_m - half_ear;
    const fpv::Vec3d ear_R_d  = obs.pos_world_m + half_ear;
    const fpv::Vec3f ear_L    = fpv::ToVec3f(ear_L_d);
    const fpv::Vec3f ear_R    = fpv::ToVec3f(ear_R_d);
    const fpv::Vec3f img_L{ear_L.x, ear_L.y, static_cast<float>(2.0 * obs.ground_z_m - ear_L_d.z)};
    const fpv::Vec3f img_R{ear_R.x, ear_R.y, static_cast<float>(2.0 * obs.ground_z_m - ear_R_d.z)};

    const bool  do_img = obs.enable_ground_image && (obs.ground_reflection_coeff > 1e-4f);
    const float rg     = std::clamp(obs.ground_reflection_coeff, 0.0f, 0.95f);

    // Precompute 3x3 body-to-world rotation matrix from Hamilton unit quaternion
    const fpv::Quatd& q = state.orientation;
    const float xx = static_cast<float>(q.x * q.x);
    const float yy = static_cast<float>(q.y * q.y);
    const float zz = static_cast<float>(q.z * q.z);
    const float xy = static_cast<float>(q.x * q.y);
    const float xz = static_cast<float>(q.x * q.z);
    const float yz = static_cast<float>(q.y * q.z);
    const float wx = static_cast<float>(q.w * q.x);
    const float wy = static_cast<float>(q.w * q.y);
    const float wz = static_cast<float>(q.w * q.z);

    const float R00 = 1.0f - 2.0f * (yy + zz), R01 = 2.0f * (xy - wz),        R02 = 2.0f * (xz + wy);
    const float R10 = 2.0f * (xy + wz),        R11 = 1.0f - 2.0f * (xx + zz), R12 = 2.0f * (yz - wx);
    const float R20 = 2.0f * (xz - wy),        R21 = 2.0f * (yz + wx),        R22 = 1.0f - 2.0f * (xx + yy);

    auto rot_b2w = [&](float bx, float by, float bz, float& ox, float& oy, float& oz) noexcept {
        ox = R00 * bx + R01 * by + R02 * bz;
        oy = R10 * bx + R11 * by + R12 * bz;
        oz = R20 * bx + R21 * by + R22 * bz;
    };

    const fpv::Vec3f pos_w   = fpv::ToVec3f(state.pos_world_m);
    const fpv::Vec3f vel_w   = fpv::ToVec3f(state.vel_world_mps);
    const fpv::Vec3f omega_b = fpv::ToVec3f(state.omega_body_rad_s);

    const double tau_s = synth.source_time_s;
    // Detect first tick or sudden respawn/F9-rewind teleport (>0.5m jump in 15.625 us) to prevent dF/dt clicks
    const bool teleported = synth.initialized &&
                            ((state.pos_world_m - synth.prev_drone_pos_m).lengthSq() > 0.25);
    const bool reset_hist = !synth.initialized || teleported;
    synth.prev_drone_pos_m = state.pos_world_m;
    float peak_pa = 0.0f;

    // 1-pole blade-local load smoother (tau = 125 us = 1 IMU frame) removes 8 kHz burst step clicks
    // on Core 14 without attenuating rotational blade-pass harmonics or Doppler shift.
    constexpr float kLoadSmoothAlpha = kDt64kF / (1.25e-4f + kDt64kF);
    constexpr float kInvTwoSigmaArm2 = 1.0f / (2.0f * 0.22f * 0.22f);

    auto wrap_pi = [](float a) noexcept -> float {
        return a - fpv::kTwoPiF * std::nearbyintf(a * (1.0f / fpv::kTwoPiF));
    };

    BladeDipoleSoA16 dip{};
    alignas(64) float w_pa[16];
    alignas(64) float d_s[16];

    for (int m = 0; m < fpv::kMaxMotors; ++m) {
        const auto& R_soa  = rotors[m];
        const int   nb     = std::clamp(R_soa.num_blades, 1, fpv::kMaxBladesPerRotor);
        const float s_dir  = (state.rotors.spin_dir[m] >= 0) ? 1.0f : -1.0f;
        const float om_sgn = std::isfinite(state.rotors.omega_rad_s[m]) ? state.rotors.omega_rad_s[m] : 0.0f;
        const float om_mag = om_sgn * s_dir;
        const float psi0   = std::isfinite(state.rotors.azimuth_rad[m]) ? state.rotors.azimuth_rad[m] : 0.0f;
        const fpv::Vec3f arm_b = preset.motor_pos_body_m[m];
        const bool has_arm = (arm_b.x * arm_b.x + arm_b.y * arm_b.y) > 1e-6f;
        const float psi_arm = has_arm ? std::atan2(-arm_b.y, -arm_b.x) : 0.0f;

        float arm_wx, arm_wy, arm_wz;
        rot_b2w(arm_b.x, arm_b.y, arm_b.z, arm_wx, arm_wy, arm_wz);
        const fpv::Vec3f hub_pos_w{pos_w.x + arm_wx, pos_w.y + arm_wy, pos_w.z + arm_wz};

        // Hub translational velocity in world frame: v_w + R*(omega_b x arm_b)
        const fpv::Vec3f om_x_arm = omega_b.cross(arm_b);
        float vh_wx, vh_wy, vh_wz;
        rot_b2w(om_x_arm.x, om_x_arm.y, om_x_arm.z, vh_wx, vh_wy, vh_wz);
        const fpv::Vec3f hub_vel_w{vel_w.x + vh_wx, vel_w.y + vh_wy, vel_w.z + vh_wz};

        float rotor_thrust_sum = 0.0f;
        float dl_dt_abs_sum    = 0.0f;
        int   intact_total     = 0;

        // 1. Compact 16-station Farassat 1A blade loading dipoles across all blades
        const float dpsi = fpv::kTwoPiF / static_cast<float>(nb);
        for (int b = 0; b < nb; ++b) {
            const std::uint16_t mask = R_soa.intact_mask[b];
            const float psi_b = psi0 + static_cast<float>(b) * dpsi;
            const float cp    = std::cos(psi_b);
            const float sp    = std::sin(psi_b);
            const float cb    = std::cos(R_soa.beta[b]);
            const float sb    = std::sin(R_soa.beta[b]);

            // Physical blade-arm potential-field blockage pulse once per rev over carbon motor arm
            float arm_pulse = 1.0f;
            if (has_arm) {
                const float d_arm = wrap_pi(psi_b - psi_arm);
                arm_pulse = 1.0f + 0.14f * std::exp(-d_arm * d_arm * kInvTwoSigmaArm2);
            }

            // Blade radial unit vector (tilted by flap angle beta) and leading-edge advancing vector in body frame
            const float er_bx = cp * cb;
            const float er_by = sp * cb;
            const float er_bz = sb;

            const float ea_bx = -s_dir * sp;
            const float ea_by =  s_dir * cp;
            const float ea_bz =  0.0f;

            // Blade normal vector (tilted inward by flapping beta): e_z_flap = (-sin(beta)*cos(psi), -sin(beta)*sin(psi), cos(beta))
            const float ez_bx = -sb * cp;
            const float ez_by = -sb * sp;
            const float ez_bz =  cb;

            auto& h = synth.hist[m][b];

            for (int i = 0; i < fpv::kBemtStations; ++i) {
                const float ri = R_soa.r[i];
                const float r_hinge = ri - R_soa.e_beta;

                // Station body position & velocity
                const float loc_bx = arm_b.x + ri * er_bx;
                const float loc_by = arm_b.y + ri * er_by;
                const float loc_bz = arm_b.z + r_hinge * er_bz;

                float loc_wx, loc_wy, loc_wz;
                rot_b2w(loc_bx, loc_by, loc_bz, loc_wx, loc_wy, loc_wz);
                dip.yx[i] = pos_w.x + loc_wx;
                dip.yy[i] = pos_w.y + loc_wy;
                dip.yz[i] = pos_w.z + loc_wz;

                const float v_rot_b = om_mag * ri;
                const float v_flp_b = r_hinge * R_soa.beta_dot[b];
                const float vb_x    = v_rot_b * ea_bx + v_flp_b * ez_bx + (omega_b.y * loc_bz - omega_b.z * loc_by);
                const float vb_y    = v_rot_b * ea_by + v_flp_b * ez_by + (omega_b.z * loc_bx - omega_b.x * loc_bz);
                const float vb_z    = v_rot_b * ea_bz + v_flp_b * ez_bz + (omega_b.x * loc_by - omega_b.y * loc_bx);

                float vw_x, vw_y, vw_z;
                rot_b2w(vb_x, vb_y, vb_z, vw_x, vw_y, vw_z);
                const float Mx = (vel_w.x + vw_x) * inv_c0;
                const float My = (vel_w.y + vw_y) * inv_c0;
                const float Mz = (vel_w.z + vw_z) * inv_c0;

                // Force exerted BY blade ON fluid in body frame = -(force on blade):
                // Force on blade = dT * e_z_flap - dFt * e_adv => Force on fluid = -dT * e_z_flap + dFt * e_adv
                const bool  is_intact = (((mask >> i) & 1u) != 0u);
                const float intact_f  = is_intact ? 1.0f : 0.0f;
                const float dT_raw    = (is_intact && std::isfinite(R_soa.dT_station[b][i])) ? R_soa.dT_station[b][i] : 0.0f;
                const float dFt_raw   = (is_intact && std::isfinite(R_soa.dFt_station[b][i])) ? R_soa.dFt_station[b][i] : 0.0f;
                if (reset_hist) {
                    h.smooth_dT[i]  = dT_raw;
                    h.smooth_dFt[i] = dFt_raw;
                } else {
                    h.smooth_dT[i]  += kLoadSmoothAlpha * (dT_raw - h.smooth_dT[i]);
                    h.smooth_dFt[i] += kLoadSmoothAlpha * (dFt_raw - h.smooth_dFt[i]);
                }

                const float dT_i  = intact_f * h.smooth_dT[i] * arm_pulse;
                const float dFt_i = intact_f * h.smooth_dFt[i];

                if (is_intact) {
                    rotor_thrust_sum += h.smooth_dT[i];
                    const float dldt = std::isfinite(R_soa.dL_dt[b][i]) ? std::fabs(R_soa.dL_dt[b][i]) : 0.0f;
                    dl_dt_abs_sum    += dldt;
                    ++intact_total;
                }

                const float Fb_x = -dT_i * ez_bx + dFt_i * ea_bx;
                const float Fb_y = -dT_i * ez_by + dFt_i * ea_by;
                const float Fb_z = -dT_i * ez_bz + dFt_i * ea_bz;

                float Fx, Fy, Fz;
                rot_b2w(Fb_x, Fb_y, Fb_z, Fx, Fy, Fz);

                dip.Fx[i] = Fx;
                dip.Fy[i] = Fy;
                dip.Fz[i] = Fz;
                dip.Mx[i] = Mx;
                dip.My[i] = My;
                dip.Mz[i] = Mz;

                if (reset_hist) {
                    dip.dFx[i] = dip.dFy[i] = dip.dFz[i] = 0.0f;
                    dip.dMx[i] = dip.dMy[i] = dip.dMz[i] = 0.0f;
                } else {
                    dip.dFx[i] = std::clamp((Fx - h.prev_Fx[i]) * kInvDt64kF, -25000.0f, 25000.0f);
                    dip.dFy[i] = std::clamp((Fy - h.prev_Fy[i]) * kInvDt64kF, -25000.0f, 25000.0f);
                    dip.dFz[i] = std::clamp((Fz - h.prev_Fz[i]) * kInvDt64kF, -25000.0f, 25000.0f);
                    dip.dMx[i] = std::clamp((Mx - h.prev_Mx[i]) * kInvDt64kF, -2000.0f, 2000.0f);
                    dip.dMy[i] = std::clamp((My - h.prev_My[i]) * kInvDt64kF, -2000.0f, 2000.0f);
                    dip.dMz[i] = std::clamp((Mz - h.prev_Mz[i]) * kInvDt64kF, -2000.0f, 2000.0f);
                }

                h.prev_Fx[i] = Fx; h.prev_Fy[i] = Fy; h.prev_Fz[i] = Fz;
                h.prev_Mx[i] = Mx; h.prev_My[i] = My; h.prev_Mz[i] = Mz;

                dip.M2[i]    = Mx * Mx + My * My + Mz * Mz;
                dip.FdotM[i] = Fx * Mx + Fy * My + Fz * Mz;
            }

            if (reset_hist || mask == 0u || synth.cfg.loading_noise_gain <= 0.0f) {
                continue;
            }

            // Direct Left Ear
            EvalFarassat16(dip, ear_L, inv_c0, r_min, synth.cfg.loading_noise_gain, w_pa, d_s);
            for (int i = 0; i < 16; ++i) {
                if (((mask >> i) & 1u) == 0u) continue;
                peak_pa = std::max(peak_pa, std::fabs(w_pa[i]));
                Splat4TapLagrange(synth.ring_L, (tau_s + static_cast<double>(d_s[i])) * kOutputRateHz,
                                  w_pa[i], synth.read_cursor_48k,
                                  synth.total_splats_accepted, synth.total_splats_dropped);
            }

            // Direct Right Ear
            EvalFarassat16(dip, ear_R, inv_c0, r_min, synth.cfg.loading_noise_gain, w_pa, d_s);
            for (int i = 0; i < 16; ++i) {
                if (((mask >> i) & 1u) == 0u) continue;
                Splat4TapLagrange(synth.ring_R, (tau_s + static_cast<double>(d_s[i])) * kOutputRateHz,
                                  w_pa[i], synth.read_cursor_48k,
                                  synth.total_splats_accepted, synth.total_splats_dropped);
            }

            // Ground-reflection image observer (Left & Right Ears)
            if (do_img) {
                EvalFarassat16(dip, img_L, inv_c0, r_min, synth.cfg.loading_noise_gain * rg, w_pa, d_s);
                for (int i = 0; i < 16; ++i) {
                    if (((mask >> i) & 1u) == 0u) continue;
                    Splat4TapLagrange(synth.ring_L, (tau_s + static_cast<double>(d_s[i])) * kOutputRateHz,
                                      w_pa[i], synth.read_cursor_48k,
                                      synth.total_splats_accepted, synth.total_splats_dropped);
                }

                EvalFarassat16(dip, img_R, inv_c0, r_min, synth.cfg.loading_noise_gain * rg, w_pa, d_s);
                for (int i = 0; i < 16; ++i) {
                    if (((mask >> i) & 1u) == 0u) continue;
                    Splat4TapLagrange(synth.ring_R, (tau_s + static_cast<double>(d_s[i])) * kOutputRateHz,
                                      w_pa[i], synth.read_cursor_48k,
                                      synth.total_splats_accepted, synth.total_splats_dropped);
                }
            }
        }

        const float v_tip = std::fabs(om_mag) * R_soa.R;
        const float m_tip = v_tip * inv_c0;
        const float bp    = static_cast<float>(nb) * psi0;
        float hub_extra_pa_m = 0.0f;

        // 1b. In-Plane Farassat 1A Thickness/BPF Harmonics + Propwash AoA-Spike "Bark"
        //     (Onboard FPV mic sits near the rotor plane where pure axial dipoles have a directivity null)
        if (!reset_hist && synth.cfg.loading_noise_gain > 0.0f) {
            const float t_abs = std::fabs(rotor_thrust_sum);
            if (t_abs > 1e-4f && m_tip > 1e-3f) {
                // Zero-DC odd-symmetric BPF harmonic series (1x, 2x, 3x Nb*Omega)
                const float tonal_wave = 0.64f * std::sin(bp)
                                       + 0.26f * std::sin(2.0f * bp)
                                       + 0.10f * std::sin(3.0f * bp);
                // Smooth realistic acoustic dynamic range across hover -> full punchout (~12-14 dB)
                const float tonal_amp  = synth.cfg.loading_noise_gain
                                       * 0.14f * std::sqrt(t_abs) * std::pow(m_tip / 0.20f, 0.85f);
                hub_extra_pa_m += tonal_amp * tonal_wave;
            }

            // Propwash / BVI AoA-spike "bark" driven by VRS intensity & unsteady blade |dL/dt|
            const float mean_dl_dt = (intact_total > 0) ? (dl_dt_abs_sum / static_cast<float>(intact_total)) : 0.0f;
            const float vrs_i      = std::isfinite(R_soa.vrs_intensity) ? std::clamp(R_soa.vrs_intensity, 0.0f, 1.0f) : 0.0f;
            const float bark_drv   = std::clamp(0.90f * vrs_i + std::max(0.0f, (mean_dl_dt - 18.0f) / 160.0f), 0.0f, 1.5f);
            const float bark_tgt   = bark_drv * std::clamp(m_tip / 0.16f, 0.0f, 1.8f);
            constexpr float kBarkAtt = kDt64kF / (0.003f + kDt64kF);
            constexpr float kBarkRel = kDt64kF / (0.025f + kDt64kF);
            const float bark_alpha   = (bark_tgt > synth.bark_env[m]) ? kBarkAtt : kBarkRel;
            synth.bark_env[m]       += bark_alpha * (bark_tgt - synth.bark_env[m]);

            if (synth.bark_env[m] > 1e-4f) {
                const float wn = NextWhiteNoise(synth.rng_state);
                // 2-pole LP (~2.2 kHz) + 1-pole HP (~550 Hz) propwash rasp band
                constexpr float kBarkLp = 0.20f;
                constexpr float kBarkHp = 0.052f;
                synth.bark_lp1[m] += kBarkLp * (wn - synth.bark_lp1[m]);
                synth.bark_lp2[m] += kBarkLp * (synth.bark_lp1[m] - synth.bark_lp2[m]);
                synth.bark_hp[m]  += kBarkHp * (synth.bark_lp2[m] - synth.bark_hp[m]);
                const float bark_band = synth.bark_lp2[m] - synth.bark_hp[m];
                const float bark_mod  = 1.0f + 0.65f * std::sin(bp);
                const float bark_amp  = synth.cfg.loading_noise_gain * 0.72f * synth.bark_env[m]
                                      * std::sqrt(std::max(t_abs, 0.05f)) * bark_mod;
                hub_extra_pa_m       += bark_amp * bark_band;
            }
        }

        // 2. ESC Stator Commutation Whine (fundamental + 2nd + 3rd electrical harmonics)
        const double pole_pairs = static_cast<double>(std::max(1u, preset.motor_pole_pairs));
        synth.esc_elec_phase[m] = std::fmod(synth.esc_elec_phase[m] + pole_pairs * std::fabs(om_mag) * kDt64kD, fpv::kTwoPi);

        if (!reset_hist && synth.cfg.esc_whine_gain > 0.0f) {
            const float i_abs  = std::isfinite(state.rotors.motor_current_a[m]) ? std::fabs(state.rotors.motor_current_a[m]) : 0.0f;
            const float u_abs  = std::isfinite(state.rotors.throttle_cmd[m]) ? std::fabs(state.rotors.throttle_cmd[m]) : 0.0f;
            const float rpm_f  = std::clamp(std::fabs(om_mag) / 1200.0f, 0.0f, 2.5f);
            const float ph     = static_cast<float>(synth.esc_elec_phase[m]);
            const float tone   = 0.65f * std::sin(ph) + 0.25f * std::sin(2.0f * ph) + 0.10f * std::sin(3.0f * ph);
            const float env    = synth.cfg.esc_whine_gain * (0.42f + 0.075f * std::sqrt(i_abs * 4.0f + 0.1f))
                               * (0.35f + 0.65f * u_abs) * std::sqrt(rpm_f);
            hub_extra_pa_m    += env * tone;
        }

        // 3. Broadband Trailing-Edge Air Rush (2-pole LP + 1-pole HP smooth aerodynamic whoosh)
        if (!reset_hist && synth.cfg.broadband_te_gain > 0.0f) {
            const float white = NextWhiteNoise(synth.rng_state);
            const float fc_lp = std::clamp(1600.0f + 16.0f * v_tip, 1400.0f, 4800.0f);
            const float a_lp  = std::clamp(fpv::kTwoPiF * fc_lp * kDt64kF, 0.04f, 0.45f);
            const float a_hp  = 0.040f; // ~400 Hz high-pass
            synth.bb_lp_state[m]  += a_lp * (white - synth.bb_lp_state[m]);
            synth.bb_lp2_state[m] += a_lp * (synth.bb_lp_state[m] - synth.bb_lp2_state[m]);
            synth.bb_hp_state[m]  += a_hp * (synth.bb_lp2_state[m] - synth.bb_hp_state[m]);
            const float shaped     = synth.bb_lp2_state[m] - synth.bb_hp_state[m];

            const float swish     = 1.0f + 0.35f * std::cos(bp);
            const float speed_fac = std::pow(v_tip / 85.0f, 1.55f);
            const float bb_amp    = synth.cfg.broadband_te_gain * 1.45f * speed_fac * swish * (R_soa.R / 0.06477f);
            hub_extra_pa_m       += bb_amp * shaped;
        }

        if (!reset_hist && std::fabs(hub_extra_pa_m) > 1e-7f) {
            peak_pa = std::max(peak_pa, std::fabs(hub_extra_pa_m) / std::max(r_min, 0.25f));
            SplatMonopolePoint(synth.ring_L, hub_pos_w, hub_vel_w, ear_L, hub_extra_pa_m,
                               tau_s, inv_c0, r_min, synth.read_cursor_48k,
                               synth.total_splats_accepted, synth.total_splats_dropped);
            SplatMonopolePoint(synth.ring_R, hub_pos_w, hub_vel_w, ear_R, hub_extra_pa_m,
                               tau_s, inv_c0, r_min, synth.read_cursor_48k,
                               synth.total_splats_accepted, synth.total_splats_dropped);
            if (do_img) {
                SplatMonopolePoint(synth.ring_L, hub_pos_w, hub_vel_w, img_L, hub_extra_pa_m * rg,
                                   tau_s, inv_c0, r_min, synth.read_cursor_48k,
                                   synth.total_splats_accepted, synth.total_splats_dropped);
                SplatMonopolePoint(synth.ring_R, hub_pos_w, hub_vel_w, img_R, hub_extra_pa_m * rg,
                                   tau_s, inv_c0, r_min, synth.read_cursor_48k,
                                   synth.total_splats_accepted, synth.total_splats_dropped);
            }
        }
    }

    synth.initialized = true;
    synth.last_peak_pa = peak_pa;
    synth.source_step_64k++;
    synth.source_time_s = static_cast<double>(synth.source_step_64k) * kDt64kD;
}

std::size_t FarassatAvailableFrames48kHz(const Farassat1ASynthesizer& synth) noexcept {
    const std::uint64_t now_48k = static_cast<std::uint64_t>(std::floor(synth.source_time_s * kOutputRateHz));
    if (now_48k <= kCausalGuardFrames) return 0u;
    const std::uint64_t ready_end = now_48k - kCausalGuardFrames;
    return (ready_end > synth.read_cursor_48k)
               ? static_cast<std::size_t>(ready_end - synth.read_cursor_48k)
               : 0u;
}

std::size_t FarassatReadStereo48kHz(
    Farassat1ASynthesizer& synth,
    float* out_interleaved_lr,
    std::size_t max_frames) noexcept
{
    if (!out_interleaved_lr || max_frames == 0u) return 0u;

    const std::size_t avail   = FarassatAvailableFrames48kHz(synth);
    const std::size_t to_read = std::min(avail, max_frames);
    if (to_read == 0u) return 0u;

    const float inv_fs   = 1.0f / std::max(synth.cfg.fullscale_pressure_pa, 1e-3f);
    // ~20 Hz first-order DC blocker pole at 48 kHz: R = 1 - 2*pi*20/48000 = 0.99738
    constexpr float kDcR = 0.99738f;

    for (std::size_t k = 0; k < to_read; ++k) {
        const std::uint64_t idx = (synth.read_cursor_48k + k) & kAudioRingMask;
        float xL = synth.ring_L[idx];
        float xR = synth.ring_R[idx];

        // Clear slot immediately upon drain so future wrap-arounds start clean
        synth.ring_L[idx] = 0.0f;
        synth.ring_R[idx] = 0.0f;

        if (!std::isfinite(xL)) xL = 0.0f;
        if (!std::isfinite(xR)) xR = 0.0f;

        if (synth.cfg.enable_dc_blocker) {
            const float yL = xL - synth.dc_prev_x_L + kDcR * synth.dc_prev_y_L;
            const float yR = xR - synth.dc_prev_x_R + kDcR * synth.dc_prev_y_R;
            synth.dc_prev_x_L = xL;
            synth.dc_prev_y_L = yL;
            synth.dc_prev_x_R = xR;
            synth.dc_prev_y_R = yR;
            xL = yL;
            xR = yR;
        }

        float sL = xL * inv_fs;
        float sR = xR * inv_fs;
        if (synth.cfg.enable_soft_limiter) {
            sL = std::tanh(sL);
            sR = std::tanh(sR);
            if (synth.cfg.enable_dc_blocker) {
                const float pyL = sL - synth.post_dc_x_L + kDcR * synth.post_dc_y_L;
                const float pyR = sR - synth.post_dc_x_R + kDcR * synth.post_dc_y_R;
                synth.post_dc_x_L = sL;
                synth.post_dc_y_L = pyL;
                synth.post_dc_x_R = sR;
                synth.post_dc_y_R = pyR;
                sL = std::clamp(pyL, -1.0f, 1.0f);
                sR = std::clamp(pyR, -1.0f, 1.0f);
            }
        }

        out_interleaved_lr[2u * k]      = sL;
        out_interleaved_lr[2u * k + 1u] = sR;
    }

    synth.read_cursor_48k += to_read;
    return to_read;
}

std::size_t FarassatDrainToShmRing(
    Farassat1ASynthesizer& synth,
    fpv::shm::ShmAudioRing& shm_audio_ring,
    std::size_t max_frames) noexcept
{
    constexpr std::size_t kChunk = 256u;
    float scratch[kChunk * 2u];
    std::size_t total_written = 0u;

    while (total_written < max_frames) {
        const std::size_t want = std::min(kChunk, max_frames - total_written);
        const std::size_t got  = FarassatReadStereo48kHz(synth, scratch, want);
        if (got == 0u) break;
        const std::uint32_t pushed = fpv::shm::ShmAudioWrite(shm_audio_ring, scratch, static_cast<std::uint32_t>(got));
        total_written += pushed;
        if (pushed < got) break;
    }
    return total_written;
}

} // namespace fpv::audio
