// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// Copyright (c) 2026 RealDrone-FPV (libfpv-hetero)

#include "rigid_body_imu.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace fpv::aero {

namespace {

constexpr double kPi       = fpv::kPi;
constexpr double kTwoPi    = fpv::kTwoPi;
constexpr double kRadToDeg = 180.0 / kPi;
constexpr double kInvG     = 1.0 / fpv::kGravityMps2;

// Fast deterministic SplitMix64 / XorShift64* PRNG for repeatable MEMS noise
inline std::uint64_t NextU64(std::uint64_t& state) noexcept {
    std::uint64_t x = state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    return x * 2685821657736338717ULL;
}

inline double NextUniform01(std::uint64_t& state) noexcept {
    return (static_cast<double>(NextU64(state) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

inline void NextGaussianPair(std::uint64_t& state, double& z0, double& z1) noexcept {
    const double u1 = std::max(NextUniform01(state), 1e-12);
    const double u2 = NextUniform01(state);
    const double r  = std::sqrt(-2.0 * std::log(u1));
    const double a  = kTwoPi * u2;
    z0 = r * std::cos(a);
    z1 = r * std::sin(a);
}

inline double WrapTwoPi(double a) noexcept {
    a = std::fmod(a, kTwoPi);
    return (a < 0.0) ? (a + kTwoPi) : a;
}

} // namespace

BiquadDF2T MakeSiliconeGrommetFilter(double fc_hz, double zeta, double fs_hz) noexcept {
    BiquadDF2T f{};
    const double fc = std::clamp(fc_hz, 5.0, 0.45 * fs_hz);
    const double z  = std::clamp(zeta, 0.05, 2.0);
    const double K  = std::tan(kPi * fc / fs_hz);
    const double K2 = K * K;

    // Tustin transform of H_mount(s) = (w_g^2 + 2*z*w_g*s) / (s^2 + 2*z*w_g*s + w_g^2)
    // Exact DC gain = 1.0, resonant peak near fc_hz, -20 dB/dec attenuation above fc_hz
    const double a0 = 1.0 + 2.0 * z * K + K2;
    const double inv_a0 = 1.0 / a0;
    f.b0 = (K2 + 2.0 * z * K) * inv_a0;
    f.b1 = (2.0 * K2) * inv_a0;
    f.b2 = (K2 - 2.0 * z * K) * inv_a0;
    f.a1 = (2.0 * (K2 - 1.0)) * inv_a0;
    f.a2 = (1.0 - 2.0 * z * K + K2) * inv_a0;
    f.reset();
    return f;
}

BiquadDF2T MakeButterworthLpf2(double fc_hz, double fs_hz) noexcept {
    BiquadDF2T f{};
    const double fc     = std::clamp(fc_hz, 10.0, 0.45 * fs_hz);
    const double K      = std::tan(kPi * fc / fs_hz);
    const double K2     = K * K;
    const double sqrt2  = 1.4142135623730950488;
    const double norm   = 1.0 / (1.0 + sqrt2 * K + K2);

    f.b0 = K2 * norm;
    f.b1 = 2.0 * f.b0;
    f.b2 = f.b0;
    f.a1 = 2.0 * (K2 - 1.0) * norm;
    f.a2 = (1.0 - sqrt2 * K + K2) * norm;
    f.reset();
    return f;
}

VirtualImuConfig MakeImuConfigFromPreset(const fpv::SimPresetParams& preset) noexcept {
    VirtualImuConfig c{};
    c.imu_model       = (preset.imu_model == 1u) ? FPV_IMU_BMI270_3P2KHZ : FPV_IMU_ICM42688P_8KHZ;
    c.sample_rate_hz  = static_cast<double>(fpv::kMasterPhysicsHz);
    c.grommet_freq_hz = (preset.fc_mount_freq_hz > 10.0f) ? preset.fc_mount_freq_hz : 180.0;
    c.grommet_zeta    = (preset.fc_mount_zeta > 0.05f) ? preset.fc_mount_zeta : 0.22;

    if (c.imu_model == FPV_IMU_BMI270_3P2KHZ) {
        c.aaf_cutoff_hz       = 800.0;    // Prevents aliasing above 1.6 kHz Nyquist @ 3.2 kHz ODR
        c.gyro_noise_dps_rthz = 0.0070;   // BMI270 datasheet noise density
        c.acc_noise_g_rthz    = 160.0e-6;
    } else {
        c.aaf_cutoff_hz       = 1976.0;   // ICM-42688-P AAF (DELT=42) for 8 kHz ODR (4 kHz Nyquist)
        c.gyro_noise_dps_rthz = 0.0028;   // ICM-42688-P datasheet noise density
        c.acc_noise_g_rthz    = 70.0e-6;
    }

    // Scale baseline undamaged bell eccentricity with rotor size
    c.bell_eccentricity_mr = (preset.preset_class == fpv::DronePresetClass::Whoop31_40mm) ? 8.0e-9 : 1.2e-7;
    c.kappa_z_coupling     = 0.18;
    c.bpf_ripple_frac      = 0.055;
    c.enable_sensor_noise  = true;
    return c;
}

void InitVirtualImu(VirtualImuState& imu, const VirtualImuConfig& cfg) noexcept {
    imu = VirtualImuState{};
    imu.cfg       = cfg;
    imu.rng_state = (cfg.rng_seed != 0ULL) ? cfg.rng_seed : 0x9E3779B97F4A7C15ULL;

    for (int ax = 0; ax < 3; ++ax) {
        imu.grommet_gyro[ax] = MakeSiliconeGrommetFilter(cfg.grommet_freq_hz, cfg.grommet_zeta, cfg.sample_rate_hz);
        imu.grommet_acc[ax]  = MakeSiliconeGrommetFilter(cfg.grommet_freq_hz, cfg.grommet_zeta, cfg.sample_rate_hz);
        imu.aaf_gyro[ax]     = MakeButterworthLpf2(cfg.aaf_cutoff_hz, cfg.sample_rate_hz);
        imu.aaf_acc[ax]      = MakeButterworthLpf2(cfg.aaf_cutoff_hz, cfg.sample_rate_hz);
    }
}

void StepVirtualImu64kHz(
    VirtualImuState& imu,
    const fpv::Vec3d& omega_body_rad_s,
    const fpv::Vec3d& specific_force_body_mps2,
    const fpv::Vec3f& inertia_diag_kgm2,
    float mass_kg,
    const fpv::Vec3f motor_pos_body_m[fpv::kMaxMotors],
    const BladeSpanSoA rotors[fpv::kMaxMotors],
    const float rotor_omega_signed[fpv::kMaxMotors],
    const float rotor_psi0_rad[fpv::kMaxMotors],
    const float rotor_torque_aero_nm[fpv::kMaxMotors],
    double dt_s) noexcept
{
    const double inv_Ix = 1.0 / std::max(static_cast<double>(inertia_diag_kgm2.x), 1e-8);
    const double inv_Iy = 1.0 / std::max(static_cast<double>(inertia_diag_kgm2.y), 1e-8);
    const double inv_Iz = 1.0 / std::max(static_cast<double>(inertia_diag_kgm2.z), 1e-8);
    const double inv_m  = 1.0 / std::max(static_cast<double>(mass_kg), 1e-4);

    // 1. Accumulate 1*Omega centrifugal imbalance (bell + chipped blade delta(mr)) & Nb*Omega blade-pass ripple
    fpv::Vec3d vib_torque_nm{0.0, 0.0, 0.0};
    fpv::Vec3d vib_force_n{0.0, 0.0, 0.0};

    for (int m = 0; m < fpv::kMaxMotors; ++m) {
        const double om   = static_cast<double>(rotor_omega_signed[m]);
        const double om2  = om * om;
        const double psi0 = static_cast<double>(rotor_psi0_rad[m]);
        const int    nb   = std::clamp(rotors[m].num_blades, 1, kMaxBlades);
        const double dpsi = kTwoPi / static_cast<double>(nb);

        // Baseline undamaged motor bell eccentricity (1P at blade-0 phase + motor-unique offset)
        const double bell_phase = psi0 + 1.37 * static_cast<double>(m);
        double fx = imu.cfg.bell_eccentricity_mr * om2 * std::cos(bell_phase);
        double fy = imu.cfg.bell_eccentricity_mr * om2 * std::sin(bell_phase);
        double fz = imu.cfg.bell_eccentricity_mr * om2 * imu.cfg.kappa_z_coupling * std::cos(bell_phase);

        // Chipped-blade centrifugal eccentricity delta(mr)_{m,b} summed across blades (Eq. 709)
        for (int b = 0; b < nb; ++b) {
            const double dmr = static_cast<double>(rotors[m].delta_mr[b]);
            if (std::fabs(dmr) > 1e-12) {
                const double psib = psi0 + static_cast<double>(b) * dpsi;
                const double c    = std::cos(psib);
                const double s    = std::sin(psib);
                fx += dmr * om2 * c;
                fy += dmr * om2 * s;
                fz += dmr * om2 * imu.cfg.kappa_z_coupling * c;
            }
        }

        const fpv::Vec3d f_unbal{fx, fy, fz};
        const fpv::Vec3d r_arm{motor_pos_body_m[m].x, motor_pos_body_m[m].y, motor_pos_body_m[m].z};
        vib_force_n   += f_unbal;
        vib_torque_nm += r_arm.cross(f_unbal);

        // Nb*Omega blade-pass aerodynamic torque & arm-interaction ripple
        const double bpf_sin = std::sin(static_cast<double>(nb) * psi0);
        const double bpf_cos = std::cos(static_cast<double>(nb) * psi0);
        const double q_mag   = std::fabs(static_cast<double>(rotor_torque_aero_nm[m]));
        const double ripple  = imu.cfg.bpf_ripple_frac * q_mag;
        vib_torque_nm.z += ripple * bpf_sin;
        vib_torque_nm.x += 0.35 * ripple * bpf_cos;
        vib_torque_nm.y += 0.35 * ripple * bpf_sin;
    }

    // 2. High-pass leaky integration of J^-1 * tau_vib -> angular rate perturbation (zero DC drift)
    if (dt_s != imu.cached_dt_s) {
        constexpr double kGammaLeak = kTwoPi * 5.0; // 5 Hz high-pass corner (<< all rotor speeds)
        imu.cached_dt_s     = dt_s;
        imu.cached_leak_dec = std::exp(-kGammaLeak * dt_s);
        imu.cached_gm_phi   = std::exp(-dt_s / std::max(imu.cfg.gyro_bias_tau_s, 1.0));
        imu.cached_gm_sigma = imu.cfg.gyro_bias_sigma_dps * std::sqrt(std::max(0.0, 1.0 - imu.cached_gm_phi * imu.cached_gm_phi));
        imu.cached_gyro_std = imu.cfg.gyro_noise_dps_rthz * std::sqrt(0.5 * imu.cfg.sample_rate_hz);
        imu.cached_acc_std  = imu.cfg.acc_noise_g_rthz    * std::sqrt(0.5 * imu.cfg.sample_rate_hz);
    }

    const double decay = imu.cached_leak_dec;
    imu.vib_omega_body[0] = decay * imu.vib_omega_body[0] + dt_s * (vib_torque_nm.x * inv_Ix);
    imu.vib_omega_body[1] = decay * imu.vib_omega_body[1] + dt_s * (vib_torque_nm.y * inv_Iy);
    imu.vib_omega_body[2] = decay * imu.vib_omega_body[2] + dt_s * (vib_torque_nm.z * inv_Iz);

    // 3. Gauss-Markov gyro bias & MEMS white noise at 64 kHz sample rate (paired Box-Muller)
    const double body_w[3] = {omega_body_rad_s.x, omega_body_rad_s.y, omega_body_rad_s.z};
    const double spec_a[3] = {specific_force_body_mps2.x, specific_force_body_mps2.y, specific_force_body_mps2.z};
    const double vib_a[3]  = {vib_force_n.x * inv_m, vib_force_n.y * inv_m, vib_force_n.z * inv_m};

    double g_noise[3]{0.0, 0.0, 0.0};
    double a_noise[3]{0.0, 0.0, 0.0};
    if (imu.cfg.enable_sensor_noise) {
        double z[10];
        NextGaussianPair(imu.rng_state, z[0], z[1]);
        NextGaussianPair(imu.rng_state, z[2], z[3]);
        NextGaussianPair(imu.rng_state, z[4], z[5]);
        NextGaussianPair(imu.rng_state, z[6], z[7]);
        NextGaussianPair(imu.rng_state, z[8], z[9]);
        for (int ax = 0; ax < 3; ++ax) {
            imu.gyro_bias_dps[ax] = imu.cached_gm_phi * imu.gyro_bias_dps[ax] + imu.cached_gm_sigma * z[ax];
            g_noise[ax] = imu.cached_gyro_std * z[3 + ax] + imu.gyro_bias_dps[ax];
            a_noise[ax] = imu.cached_acc_std  * z[6 + ax];
        }
    }

    for (int ax = 0; ax < 3; ++ax) {
        // Silicone FC-grommet mount filter H_mount(s) on structural vibration (Eq. 709)
        const double vib_mounted_w = imu.grommet_gyro[ax].step(imu.vib_omega_body[ax]);
        const double vib_mounted_a = imu.grommet_acc[ax].step(vib_a[ax]);

        const double raw_gyro_dps = (body_w[ax] + vib_mounted_w) * kRadToDeg + g_noise[ax];
        const double raw_acc_g    = (spec_a[ax] + vib_mounted_a) * kInvG     + a_noise[ax];

        // 2nd-order DF-II Transposed Anti-Aliasing Filter prior to ODR decimation
        const double aaf_gyro_dps = imu.aaf_gyro[ax].step(raw_gyro_dps);
        const double aaf_acc_g    = imu.aaf_acc[ax].step(raw_acc_g);

        imu.last_gyro_raw_dps[ax] = static_cast<float>(raw_gyro_dps);
        imu.last_gyro_aaf_dps[ax] = static_cast<float>(aaf_gyro_dps);
        imu.last_acc_aaf_g[ax]    = static_cast<float>(aaf_acc_g);
    }
}

void StepRigidBody6DOF_RK4(
    fpv::Vec3d& pos_world_m,
    fpv::Vec3d& vel_world_mps,
    fpv::Quatd& orientation,
    fpv::Vec3d& omega_body_rad_s,
    fpv::Vec3d& out_specific_force_body_mps2,
    const fpv::Vec3d& force_world_n,
    const fpv::Vec3d& torque_body_nm,
    const fpv::Vec3d& rotor_ang_mom_body_nms,
    double mass_kg,
    const fpv::Vec3d& inertia_diag_kgm2,
    double dt_s) noexcept
{
    const double inv_m = 1.0 / std::max(mass_kg, 1e-4);
    const fpv::Vec3d g_world{0.0, 0.0, -fpv::kGravityMps2};
    const fpv::Vec3d acc_world = force_world_n * inv_m + g_world;

    const double Ix = std::max(inertia_diag_kgm2.x, 1e-8);
    const double Iy = std::max(inertia_diag_kgm2.y, 1e-8);
    const double Iz = std::max(inertia_diag_kgm2.z, 1e-8);

    auto eval_omega_dot = [&](const fpv::Vec3d& w) noexcept -> fpv::Vec3d {
        // J*w_dot = tau - w x (J*w + H_rotors)
        const fpv::Vec3d H_tot{
            Ix * w.x + rotor_ang_mom_body_nms.x,
            Iy * w.y + rotor_ang_mom_body_nms.y,
            Iz * w.z + rotor_ang_mom_body_nms.z
        };
        const fpv::Vec3d gyro = w.cross(H_tot);
        return {
            (torque_body_nm.x - gyro.x) / Ix,
            (torque_body_nm.y - gyro.y) / Iy,
            (torque_body_nm.z - gyro.z) / Iz
        };
    };

    auto eval_quat_dot = [](const fpv::Quatd& q, const fpv::Vec3d& w) noexcept -> fpv::Quatd {
        const fpv::Quatd qw{0.0, w.x, w.y, w.z};
        const fpv::Quatd prod = q * qw;
        return {0.5 * prod.w, 0.5 * prod.x, 0.5 * prod.y, 0.5 * prod.z};
    };

    auto add_q = [](const fpv::Quatd& a, const fpv::Quatd& b, double s) noexcept -> fpv::Quatd {
        return {a.w + b.w * s, a.x + b.x * s, a.y + b.y * s, a.z + b.z * s};
    };

    // Exact constant-acceleration translational integration + RK4 rotational/attitude integration
    pos_world_m   += vel_world_mps * dt_s + acc_world * (0.5 * dt_s * dt_s);
    vel_world_mps += acc_world * dt_s;

    const fpv::Quatd q0 = orientation;
    const fpv::Vec3d w0 = omega_body_rad_s;

    const fpv::Quatd k1_q = eval_quat_dot(q0, w0);
    const fpv::Vec3d k1_w = eval_omega_dot(w0);

    const fpv::Quatd q1   = add_q(q0, k1_q, 0.5 * dt_s);
    const fpv::Vec3d w1   = w0 + k1_w * (0.5 * dt_s);
    const fpv::Quatd k2_q = eval_quat_dot(q1, w1);
    const fpv::Vec3d k2_w = eval_omega_dot(w1);

    const fpv::Quatd q2   = add_q(q0, k2_q, 0.5 * dt_s);
    const fpv::Vec3d w2   = w0 + k2_w * (0.5 * dt_s);
    const fpv::Quatd k3_q = eval_quat_dot(q2, w2);
    const fpv::Vec3d k3_w = eval_omega_dot(w2);

    const fpv::Quatd q3   = add_q(q0, k3_q, dt_s);
    const fpv::Vec3d w3   = w0 + k3_w * dt_s;
    const fpv::Quatd k4_q = eval_quat_dot(q3, w3);
    const fpv::Vec3d k4_w = eval_omega_dot(w3);

    const double dt6 = dt_s * (1.0 / 6.0);
    orientation = fpv::Quatd{
        q0.w + dt6 * (k1_q.w + 2.0 * k2_q.w + 2.0 * k3_q.w + k4_q.w),
        q0.x + dt6 * (k1_q.x + 2.0 * k2_q.x + 2.0 * k3_q.x + k4_q.x),
        q0.y + dt6 * (k1_q.y + 2.0 * k2_q.y + 2.0 * k3_q.y + k4_q.y),
        q0.z + dt6 * (k1_q.z + 2.0 * k2_q.z + 2.0 * k3_q.z + k4_q.z)
    }.normalized();

    omega_body_rad_s = w0 + (k1_w + k2_w * 2.0 + k3_w * 2.0 + k4_w) * dt6;

    // Specific force sensed by MEMS accelerometer: R_{w->b} * (a_world - g_world) = R_{w->b} * (F_world / m)
    out_specific_force_body_mps2 = orientation.rotateInverse(force_world_n * inv_m);
}

void InitQuadPhysicsEngine(
    QuadPhysicsEngine64kHz& eng,
    const fpv::SimPresetParams& preset,
    const fpv::Vec3d& init_pos_world_m,
    double initial_soc) noexcept
{
    eng.preset = preset;
    eng.duct   = MakeDuctParamsFromPreset(preset);
    eng.battery   = MakeBatteryParamsFromPreset(preset);
    eng.motor_esc = MakeMotorEscParamsFromPreset(preset);

    for (int m = 0; m < fpv::kMaxMotors; ++m) {
        InitBladeSpanFromPreset(eng.rotors[m], preset);
        // Distinct per-rotor VRS vortex-shedding phase seed -> authentic differential Split-S propwash wobble
        eng.rotors[m].vrs_phase = 1.618034f * static_cast<float>(m);
    }

    InitPowertrainState(eng.powertrain, eng.battery, eng.motor_esc, preset.motor_spin_dir, initial_soc, 25.0);
    InitVirtualImu(eng.imu, MakeImuConfigFromPreset(preset));

    eng.state = fpv::DroneState6DOF{};
    eng.state.pos_world_m   = init_pos_world_m;
    eng.state.orientation   = fpv::Quatd::Identity();
    eng.state.armed         = 1u;
    eng.state.damage.resetIntact(preset.rotor_radius_m);
    for (int m = 0; m < fpv::kMaxMotors; ++m) {
        ExportDamageMassProps(eng.rotors[m], m, eng.state.damage);
        eng.state.rotors.azimuth_rad[m] = static_cast<float>(0.37 * m); // Slight non-coherent phase seed
    }
    ExportPowertrainToState(eng.powertrain, eng.motor_esc, eng.state);

    eng.reported_imu_time_us = 0ULL;
    eng.air_density_kgm3     = fpv::kAirDensitySeaLevel;
    eng.air_viscosity_pas    = fpv::kAirDynViscosity;
}

fpv::AeroFeedbackPacket StepQuadSubstep64kHz(
    QuadPhysicsEngine64kHz& eng,
    const float throttle_cmd[fpv::kMaxMotors],
    const fpv::Vec3f& ambient_wind_world_mps,
    const fpv::gpu::RotorWakeProbe64* wake_probe,
    const fpv::Vec3d* external_force_world_n,
    const fpv::Vec3d* external_torque_body_nm,
    fpv::gpu::RotorActuatorSplat64* out_gpu_splat) noexcept
{
    constexpr double dt_d = fpv::kMasterPhysicsDt;
    constexpr float  dt_f = static_cast<float>(dt_d);

    const fpv::Quatd q_bw        = eng.state.orientation;
    const fpv::Vec3d vel_body_d  = q_bw.rotateInverse(eng.state.vel_world_mps);
    const fpv::Vec3d wind_body_d = q_bw.rotateInverse(fpv::ToVec3d(ambient_wind_world_mps));
    const fpv::Vec3f omega_body_f = fpv::ToVec3f(eng.state.omega_body_rad_s);

    // Fast-check damage epoch or mask mutations without 1 KB memcpy on undamaged ticks
    bool damage_dirty = (eng.state.damage.damage_epoch != eng.last_damage_epoch);
    if (!damage_dirty) {
        for (int m = 0; m < fpv::kMaxMotors; ++m) {
            for (int b = 0; b < kMaxBlades; ++b) {
                if (eng.rotors[m].intact_mask[b] != eng.state.damage.intact_mask[m][b]) {
                    damage_dirty = true;
                    break;
                }
            }
        }
    }
    if (damage_dirty) {
        for (int m = 0; m < fpv::kMaxMotors; ++m) {
            SyncDamageFromState(eng.rotors[m], m, eng.state.damage);
            ExportDamageMassProps(eng.rotors[m], m, eng.state.damage);
        }
        eng.last_damage_epoch = eng.state.damage.damage_epoch;
    }

    fpv::Vec3d net_aero_force_body{0.0, 0.0, 0.0};
    fpv::Vec3d net_aero_torque_body{0.0, 0.0, 0.0};
    fpv::Vec3f net_duct_force_body{0.0f, 0.0f, 0.0f};
    fpv::Vec3f net_duct_moment_body{0.0f, 0.0f, 0.0f};

    double aero_torque_for_pt[fpv::kMaxMotors]{};
    double prop_inertia_for_pt[fpv::kMaxMotors]{};
    double throttle_d[fpv::kMaxMotors]{};
    float  rotor_omega_signed[fpv::kMaxMotors]{};
    float  rotor_psi0[fpv::kMaxMotors]{};
    float  rotor_torque_f[fpv::kMaxMotors]{};

    float total_thrust_n = 0.0f;
    float max_tip_mach   = 0.0f;

    if (out_gpu_splat != nullptr) {
        out_gpu_splat->step_index   = eng.state.step_64k + 1ULL;
        out_gpu_splat->sim_time_ns  = eng.state.sim_time_ns + fpv::kMasterPhysicsStepNs;
        out_gpu_splat->active_count = fpv::kWakeProbeStations;
    }

    // 1. Evaluate 16-station BEMT + Shrouded Whoop Duct Aero across all 4 rotors
    for (int m = 0; m < fpv::kMaxMotors; ++m) {
        const fpv::Vec3f r_arm_f = eng.preset.motor_pos_body_m[m];
        const fpv::Vec3d r_arm_d = fpv::ToVec3d(r_arm_f);

        // Hub translational velocity in body frame: v_body + omega_body x r_arm
        const fpv::Vec3d v_hub_body_d = vel_body_d + eng.state.omega_body_rad_s.cross(r_arm_d);
        // Velocity relative to ambient wind (for open-air or wind baseline)
        const fpv::Vec3f v_hub_rel_wind = fpv::ToVec3f(v_hub_body_d - wind_body_d);

        // Optional GPU LBM 64-station wake velocity probe rotated into body frame
        fpv::Vec3f lbm_vel_body[kStations];
        const fpv::Vec3f* lbm_ptr = nullptr;
        if (wake_probe != nullptr) {
            const std::uint64_t valid_mask =
                static_cast<std::uint64_t>(wake_probe->valid_mask_lo) |
                (static_cast<std::uint64_t>(wake_probe->valid_mask_hi) << 32);
            bool any_valid = false;
            for (int i = 0; i < kStations; ++i) {
                const int idx = m * kStations + i;
                if (((valid_mask >> idx) & 1ULL) != 0ULL) {
                    const fpv::Vec3d u_b = q_bw.rotateInverse(fpv::ToVec3d(wake_probe->wake_vel_world_mps[idx]));
                    lbm_vel_body[i] = fpv::ToVec3f(u_b - wind_body_d);
                    any_valid = true;
                } else {
                    lbm_vel_body[i] = {0.0f, 0.0f, 0.0f};
                }
            }
            if (any_valid) lbm_ptr = lbm_vel_body;
        }

        const int8_t s_dir  = eng.powertrain.spin_dir[m];
        const float om_sgn  = static_cast<float>(static_cast<double>(s_dir) * eng.powertrain.omega_mag_rad_s[m]);
        const float psi0    = eng.state.rotors.azimuth_rad[m];

        const RotorStepOutput r_out = StepRotorBEMT(
            eng.rotors[m], s_dir, om_sgn, psi0,
            v_hub_rel_wind, omega_body_f, lbm_ptr,
            eng.air_density_kgm3, eng.air_viscosity_pas, dt_f);

        // Shrouded whoop duct lip suction, ram drag, and crosswind pitch-up moment
        const fpv::Vec3f v_rel_air_body = fpv::ToVec3f(wind_body_d - v_hub_body_d);
        const DuctAeroOutput d_out = EvalShroudedDuctAero(
            eng.duct, r_out.thrust_n, om_sgn, r_out.mean_v_ind_mps,
            v_rel_air_body, eng.air_density_kgm3);

        const fpv::Vec3d f_rotor_body = fpv::ToVec3d(r_out.hub_force_body_n + d_out.total_force_body_n);
        const fpv::Vec3d m_rotor_body = fpv::ToVec3d(r_out.hub_moment_body_nm + d_out.moment_body_nm);

        net_aero_force_body  += f_rotor_body;
        net_aero_torque_body += r_arm_d.cross(f_rotor_body) + m_rotor_body;
        net_duct_force_body  += d_out.total_force_body_n;
        net_duct_moment_body += d_out.moment_body_nm;

        total_thrust_n += r_out.thrust_n + d_out.lip_thrust_n;
        max_tip_mach    = std::max(max_tip_mach, r_out.max_tip_mach);

        aero_torque_for_pt[m]  = static_cast<double>(r_out.torque_aero_nm);
        prop_inertia_for_pt[m] = static_cast<double>(eng.rotors[m].rotor_prop_inertia_kgm2);
        const float cmd_m      = std::isfinite(throttle_cmd[m]) ? std::clamp(throttle_cmd[m], -1.0f, 1.0f) : 0.0f;
        throttle_d[m]          = static_cast<double>(cmd_m);
        rotor_omega_signed[m]  = om_sgn;
        rotor_psi0[m]          = psi0;
        rotor_torque_f[m]      = r_out.torque_aero_nm;

        eng.state.rotors.mean_beta_rad[m]  = r_out.mean_beta_rad;
        eng.state.rotors.mean_twist_rad[m] = r_out.mean_twist_rad;
        eng.state.rotors.thrust_n[m]       = r_out.thrust_n + d_out.lip_thrust_n;
        eng.state.rotors.torque_nm[m]      = r_out.torque_aero_nm;

        // Populate 64-station GPU LBM actuator-line reaction splat (force ON fluid = -force ON blade)
        if (out_gpu_splat != nullptr) {
            const float cp = std::cos(psi0);
            const float sp = std::sin(psi0);
            const float s_f = static_cast<float>(s_dir);
            const float e_adv_x = -s_f * sp;
            const float e_adv_y =  s_f * cp;
            const int nb = std::clamp(eng.rotors[m].num_blades, 1, kMaxBlades);
            for (int i = 0; i < kStations; ++i) {
                const int idx = m * kStations + i;
                const fpv::Vec3d p_loc = r_arm_d + fpv::Vec3d{
                    static_cast<double>(eng.rotors[m].r[i] * cp),
                    static_cast<double>(eng.rotors[m].r[i] * sp),
                    0.0
                };
                out_gpu_splat->pos_world[idx] = fpv::ToVec3f(eng.state.pos_world_m + q_bw.rotate(p_loc));

                // Sum station force across blades into disk annulus splat
                float fz_fluid = 0.0f;
                float ft_fluid = 0.0f;
                for (int b = 0; b < nb; ++b) {
                    fz_fluid -= eng.rotors[m].dT_station[b][i];
                    ft_fluid += eng.rotors[m].dFt_station[b][i];
                }
                const fpv::Vec3d f_b{static_cast<double>(ft_fluid * e_adv_x),
                                     static_cast<double>(ft_fluid * e_adv_y),
                                     static_cast<double>(fz_fluid)};
                out_gpu_splat->force_world_n[idx]   = fpv::ToVec3f(q_bw.rotate(f_b));
                out_gpu_splat->kernel_radius_m[idx] = std::max(0.05f, 2.0f * eng.rotors[m].dr[i]);
            }
        }
    }

    // 2. Airframe parasitic fuselage drag in body frame
    const fpv::Vec3d v_rel_body = vel_body_d - wind_body_d;
    const double q_dyn = 0.5 * static_cast<double>(eng.air_density_kgm3);
    const fpv::Vec3d f_drag_body{
        -q_dyn * eng.preset.drag_area_xyz_m2[0] * std::fabs(v_rel_body.x) * v_rel_body.x,
        -q_dyn * eng.preset.drag_area_xyz_m2[1] * std::fabs(v_rel_body.y) * v_rel_body.y,
        -q_dyn * eng.preset.drag_area_xyz_m2[2] * std::fabs(v_rel_body.z) * v_rel_body.z
    };
    net_aero_force_body += f_drag_body;

    // 3. Step stiff-safe fp64 2-RC battery + ESC + 4-motor powertrain
    const PowertrainStepOutput pt_out = StepPowertrain64kHz(
        eng.powertrain, eng.battery, eng.motor_esc,
        throttle_d, aero_torque_for_pt, prop_inertia_for_pt, dt_d);

    // Motor angular acceleration reaction torque & rotor spin angular momentum (for gyroscopic precession)
    fpv::Vec3d rotor_H_body{0.0, 0.0, 0.0};
    for (int m = 0; m < fpv::kMaxMotors; ++m) {
        const double J_tot = eng.motor_esc.motor_inertia_kgm2 + prop_inertia_for_pt[m];
        // Accelerating rotor in +Z (CCW) exerts -J*omega_dot reaction torque on airframe
        net_aero_torque_body.z -= J_tot * pt_out.omega_dot_signed[m];
        rotor_H_body.z         += J_tot * pt_out.omega_signed_rad_s[m];

        // Advance blade-0 azimuth angle cleanly in [0, 2*pi)
        const double psi_new = WrapTwoPi(static_cast<double>(eng.state.rotors.azimuth_rad[m])
                                         + pt_out.omega_signed_rad_s[m] * dt_d);
        eng.state.rotors.azimuth_rad[m] = static_cast<float>(psi_new);
    }

    // 4. Integrate fp64 6-DOF rigid body via RK4
    fpv::Vec3d total_force_world = q_bw.rotate(net_aero_force_body);
    fpv::Vec3d total_torque_body = net_aero_torque_body;
    if (external_force_world_n != nullptr)  total_force_world += *external_force_world_n;
    if (external_torque_body_nm != nullptr) total_torque_body += *external_torque_body_nm;

    fpv::Vec3d spec_force_body{};
    StepRigidBody6DOF_RK4(
        eng.state.pos_world_m,
        eng.state.vel_world_mps,
        eng.state.orientation,
        eng.state.omega_body_rad_s,
        spec_force_body,
        total_force_world,
        total_torque_body,
        rotor_H_body,
        static_cast<double>(eng.preset.mass_kg),
        fpv::ToVec3d(eng.preset.inertia_diag_kgm2),
        dt_d);

    if (eng.enable_ground_plane && eng.state.pos_world_m.z < eng.ground_z_m) {
        eng.state.pos_world_m.z = eng.ground_z_m;

        // 1. Vertical impact restitution with anti-chatter settling deadzone (no bounce oscillation)
        const double v_z_pre = eng.state.vel_world_mps.z;
        double v_z_post = v_z_pre;
        if (v_z_pre < -0.35) {
            constexpr double kSkidRestitution = 0.16; // Realistic TPU/carbon/battery-strap rebound
            v_z_post = -kSkidRestitution * v_z_pre;
        } else if (v_z_pre < 0.0) {
            v_z_post = 0.0;
        }
        eng.state.vel_world_mps.z = v_z_post;
        const double dv_z = std::max(0.0, v_z_post - v_z_pre);

        // 2. Normal support load & Coulomb horizontal skid friction (no ice skating, no Velcro glue)
        const double mass     = std::max(static_cast<double>(eng.preset.mass_kg), 1e-4);
        const double weight_n = mass * fpv::kGravityMps2;
        const double n_static = std::max(0.0, weight_n - total_force_world.z);
        const double j_normal = n_static * dt_d + mass * dv_z;
        const double contact_weight = std::clamp(n_static / weight_n, 0.0, 1.5);

        const double mu_k = (eng.preset.has_duct != 0u) ? 0.52 : 0.65;
        const double v_xy = std::hypot(eng.state.vel_world_mps.x, eng.state.vel_world_mps.y);
        fpv::Vec3d a_fric_world{0.0, 0.0, 0.0};
        if (v_xy > 1e-6 && j_normal > 0.0) {
            const double dv_fric = std::min(v_xy, mu_k * j_normal / mass);
            const double scale   = 1.0 - dv_fric / v_xy;
            const double a_mag   = dv_fric / dt_d;
            a_fric_world.x = -(eng.state.vel_world_mps.x / v_xy) * a_mag;
            a_fric_world.y = -(eng.state.vel_world_mps.y / v_xy) * a_mag;
            eng.state.vel_world_mps.x *= scale;
            eng.state.vel_world_mps.y *= scale;
        }

        // 3. Gentle resting skid/battery-strap uprighting torque & critically damped rotational friction
        if (contact_weight > 0.01) {
            // World +Z expressed in body frame: z_b x z_w_body = (-z_w_body.y, +z_w_body.x, 0)
            const fpv::Vec3d z_w_body = eng.state.orientation.rotateInverse(fpv::Vec3d{0.0, 0.0, 1.0});
            if (z_w_body.z > 0.35) {
                // Upright resting on skids/battery strap: gently level onto support polygon
                constexpr double kRightOmega = 14.0; // ~2.2 Hz natural frequency
                const double k_right = kRightOmega * kRightOmega * contact_weight;
                eng.state.omega_body_rad_s.x += dt_d * k_right * (-z_w_body.y);
                eng.state.omega_body_rad_s.y += dt_d * k_right * (+z_w_body.x);
            } else if (z_w_body.z < -0.35) {
                // Crashed upside-down: settle flat onto top plate without self-flipping
                constexpr double kInvOmega = 10.0;
                const double k_inv = kInvOmega * kInvOmega * contact_weight;
                eng.state.omega_body_rad_s.x += dt_d * k_inv * (+z_w_body.y);
                eng.state.omega_body_rad_s.y += dt_d * k_inv * (-z_w_body.x);
            }

            // Slightly overdamped ground rotational friction (zeta ~ 1.05 -> smooth zero-wobble settle)
            const double damp_xy = std::exp(-30.0 * contact_weight * dt_d);
            const double damp_z  = std::exp(-20.0 * contact_weight * dt_d);
            eng.state.omega_body_rad_s.x *= damp_xy;
            eng.state.omega_body_rad_s.y *= damp_xy;
            eng.state.omega_body_rad_s.z *= damp_z;
        }
        if (dv_z > 0.01) {
            const double imp_damp = std::exp(-1.5 * dv_z);
            eng.state.omega_body_rad_s *= imp_damp;
        }

        // 4. Physical IMU specific force (1g static support + bounded landing thump + skid braking)
        const double a_imp_z = std::min(dv_z / dt_d, 15.0 * fpv::kGravityMps2);
        const fpv::Vec3d a_total_world{
            total_force_world.x / mass + a_fric_world.x,
            total_force_world.y / mass + a_fric_world.y,
            total_force_world.z / mass + n_static / mass + a_imp_z
        };
        spec_force_body = eng.state.orientation.rotateInverse(a_total_world);
    }

    // 5. Step 64 kHz virtual MEMS IMU (1P + NbP vibration -> silicone grommet H_mount -> 2nd-order AAF)
    StepVirtualImu64kHz(
        eng.imu,
        eng.state.omega_body_rad_s,
        spec_force_body,
        eng.preset.inertia_diag_kgm2,
        eng.preset.mass_kg,
        eng.preset.motor_pos_body_m,
        eng.rotors,
        rotor_omega_signed,
        rotor_psi0,
        rotor_torque_f,
        dt_d);

    // 6. Update authoritative DroneState6DOF & assemble AeroFeedbackPacket
    eng.state.step_64k++;
    eng.state.sim_time_ns          += fpv::kMasterPhysicsStepNs;
    eng.state.accel_body_mps2       = spec_force_body;
    eng.state.total_force_world_n   = total_force_world;
    eng.state.total_torque_body_nm  = total_torque_body;
    ExportPowertrainToState(eng.powertrain, eng.motor_esc, eng.state);

    // Cheeseman-Bennett analytical ground-effect diagnostic ratio (T / T_OGE)
    const double h_agl = std::max(eng.state.pos_world_m.z - eng.ground_z_m, 0.25 * eng.preset.rotor_radius_m);
    const double r_over_4h = static_cast<double>(eng.preset.rotor_radius_m) / (4.0 * h_agl);
    const float  ige_ratio = static_cast<float>(1.0 / std::max(1.0 - r_over_4h * r_over_4h, 0.5));

    fpv::AeroFeedbackPacket fb{};
    fb.step_64k                = eng.state.step_64k;
    fb.sim_time_ns             = eng.state.sim_time_ns;
    for (int ax = 0; ax < 3; ++ax) {
        fb.gyro_raw_dps[ax] = eng.imu.last_gyro_raw_dps[ax];
        fb.gyro_aaf_dps[ax] = eng.imu.last_gyro_aaf_dps[ax];
        fb.acc_aaf_g[ax]    = eng.imu.last_acc_aaf_g[ax];
    }
    for (int m = 0; m < fpv::kMaxMotors; ++m) {
        fb.erpm[m] = eng.state.rotors.erpm[m];
    }
    fb.vbat_sag_v              = eng.state.vbat_sag_v;
    fb.vbat_ocv_v              = eng.state.vbat_ocv_v;
    fb.ibat_a                  = eng.state.ibat_a;
    fb.total_thrust_n          = total_thrust_n;
    fb.total_power_w           = static_cast<float>(pt_out.electrical_power_w);
    fb.max_tip_mach            = max_tip_mach;
    fb.ground_effect_ratio     = ige_ratio;
    fb.net_aero_force_world_n  = fpv::ToVec3f(q_bw.rotate(net_aero_force_body));
    fb.net_aero_torque_body_nm = fpv::ToVec3f(net_aero_torque_body);
    fb.duct_force_body_n       = net_duct_force_body;
    fb.duct_moment_body_nm     = net_duct_moment_body;
    return fb;
}

fpv::AeroFeedbackPacket StepQuadImuFrame(
    QuadPhysicsEngine64kHz& eng,
    const float throttle_cmd[fpv::kMaxMotors],
    const fpv::Vec3f& ambient_wind_world_mps,
    std::uint64_t& out_delta_us,
    const fpv::gpu::RotorWakeProbe64* wake_probe,
    const fpv::Vec3d* external_force_world_n,
    const fpv::Vec3d* external_torque_body_nm,
    fpv::gpu::RotorActuatorSplat64* out_gpu_splat) noexcept
{
    const std::uint32_t substeps = FpvImuDecimationFactor(eng.imu.cfg.imu_model); // 8 (8kHz) or 20 (3.2kHz)
    fpv::AeroFeedbackPacket fb{};
    for (std::uint32_t s = 0; s < substeps; ++s) {
        fb = StepQuadSubstep64kHz(
            eng, throttle_cmd, ambient_wind_world_mps,
            wake_probe, external_force_world_n, external_torque_body_nm,
            (s + 1u == substeps) ? out_gpu_splat : nullptr);
    }

    // Exact integer microsecond tracking: 125 us at 8 kHz; alternating 312/313 us at 3.2 kHz (0 drift)
    const std::uint64_t target_us = eng.state.sim_time_ns / 1000ULL;
    out_delta_us                  = target_us - eng.reported_imu_time_us;
    eng.reported_imu_time_us      = target_us;
    return fb;
}

} // namespace fpv::aero
