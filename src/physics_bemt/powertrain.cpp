// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// Copyright (c) 2026 RealDrone-FPV (libfpv-hetero)

#include "powertrain.h"

#include <algorithm>
#include <cmath>

namespace fpv::aero {

namespace {

constexpr double kTwoPi = fpv::kTwoPi;
constexpr double kCopperTempCoeff = 0.00393; // Copper resistance alpha [1/K]

inline double Clampd(double v, double lo, double hi) noexcept {
    if (!std::isfinite(v)) return lo;
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline double SafeFinited(double v, double fallback = 0.0) noexcept {
    return std::isfinite(v) ? v : fallback;
}

} // namespace

BatteryParams MakeBatteryPreset(fpv::BatteryPresetClass cls) noexcept {
    BatteryParams b{};
    b.preset_class   = cls;
    b.ambient_temp_c = 25.0;

    switch (cls) {
        case fpv::BatteryPresetClass::Whoop1S_LiHV_BT20:
            // 1S Z-Fold LiHV BT2.0: 4.35V, 0.300 Ah, R0=19.0 mOhm, R_harness=3.5 mOhm,
            // (0.35s, 6 mOhm) / (6.0s, 11 mOhm)
            b.series_cells     = 1;
            b.is_lihv          = true;
            b.cell_v_max       = 4.35;
            b.cell_v_min       = 2.65;
            b.capacity_ah      = 0.300;
            b.r0_ref_ohm       = 0.0190;
            b.r_harness_ohm    = 0.0035;
            b.tau1_s           = 0.35;
            b.r1_cell_ohm      = 0.0060;
            b.tau2_s           = 6.0;
            b.r2_cell_ohm      = 0.0110;
            b.quiescent_load_a = 0.32;
            b.thermal_cap_j_k  = 9.5;
            b.thermal_res_k_w  = 22.0;
            break;

        case fpv::BatteryPresetClass::Whoop1S_LiHV_PH20:
            // Legacy 1S PH2.0: 4.35V, 0.300 Ah, R0=31.0 mOhm, R_harness=18.0 mOhm,
            // (0.45s, 9 mOhm) / (8.0s, 18 mOhm)
            b.series_cells     = 1;
            b.is_lihv          = true;
            b.cell_v_max       = 4.35;
            b.cell_v_min       = 2.65;
            b.capacity_ah      = 0.300;
            b.r0_ref_ohm       = 0.0310;
            b.r_harness_ohm    = 0.0180;
            b.tau1_s           = 0.45;
            b.r1_cell_ohm      = 0.0090;
            b.tau2_s           = 8.0;
            b.r2_cell_ohm      = 0.0180;
            b.quiescent_load_a = 0.32;
            b.thermal_cap_j_k  = 9.5;
            b.thermal_res_k_w  = 22.0;
            break;

        case fpv::BatteryPresetClass::Freestyle4S_XT30:
            // 3.5" Freestyle 4S XT30: 4.20V, 0.650 Ah, R0=11.5 mOhm, R_harness=2.8 mOhm,
            // (0.30s, 4 mOhm) / (5.5s, 7 mOhm)
            b.series_cells     = 4;
            b.is_lihv          = false;
            b.cell_v_max       = 4.20;
            b.cell_v_min       = 2.60;
            b.capacity_ah      = 0.650;
            b.r0_ref_ohm       = 0.0115;
            b.r_harness_ohm    = 0.0028;
            b.tau1_s           = 0.30;
            b.r1_cell_ohm      = 0.0040;
            b.tau2_s           = 5.5;
            b.r2_cell_ohm      = 0.0070;
            b.quiescent_load_a = 0.40;
            b.thermal_cap_j_k  = 78.0;
            b.thermal_res_k_w  = 9.5;
            break;

        case fpv::BatteryPresetClass::Freestyle6S_XT60:
        case fpv::BatteryPresetClass::Custom:
        default:
            // 5.1" Freestyle 6S XT60: 4.20V, 1.300 Ah, R0=4.8 mOhm, R_harness=1.6 mOhm,
            // (0.25s, 2 mOhm) / (5.0s, 3.5 mOhm)
            b.series_cells     = 6;
            b.is_lihv          = false;
            b.cell_v_max       = 4.20;
            b.cell_v_min       = 2.60;
            b.capacity_ah      = 1.300;
            b.r0_ref_ohm       = 0.0048;
            b.r_harness_ohm    = 0.0016;
            b.tau1_s           = 0.25;
            b.r1_cell_ohm      = 0.0020;
            b.tau2_s           = 5.0;
            b.r2_cell_ohm      = 0.0035;
            b.quiescent_load_a = 0.45;
            b.thermal_cap_j_k  = 210.0;
            b.thermal_res_k_w  = 5.5;
            break;
    }
    return b;
}

BatteryParams MakeBatteryParamsFromPreset(const fpv::SimPresetParams& preset) noexcept {
    BatteryParams b = MakeBatteryPreset(preset.battery_class);
    b.series_cells  = std::max(1, static_cast<int>(preset.series_cells));
    b.is_lihv       = (preset.is_lihv != 0u);
    b.cell_v_max    = preset.cell_v_max;
    b.capacity_ah   = std::max(static_cast<double>(preset.capacity_ah), 0.05);
    b.r0_ref_ohm    = std::max(static_cast<double>(preset.r0_cell_ohm), 1e-4);
    b.r_harness_ohm = std::max(static_cast<double>(preset.r_harness_ohm), 0.0);
    b.tau1_s        = std::max(static_cast<double>(preset.tau1_s), 1e-3);
    b.r1_cell_ohm   = std::max(static_cast<double>(preset.r1_cell_ohm), 0.0);
    b.tau2_s        = std::max(static_cast<double>(preset.tau2_s), 1e-2);
    b.r2_cell_ohm   = std::max(static_cast<double>(preset.r2_cell_ohm), 0.0);
    return b;
}

MotorEscParams MakeMotorEscParamsFromPreset(const fpv::SimPresetParams& preset) noexcept {
    MotorEscParams m{};
    m.kv_rpm_per_v       = std::max(static_cast<double>(preset.motor_kv_rpm_v), 100.0);
    m.rm_ref_ohm         = std::max(static_cast<double>(preset.motor_rm_ohm), 1e-3);
    m.i0_a               = std::max(static_cast<double>(preset.motor_i0_a), 0.01);
    m.motor_inertia_kgm2 = std::max(static_cast<double>(preset.motor_inertia_kgm2), 1e-9);
    m.pole_pairs         = std::max(1, static_cast<int>(preset.motor_pole_pairs));
    m.active_braking     = true;

    if (preset.preset_class == fpv::DronePresetClass::Whoop31_40mm) {
        m.esc_type              = EscFirmwareType::Bluejay;
        m.r_esc_ohm             = 0.028;
        m.inductance_h          = 4.5e-6;
        m.i_max_a               = 8.0;
        m.pwm_freq_hz           = 96000.0;
        m.deadtime_v_drop       = 0.04;
        m.copper_c_th_j_k       = 1.2;
        m.stator_g_th0_w_k      = 0.035;
        m.stator_g_conv_w_k_rad = 1.8e-5;
    } else if (preset.preset_class == fpv::DronePresetClass::Freestyle35In) {
        m.esc_type              = EscFirmwareType::AM32;
        m.r_esc_ohm             = 0.012;
        m.inductance_h          = 8.5e-6;
        m.i_max_a               = 35.0;
        m.pwm_freq_hz           = 48000.0;
        m.deadtime_v_drop       = 0.05;
        m.copper_c_th_j_k       = 5.5;
        m.stator_g_th0_w_k      = 0.075;
        m.stator_g_conv_w_k_rad = 8.0e-5;
    } else {
        m.esc_type              = EscFirmwareType::BLHeli32;
        m.r_esc_ohm             = 0.008;
        m.inductance_h          = 1.2e-5;
        m.i_max_a               = 60.0;
        m.pwm_freq_hz           = 48000.0;
        m.deadtime_v_drop       = 0.06;
        m.copper_c_th_j_k       = 14.0;
        m.stator_g_th0_w_k      = 0.14;
        m.stator_g_conv_w_k_rad = 1.8e-4;
    }
    return m;
}

double EvalCellOcvVolts(double soc_0_1, bool is_lihv, double cell_v_max) noexcept {
    const double z  = Clampd(soc_0_1, 0.0, 1.0);
    const double z2 = z * z;
    const double z4 = z2 * z2;

    // ARCHITECTURE_AND_MATH.md Eq. (400):
    // V_OCV^LiHV(z) = 3.30 + 1.05*z - 0.42*z*(1-z) + 0.18*z^4 - 0.038 / max(z, 0.025)
    double v = 3.30 + 1.05 * z - 0.42 * z * (1.0 - z) + 0.18 * z4 - 0.038 / std::max(z, 0.025);
    if (!is_lihv) {
        // Standard 4.20V LiPo chemistry lies ~0.12-0.15V below 4.35V LiHV at high SoC
        v -= 0.15 * (0.35 + 0.65 * z);
    }
    return Clampd(v, 2.50, cell_v_max);
}

double EvalCellResistanceOhm(const BatteryParams& bat, double soc_0_1, double temp_c) noexcept {
    const double z = Clampd(soc_0_1, 0.0, 1.0);
    // Low-SoC diffusion knee + Arrhenius temperature dependence (reference 25 C = 298.15 K)
    const double soc_factor  = 1.0 + 0.85 * std::exp(-8.0 * z) + 0.15 * (1.0 - z);
    const double temp_k      = Clampd(temp_c + 273.15, 243.15, 363.15);
    const double temp_factor = std::exp(1800.0 * (1.0 / temp_k - 1.0 / 298.15));
    return bat.r0_ref_ohm * soc_factor * temp_factor;
}

void InitPowertrainState(
    PowertrainState& st,
    const BatteryParams& bat,
    const MotorEscParams& /*mot*/,
    const int8_t spin_dir[fpv::kMaxMotors],
    double initial_soc,
    double ambient_temp_c) noexcept
{
    st = PowertrainState{};
    st.soc_0_1      = Clampd(initial_soc, 0.0, 1.0);
    st.cell_temp_c  = ambient_temp_c;
    st.v_ocv_pack_v = static_cast<double>(bat.series_cells) * EvalCellOcvVolts(st.soc_0_1, bat.is_lihv, bat.cell_v_max);
    st.v_bus_v      = st.v_ocv_pack_v;

    for (int m = 0; m < fpv::kMaxMotors; ++m) {
        st.spin_dir[m]       = (spin_dir && spin_dir[m] < 0) ? -1 : +1;
        st.winding_temp_c[m] = ambient_temp_c;
    }
}

void StepBatteryOnly(
    PowertrainState& st,
    const BatteryParams& bat,
    double i_tot_a,
    double dt_s) noexcept
{
    i_tot_a = Clampd(SafeFinited(i_tot_a), -500.0, 500.0);
    dt_s    = Clampd(SafeFinited(dt_s), 0.0, 0.05);
    const double ns      = static_cast<double>(bat.series_cells);
    const double r_cell  = EvalCellResistanceOhm(bat, st.soc_0_1, st.cell_temp_c);
    const double v_ocv_c = EvalCellOcvVolts(st.soc_0_1, bat.is_lihv, bat.cell_v_max);

    // Exact zero-order-hold exponential integration of 2-RC polarization voltages (stiff-safe)
    const double e1 = std::exp(-dt_s / std::max(bat.tau1_s, 1e-6));
    const double e2 = std::exp(-dt_s / std::max(bat.tau2_s, 1e-6));
    st.v_p1_v = e1 * st.v_p1_v + (1.0 - e1) * bat.r1_cell_ohm * i_tot_a;
    st.v_p2_v = e2 * st.v_p2_v + (1.0 - e2) * bat.r2_cell_ohm * i_tot_a;

    // Coulomb counting SoC & mAh drawn
    const double d_ah = (i_tot_a * dt_s) / 3600.0;
    st.soc_0_1   = Clampd(st.soc_0_1 - d_ah / std::max(bat.capacity_ah, 1e-3), 0.0, 1.0);
    st.mah_drawn = std::max(0.0, st.mah_drawn + d_ah * 1000.0);

    // Pack self-heating (Joule + polarization loss) & ambient cooling
    const double p_heat_pack = ns * (i_tot_a * i_tot_a * r_cell + std::fabs(i_tot_a * (st.v_p1_v + st.v_p2_v)));
    const double p_cool_pack = (st.cell_temp_c - bat.ambient_temp_c) / std::max(bat.thermal_res_k_w, 0.1);
    st.cell_temp_c = Clampd(st.cell_temp_c + dt_s * (p_heat_pack - p_cool_pack) / std::max(bat.thermal_cap_j_k, 1.0),
                            -20.0, 110.0);

    const double v_ocv_new = EvalCellOcvVolts(st.soc_0_1, bat.is_lihv, bat.cell_v_max);
    st.v_ocv_pack_v = ns * v_ocv_new;
    st.i_pack_a     = i_tot_a;
    const double v_bus_raw = ns * (v_ocv_c - i_tot_a * r_cell - st.v_p1_v - st.v_p2_v) - i_tot_a * bat.r_harness_ohm;
    // Clamp lower bound at 0.5V/cell (brownout floor) and upper bound at 1.08*Vmax (TVS/capacitors)
    st.v_bus_v = Clampd(v_bus_raw, ns * 0.5, ns * bat.cell_v_max * 1.08);
}

PowertrainStepOutput StepPowertrain64kHz(
    PowertrainState& st,
    const BatteryParams& bat,
    const MotorEscParams& mot,
    const double throttle_cmd[fpv::kMaxMotors],
    const double aero_torque_nm[fpv::kMaxMotors],
    const double prop_inertia_kgm2[fpv::kMaxMotors],
    double dt_s) noexcept
{
    PowertrainStepOutput out{};

    dt_s = Clampd(dt_s, 1e-9, 0.01);
    const double ns      = static_cast<double>(bat.series_cells);
    const double v_ocv_c = EvalCellOcvVolts(st.soc_0_1, bat.is_lihv, bat.cell_v_max);
    const double r_cell  = EvalCellResistanceOhm(bat, st.soc_0_1, st.cell_temp_c);

    // Pre-step unloaded terminal voltage behind series resistance (including current Vp1, Vp2)
    const double v_ocv_eff  = ns * (v_ocv_c - st.v_p1_v - st.v_p2_v);
    const double r_bus_eff  = ns * r_cell + bat.r_harness_ohm;

    // Motor electrical constants: Ke = Kt = 60 / (2*pi*KV) [V/(rad/s) == N*m/A]
    const double ke = 60.0 / (kTwoPi * std::max(mot.kv_rpm_per_v, 10.0));
    const double kt = ke * 0.965; // Trapezoidal/BLDC commutation factor

    // ESC PWM duty slew (models commutation latency / Bluejay vs BLHeli_32 / AM32 step response)
    const double pwm_tau = (mot.esc_type == EscFirmwareType::Bluejay)  ? 6.0e-5 :
                           (mot.esc_type == EscFirmwareType::AM32)     ? 8.0e-5 : 7.0e-5;
    const double pwm_alpha = 1.0 - std::exp(-dt_s / pwm_tau);

    double u[fpv::kMaxMotors];
    double r_tot[fpv::kMaxMotors];
    double a_lin[fpv::kMaxMotors];
    double b_lin[fpv::kMaxMotors];

    double sum_A = bat.quiescent_load_a;
    double sum_B = 0.0;

    // 1. Build closed-form exponential-Euler linear relation I_m(V_bus) = a_lin[m] + b_lin[m] * V_bus
    for (int m = 0; m < fpv::kMaxMotors; ++m) {
        const double cmd = Clampd(SafeFinited(throttle_cmd[m]), -1.0, 1.0);
        st.duty_filtered[m] += pwm_alpha * (cmd - st.duty_filtered[m]);
        u[m] = st.duty_filtered[m];

        const double rm_t = mot.rm_ref_ohm * (1.0 + kCopperTempCoeff * (st.winding_temp_c[m] - 25.0));
        r_tot[m] = std::max(rm_t + mot.r_esc_ohm, 1e-4);

        const double L_m      = std::max(mot.inductance_h, 1e-9);
        const double exp_e    = std::exp(-dt_s * r_tot[m] / L_m);
        const double one_m_e  = 1.0 - exp_e;
        const double back_emf = ke * st.omega_mag_rad_s[m];
        const double v_dead   = (std::fabs(u[m]) > 1e-4) ? std::copysign(mot.deadtime_v_drop, u[m]) : 0.0;

        a_lin[m] = exp_e * st.phase_current_a[m] - one_m_e * (back_emf + v_dead) / r_tot[m];
        b_lin[m] = one_m_e * u[m] / r_tot[m];

        sum_A += u[m] * a_lin[m];
        sum_B += u[m] * b_lin[m]; // Always >= 0 since u[m]^2 >= 0
    }

    // 2. Simultaneous closed-form bus voltage solve (unconditionally stiff-safe)
    double v_bus = (v_ocv_eff - r_bus_eff * sum_A) / (1.0 + r_bus_eff * std::max(sum_B, 0.0));
    v_bus = Clampd(v_bus, ns * 0.5, ns * bat.cell_v_max * 1.08);

    // 3. Evaluate clamped phase currents, regenerative bus current, motor torques, shaft & thermal ODEs
    double i_pack_total = bat.quiescent_load_a;
    double regen_power  = 0.0;

    for (int m = 0; m < fpv::kMaxMotors; ++m) {
        double i_phase = a_lin[m] + b_lin[m] * v_bus;

        // If damped light / active braking is disabled, block reverse braking current
        if (!mot.active_braking) {
            if (u[m] >= 0.0 && i_phase < 0.0) i_phase = 0.0;
            if (u[m] <= 0.0 && i_phase > 0.0) i_phase = 0.0;
        }
        i_phase = Clampd(i_phase, -mot.i_max_a, mot.i_max_a);

        // Bus current through synchronous PWM bridge: I_bus_m = u_m * I_phase_m
        // When braking (u_m > 0, E_m > u_m * V_bus => I_phase < 0), I_bus_m < 0 (energy returns to pack!)
        // In 3D reverse braking (u_m < 0, E_m < u_m * V_bus => I_phase > 0), I_bus_m < 0 (regen works in 3D too!)
        const double i_bus_m = u[m] * i_phase;
        st.phase_current_a[m] = i_phase;
        st.bus_current_a[m]   = i_bus_m;
        i_pack_total         += i_bus_m;
        if (i_bus_m < 0.0) {
            regen_power += (-i_bus_m) * v_bus;
        }

        // Electromagnetic torque minus smooth no-load iron/bearing friction
        const double omega_m  = SafeFinited(st.omega_mag_rad_s[m]);
        const double tau_loss = kt * mot.i0_a * std::tanh(omega_m / 60.0);
        const double tau_em   = kt * i_phase - tau_loss;
        st.motor_torque_nm[m] = tau_em;

        // Rotor + bell shaft angular acceleration (q_aero > 0 opposes +omega_m, q_aero < 0 opposes -omega_m)
        const double q_aero = SafeFinited(aero_torque_nm[m]);
        const double j_prop = std::max(SafeFinited(prop_inertia_kgm2[m]), 0.0);
        const double J_tot  = std::max(mot.motor_inertia_kgm2 + j_prop, 1e-9);
        const double omega_dot = (tau_em - q_aero) / J_tot;
        st.omega_dot_rad_s2[m] = omega_dot;
        st.omega_mag_rad_s[m]  = Clampd(omega_m + dt_s * omega_dot, -25000.0, 25000.0);

        // Copper winding thermal ODE (I^2*R + core loss - propwash convection)
        const double rm_t    = mot.rm_ref_ohm * (1.0 + kCopperTempCoeff * (st.winding_temp_c[m] - 25.0));
        const double p_cu    = i_phase * i_phase * rm_t;
        const double p_core  = std::fabs(tau_loss * omega_m);
        const double g_cool  = mot.stator_g_th0_w_k + mot.stator_g_conv_w_k_rad * std::fabs(st.omega_mag_rad_s[m]);
        const double p_cool  = g_cool * (st.winding_temp_c[m] - bat.ambient_temp_c);
        st.winding_temp_c[m] = Clampd(
            st.winding_temp_c[m] + dt_s * (p_cu + p_core - p_cool) / std::max(mot.copper_c_th_j_k, 0.1),
            -20.0, 220.0);

        const double s_dir = static_cast<double>(st.spin_dir[m]);
        const double omega_signed = s_dir * st.omega_mag_rad_s[m];
        const double rpm_abs      = std::fabs(st.omega_mag_rad_s[m]) * (60.0 / kTwoPi);

        out.omega_signed_rad_s[m] = omega_signed;
        out.omega_dot_signed[m]   = s_dir * omega_dot;
        out.rpm[m]                = rpm_abs;
        out.erpm[m]               = rpm_abs * static_cast<double>(mot.pole_pairs);
        out.phase_current_a[m]    = i_phase;
        out.winding_temp_c[m]     = st.winding_temp_c[m];
    }

    // 4. Advance stiff-safe 2-RC battery polarization, SoC, and thermal state with actual total pack current
    StepBatteryOnly(st, bat, i_pack_total, dt_s);

    out.v_bus_v            = st.v_bus_v;
    out.v_ocv_v            = st.v_ocv_pack_v;
    out.i_pack_a           = st.i_pack_a;
    out.electrical_power_w = st.v_bus_v * st.i_pack_a;
    out.regen_power_w      = regen_power;
    return out;
}

void ExportPowertrainToState(const PowertrainState& st, const MotorEscParams& mot, fpv::DroneState6DOF& dst) noexcept {
    dst.vbat_sag_v  = static_cast<float>(st.v_bus_v);
    dst.vbat_ocv_v  = static_cast<float>(st.v_ocv_pack_v);
    dst.ibat_a      = static_cast<float>(st.i_pack_a);
    dst.soc_0_1     = static_cast<float>(st.soc_0_1);
    dst.v_p1_v      = static_cast<float>(st.v_p1_v);
    dst.v_p2_v      = static_cast<float>(st.v_p2_v);
    dst.cell_temp_c = static_cast<float>(st.cell_temp_c);
    dst.mah_drawn   = static_cast<float>(st.mah_drawn);

    for (int m = 0; m < fpv::kMaxMotors; ++m) {
        const double s_dir = static_cast<double>(st.spin_dir[m]);
        const double rpm   = std::fabs(st.omega_mag_rad_s[m]) * (60.0 / kTwoPi);
        dst.rotors.omega_rad_s[m]    = static_cast<float>(s_dir * st.omega_mag_rad_s[m]);
        dst.rotors.rpm[m]            = static_cast<float>(rpm);
        dst.rotors.erpm[m]           = static_cast<float>(rpm * static_cast<double>(mot.pole_pairs));
        dst.rotors.motor_current_a[m]= static_cast<float>(st.phase_current_a[m]);
        dst.rotors.winding_temp_c[m] = static_cast<float>(st.winding_temp_c[m]);
        dst.rotors.throttle_cmd[m]   = static_cast<float>(st.duty_filtered[m]);
        dst.rotors.spin_dir[m]       = st.spin_dir[m];
    }
}

} // namespace fpv::aero
