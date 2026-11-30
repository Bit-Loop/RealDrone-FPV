// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// Copyright (c) 2026 RealDrone-FPV (libfpv-hetero)
//
// Workstream 2.1: Stiff-Safe fp64 2-RC Thevenin LiHV/LiPo Battery Sag Model
// (1S Z-Fold BT2.0, 1S Legacy PH2.0, 4S XT30, 6S XT60) + Bluejay / BLHeli_32 / AM32
// ESC PWM, Back-EMF, Regenerative Braking & Copper Winding Thermal Model.

#pragma once

#include "libfpv_hetero/types.h"

#include <cstdint>

namespace fpv::aero {

enum class EscFirmwareType : std::uint8_t {
    Bluejay  = 0,
    BLHeli32 = 1,
    AM32     = 2
};

struct BatteryParams {
    fpv::BatteryPresetClass preset_class = fpv::BatteryPresetClass::Freestyle6S_XT60;
    int    series_cells      = 6;
    bool   is_lihv           = false;
    double cell_v_max        = 4.20;
    double cell_v_min        = 2.60;
    double capacity_ah       = 1.300;
    double r0_ref_ohm        = 0.0048;   // Per-cell ohmic resistance at 25C, full SoC [Ohm]
    double r_harness_ohm     = 0.0016;   // Connector + pigtail resistance [Ohm]
    double tau1_s            = 0.25;     // Fast electrochemical RC time constant [s]
    double r1_cell_ohm       = 0.0020;   // Fast polarization resistance per cell [Ohm]
    double tau2_s            = 5.0;      // Slow diffusion RC time constant [s]
    double r2_cell_ohm       = 0.0035;   // Slow polarization resistance per cell [Ohm]
    double quiescent_load_a  = 0.45;     // FC + VTX + RX avionics bus draw [A]
    double thermal_cap_j_k   = 180.0;    // Pack thermal capacitance [J/K]
    double thermal_res_k_w   = 6.0;      // Pack-to-ambient thermal resistance [K/W]
    double ambient_temp_c    = 25.0;
};

struct MotorEscParams {
    EscFirmwareType esc_type     = EscFirmwareType::BLHeli32;
    bool   active_braking        = true;     // Synchronous damped light (regenerative braking)
    double kv_rpm_per_v          = 1950.0;
    double rm_ref_ohm            = 0.058;    // Phase-to-phase copper resistance at 25C [Ohm]
    double r_esc_ohm             = 0.008;    // ESC MOSFET + trace effective resistance [Ohm]
    double inductance_h          = 1.2e-5;   // Winding inductance L_m [H]
    double i0_a                  = 1.1;      // No-load iron/bearing loss current [A]
    double i_max_a               = 55.0;     // ESC peak phase current limit [A]
    double motor_inertia_kgm2    = 4.8e-6;   // Bell + magnet spin inertia [kg*m^2]
    double pwm_freq_hz           = 48000.0;  // ESC PWM carrier frequency [Hz]
    double deadtime_v_drop       = 0.06;     // Switching deadtime / body-diode voltage drop [V]
    double copper_c_th_j_k       = 12.0;     // Stator copper thermal capacitance [J/K]
    double stator_g_th0_w_k      = 0.12;     // Still-air stator thermal conductance [W/K]
    double stator_g_conv_w_k_rad = 1.6e-4;   // Propwash convective cooling per |rad/s| [W/(K*rad/s)]
    int    pole_pairs            = 7;        // 14-pole motor -> 7 pole pairs
};

struct PowertrainState {
    // Battery state (fp64)
    double soc_0_1       = 1.0;
    double v_p1_v        = 0.0;     // Per-cell fast RC polarization voltage [V]
    double v_p2_v        = 0.0;     // Per-cell slow RC polarization voltage [V]
    double cell_temp_c   = 25.0;
    double v_ocv_pack_v  = 25.2;
    double v_bus_v       = 25.2;
    double i_pack_a      = 0.0;
    double mah_drawn     = 0.0;

    // Per-motor state (fp64) — shaft speed omega_mag_rad_s is positive in design spin direction,
    // negative in Turtle Mode reverse spin; signed world/body shaft speed = spin_dir * omega_mag.
    double omega_mag_rad_s[fpv::kMaxMotors]{};
    double omega_dot_rad_s2[fpv::kMaxMotors]{};
    double phase_current_a[fpv::kMaxMotors]{};
    double bus_current_a[fpv::kMaxMotors]{};
    double motor_torque_nm[fpv::kMaxMotors]{};
    double winding_temp_c[fpv::kMaxMotors]{25.0, 25.0, 25.0, 25.0};
    double duty_filtered[fpv::kMaxMotors]{};
    int8_t spin_dir[fpv::kMaxMotors]{+1, -1, -1, +1};
};

struct PowertrainStepOutput {
    double v_bus_v;
    double v_ocv_v;
    double i_pack_a;
    double electrical_power_w;
    double regen_power_w;                       // Positive when net energy returns into pack
    double omega_signed_rad_s[fpv::kMaxMotors]; // Signed shaft speed (+CCW, -CW)
    double omega_dot_signed[fpv::kMaxMotors];   // Signed shaft acceleration for reaction torque
    double rpm[fpv::kMaxMotors];
    double erpm[fpv::kMaxMotors];
    double phase_current_a[fpv::kMaxMotors];
    double winding_temp_c[fpv::kMaxMotors];
};

// Construct battery preset matching ARCHITECTURE_AND_MATH.md Section 2.1 table
BatteryParams MakeBatteryPreset(fpv::BatteryPresetClass cls) noexcept;

// Construct battery & motor/ESC params from canonical SimPresetParams
BatteryParams  MakeBatteryParamsFromPreset(const fpv::SimPresetParams& preset) noexcept;
MotorEscParams MakeMotorEscParamsFromPreset(const fpv::SimPresetParams& preset) noexcept;

// Initialize powertrain state at given initial SoC [0..1] and ambient temperature [deg C]
void InitPowertrainState(
    PowertrainState& st,
    const BatteryParams& bat,
    const MotorEscParams& mot,
    const int8_t spin_dir[fpv::kMaxMotors],
    double initial_soc = 1.0,
    double ambient_temp_c = 25.0) noexcept;

// Exact LiHV / LiPo per-cell open-circuit voltage V_OCV(z)
double EvalCellOcvVolts(double soc_0_1, bool is_lihv, double cell_v_max) noexcept;

// Exact per-cell internal resistance R_cell(z, T_c)
double EvalCellResistanceOhm(const BatteryParams& bat, double soc_0_1, double temp_c) noexcept;

// Stiff-safe standalone battery step for a prescribed total pack current i_tot_a (useful for unit tests)
void StepBatteryOnly(
    PowertrainState& st,
    const BatteryParams& bat,
    double i_tot_a,
    double dt_s) noexcept;

// Full coupled 4-motor ESC + 2-RC battery + thermal + shaft dynamics step in fp64.
// throttle_cmd[m] in [-1, 1] (negative for Turtle Mode / 3D reverse).
// aero_torque_nm[m] is signed relative to design spin direction (+ resists forward spin).
// prop_inertia_kgm2[m] is surviving propeller spin inertia from BladeSpanSoA.
PowertrainStepOutput StepPowertrain64kHz(
    PowertrainState& st,
    const BatteryParams& bat,
    const MotorEscParams& mot,
    const double throttle_cmd[fpv::kMaxMotors],
    const double aero_torque_nm[fpv::kMaxMotors],
    const double prop_inertia_kgm2[fpv::kMaxMotors],
    double dt_s) noexcept;

// Export battery & motor telemetry into canonical DroneState6DOF
void ExportPowertrainToState(const PowertrainState& st, const MotorEscParams& mot, fpv::DroneState6DOF& dst) noexcept;

} // namespace fpv::aero
