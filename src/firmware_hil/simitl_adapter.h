// SPDX-License-Identifier: GPL-3.0-or-later
//
// RealDrone-FPV (libfpv-hetero) — SimITL (Betaflight 2025.12) HIL Adapter
//
// Bridges C11 FpvFirmwareVTable cleanly onto third_party/libfpv's SimITL +
// Betaflight 2025.12 patches (bidirectional eRPM telemetry via simSetMotorRpm,
// RX_FRAME_COMPLETE/RX_FRAME_DROPPED gating, bfb_rc_link_stats, and 8 kHz
// lock-free FpvBlackboxRing logging).
//
// When compiled without REALDRONE_WITH_SIMITL_BETAFLIGHT, executes a deterministic
// Betaflight-faithful software Acro PIDF + PT3 RC smoothing + RPM dynamic notch +
// .bbl logger so Stage 1 unit tests and standalone testbeds run at full speed.

#pragma once

#include <cstdint>
#include <string>

#include "libfpv_hetero/firmware_vtable.h"
#include "libfpv_hetero/types.h"

namespace fpv::hil {

struct SimitlPidConfig {
    float max_rate_dps[3]           = {670.0f, 670.0f, 520.0f}; // Roll, Pitch, Yaw [deg/s]
    float kp[3]                     = {0.00115f, 0.00125f, 0.00145f};
    float ki[3]                     = {0.00220f, 0.00230f, 0.00180f};
    float kd[3]                     = {0.000022f, 0.000025f, 0.0f};
    float kff[3]                    = {0.00018f, 0.00020f, 0.00010f};
    float motor_idle_0_1            = 0.055f;
    float gyro_lpf_hz               = 250.0f;
    float dterm_lpf_hz              = 120.0f;
    float rpm_notch_q               = 5.0f;
    uint32_t motor_pole_pairs       = 7u;
    uint32_t failsafe_drops         = 50u;   // Consecutive dropped CRSF frames before RXLOSS failsafe
    bool     require_low_thr_arm    = false;
    bool     enable_rpm_notch       = true;

    // Betaflight Actual Rates (smooth center precision + crisp full-stick flips/rolls)
    float center_sensitivity_dps[3] = {180.0f, 180.0f, 160.0f}; // Roll, Pitch, Yaw [deg/s]
    float rate_expo[3]              = {0.55f, 0.55f, 0.55f};    // Actual Rates expo [0..1]
    bool  enable_actual_rates       = true;

    // Betaflight Airmode dynamic Quad-X mixer desaturation (normal [idle,1] & 3D [-1,+1])
    bool  enable_airmode            = true;

    // Betaflight I-Term Relax (suppresses I windup during rapid stick snaps > 40 deg/s)
    bool  enable_iterm_relax        = true;
    float iterm_relax_cutoff_hz     = 15.0f;  // Setpoint HPF corner frequency [Hz]
    float iterm_relax_threshold_dps = 40.0f;  // Full I-term relaxation threshold [deg/s]

    // Betaflight TPA (Throttle PID Attenuation above 65% throttle)
    bool  enable_tpa                = true;
    float tpa_breakpoint            = 0.65f;  // Normalized throttle [0..1]
    float tpa_rate                  = 0.45f;  // Max P/D attenuation fraction at 100% throttle

    // Betaflight Anti-Gravity (brief I-gain boost on rapid throttle punch)
    bool  enable_anti_gravity       = true;
    float anti_gravity_gain         = 3.0f;   // Extra I-gain boost multiplier (effective 1 + gain)
    float anti_gravity_cutoff_hz    = 8.0f;   // Throttle LPF corner [Hz]

    // LEVEL (ANGLE) self-leveling & 3D Bidirectional mode parameters
    float angle_max_deg             = 55.0f;  // Full-stick target bank/pitch angle [deg]
    float angle_strength            = 5.0f;   // Outer angle loop gain [(deg/s) / deg]
    float deadband_3d               = 0.03f;  // 3D center-stick throttle deadband [0..0.25]
    bool  yaw_motors_reversed       = false;  // false = Props-In (Betaflight default), true = Props-Out
};

struct SimitlAdapterStats {
    bool     using_real_simitl      = false;
    bool     armed                  = false;
    bool     failsafe_active        = false;
    bool     turtle_mode_active     = false;
    bool     angle_mode_active      = false;
    bool     mode_3d_active         = false;
    FpvImuModel imu_model           = FPV_IMU_ICM42688P_8KHZ;

    uint64_t total_clock_us         = 0;
    uint64_t tick_count             = 0;
    uint64_t min_delta_us           = UINT64_MAX;
    uint64_t max_delta_us           = 0;
    uint64_t delta_125_count        = 0;
    uint64_t delta_312_count        = 0;
    uint64_t delta_313_count        = 0;
    uint64_t other_delta_count      = 0;

    uint64_t crsf_frames_received   = 0;
    uint64_t crsf_frames_dropped    = 0;
    uint32_t consecutive_drops      = 0;
    uint16_t last_crsf_ch[16]{};
    uint8_t  last_lq_percent        = 100u;
    int8_t   last_rssi_dbm          = -55;
    int8_t   last_snr_db            = 10;

    float    last_rc_interval_us    = 2000.0f;
    float    rc_smoothing_cutoff_hz = 120.0f;
    float    last_erpm[4]{};
    float    last_notch_hz[4]{};
    float    last_motors[4]{};
    uint64_t bbl_bytes_written      = 0;
    uint64_t bbl_frames_written     = 0;

    // Betaflight flight-control diagnostics (Actual Rates, Airmode, I-Term Relax, TPA, Anti-Gravity, AHRS)
    float    last_setpoint_dps[3]{};
    float    last_pid_out[3]{};
    float    last_pid_i[3]{};
    float    last_tpa_factor        = 1.0f;
    float    last_iterm_relax[3]    = {1.0f, 1.0f, 1.0f};
    float    last_anti_gravity_gain = 1.0f;
    float    est_roll_deg           = 0.0f;
    float    est_pitch_deg          = 0.0f;
    bool     airmode_desat_active   = false;
};

class SimitlAdapter {
public:
    SimitlAdapter();
    explicit SimitlAdapter(const SimitlPidConfig& cfg);
    ~SimitlAdapter();

    void SetPidConfig(const SimitlPidConfig& cfg) noexcept { cfg_ = cfg; }
    const SimitlPidConfig& GetPidConfig() const noexcept { return cfg_; }

    // Bind this instance as the active Core 9 SimITL backend and return its C11 FpvFirmwareVTable.
    const FpvFirmwareVTable* BindAndGetVTable() noexcept;

    // Direct C++ entrypoints matching FpvFirmwareVTable signatures.
    void Init(const char* eeprom_path, FpvImuModel imu_model, FpvBlackboxRing* bbl_sink);
    void AdvanceClockUs(uint64_t delta_us);
    void InjectImuSample(const float gyro_dps[3],
                         const float acc_g[3],
                         float       vbat_sag_v,
                         float       vbat_ocv_v,
                         float       ibat_a,
                         const float erpm[4]);
    void DeliverCrsfFrame(const FpvCrsfPacket* pkt, bool dropped);
    void RunSchedulerTick(float out_motor_throttle_0_1[4]);
    void Shutdown();

    const SimitlAdapterStats& GetStats() const noexcept { return stats_; }

    // Pure Betaflight Actual Rates evaluation helper: stick_norm in [-1, +1] -> deg/s.
    static float EvalActualRateDps(float stick_norm,
                                   float center_sensitivity_dps,
                                   float max_rate_dps,
                                   float expo) noexcept;

    // Generates the exact minimal patch changing SimITL's TASK_GYROPID_DESIRED_PERIOD
    // from 250 us (4 kHz) to 125 us (8 kHz ceiling) for ICM-42688-P & BMI270 support.
    static const char* GetSimitl8kHzPatchText() noexcept;
    static bool        WriteSimitl8kHzPatch(const char* output_path);

private:
    struct Pt3Stage {
        float y1 = 0.0f;
        float y2 = 0.0f;
        float y3 = 0.0f;
        float Step(float x, float alpha) noexcept;
        void  Reset(float v = 0.0f) noexcept { y1 = y2 = y3 = v; }
    };

    struct NotchFilter {
        float b0 = 1.0f, b1 = 0.0f, b2 = 0.0f;
        float a1 = 0.0f, a2 = 0.0f;
        float z1 = 0.0f, z2 = 0.0f;
        void  Configure(float center_hz, float sample_hz, float q) noexcept;
        float Step(float x) noexcept;
        void  Reset() noexcept { z1 = z2 = 0.0f; }
    };

    void WriteBlackboxHeader();
    void WriteBlackboxFrame();

    SimitlPidConfig    cfg_{};
    SimitlAdapterStats stats_{};
    FpvBlackboxRing*   bbl_sink_ = nullptr;
    std::string        eeprom_path_;

    uint64_t pending_delta_us_  = 0;
    uint64_t last_crsf_rx_us_   = 0;
    bool     has_rc_lock_       = false;
    bool     arm_switch_prev_   = false;
    bool     arm_blocked_high_thr_ = false;

    float    gyro_raw_dps_[3]{};
    float    gyro_filt_dps_[3]{};
    float    acc_g_[3]{};
    float    vbat_sag_v_ = 22.8f;
    float    vbat_ocv_v_ = 23.4f;
    float    ibat_a_     = 0.0f;

    float    rc_target_norm_[4]{}; // Roll, Pitch, Throttle(0..1 or -1..+1 in 3D), Yaw
    float    rc_target_3d_thr_ = 0.0f;
    Pt3Stage rc_pt3_[4]{};
    Pt3Stage rc_pt3_3d_thr_{};
    float    prev_setpoint_[3]{};
    float    sp_lpf_[3]{};
    float    thr_lpf_            = 0.0f;
    float    pid_i_[3]{};
    float    prev_gyro_d_[3]{};
    float    dterm_filt_[3]{};
    Quatd    q_att_              = Quatd::Identity();
    bool     att_initialized_    = false;
    bool     prev_armed_         = false;
    bool     prev_angle_mode_    = false;
    bool     prev_mode_3d_       = false;
    bool     prev_mix_saturated_ = false;
    float    est_roll_deg_       = 0.0f;
    float    est_pitch_deg_      = 0.0f;
    NotchFilter rpm_notches_[3][4]{}; // [axis][motor] dynamic RPM notch filters

    FpvFirmwareVTable vtable_{};
};

} // namespace fpv::hil
