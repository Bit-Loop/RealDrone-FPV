// SPDX-License-Identifier: GPL-3.0-or-later
//
// RealDrone-FPV (libfpv-hetero) — SimITL (Betaflight 2025.12) HIL Adapter

#include "simitl_adapter.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

#if defined(REALDRONE_WITH_SIMITL_BETAFLIGHT)
#include "bf_bridge.h"
#include "sim/bf.h"
#include "sim/sim_state.h"
#endif

namespace fpv::hil {

namespace {

thread_local SimitlAdapter* g_active_simitl = nullptr;

void VtInit(const char* eeprom_path, FpvImuModel imu_model, FpvBlackboxRing* bbl_sink) {
    if (g_active_simitl) g_active_simitl->Init(eeprom_path, imu_model, bbl_sink);
}
void VtAdvanceClockUs(uint64_t delta_us) {
    if (g_active_simitl) g_active_simitl->AdvanceClockUs(delta_us);
}
void VtInjectImuSample(const float gyro_dps[3],
                       const float acc_g[3],
                       float       vbat_sag_v,
                       float       vbat_ocv_v,
                       float       ibat_a,
                       const float erpm[4]) {
    if (g_active_simitl) g_active_simitl->InjectImuSample(gyro_dps, acc_g, vbat_sag_v, vbat_ocv_v, ibat_a, erpm);
}
void VtDeliverCrsfFrame(const FpvCrsfPacket* pkt, bool dropped) {
    if (g_active_simitl) g_active_simitl->DeliverCrsfFrame(pkt, dropped);
}
void VtRunSchedulerTick(float out_motor_throttle_0_1[4]) {
    if (g_active_simitl) g_active_simitl->RunSchedulerTick(out_motor_throttle_0_1);
}
void VtShutdown() {
    if (g_active_simitl) g_active_simitl->Shutdown();
}

#if defined(REALDRONE_WITH_SIMITL_BETAFLIGHT)
thread_local bool g_simitl_drop_next_packet = false;
bool SimitlPacketLossHook() {
    return g_simitl_drop_next_packet;
}
SimITL::SimState g_simitl_state{};
#endif

constexpr const char* kSimitl8kHzPatchText =
    "From: RealDrone-FPV <libfpv-hetero@realdrone-fpv.local>\n"
    "Subject: [PATCH] simITL: raise TASK_GYROPID_DESIRED_PERIOD ceiling from 4 kHz (250 us) to 8 kHz (125 us)\n"
    "\n"
    "Upstream SimITL sets TASK_GYROPID_DESIRED_PERIOD to 250 us (4 kHz),\n"
    "capping Betaflight's gyro/PID loop below native 8 kHz ICM-42688-P (125 us)\n"
    "operation. Raising the target ceiling to 125 us allows Betaflight's\n"
    "gyro.targetLooptime to run natively at 8,000 Hz (D=8 from 64 kHz, 125 us\n"
    "exact) or 3,200 Hz BMI270 (D=20 from 64 kHz, alternating 312/313 us on\n"
    "uint64_t BF::micros_passed with zero cumulative drift).\n"
    "\n"
    "Apply to third_party/libfpv/third_party/SimITL after libfpv's simitl/0021\n"
    "patch (or with `git apply --ignore-whitespace` on unpatched upstream).\n"
    "\n"
    "diff --git a/extern/betaflightext/src/main/target/simITL/target.h b/extern/betaflightext/src/main/target/simITL/target.h\n"
    "index 01a1be3..7e9f412 100644\n"
    "--- a/extern/betaflightext/src/main/target/simITL/target.h\n"
    "+++ b/extern/betaflightext/src/main/target/simITL/target.h\n"
    "@@ -64,8 +64,8 @@ extern char* EEPROM_FILENAME;\n"
    " #define U_ID_1 1\n"
    " #define U_ID_2 2\n"
    " \n"
    " #undef TASK_GYROPID_DESIRED_PERIOD\n"
    "-#define TASK_GYROPID_DESIRED_PERIOD     250 //4k\n"
    "+#define TASK_GYROPID_DESIRED_PERIOD     125 //8k (ICM-42688-P 8 kHz / BMI270 3.2 kHz ceiling)\n"
    " \n"
    " #undef SCHEDULER_DELAY_LIMIT\n"
    " #define SCHEDULER_DELAY_LIMIT           1\n";

} // namespace

float SimitlAdapter::Pt3Stage::Step(float x, float alpha) noexcept {
    y1 += alpha * (x - y1);
    y2 += alpha * (y1 - y2);
    y3 += alpha * (y2 - y3);
    return y3;
}

void SimitlAdapter::NotchFilter::Configure(float center_hz, float sample_hz, float q) noexcept {
    if (center_hz <= 20.0f || center_hz >= 0.48f * sample_hz || q <= 0.1f) {
        b0 = 1.0f;
        b1 = b2 = a1 = a2 = 0.0f;
        return;
    }
    const float omega = kTwoPiF * center_hz / sample_hz;
    const float sn    = std::sin(omega);
    const float cs    = std::cos(omega);
    const float alpha = sn / (2.0f * q);
    const float inv_a0 = 1.0f / (1.0f + alpha);
    b0 = 1.0f * inv_a0;
    b1 = (-2.0f * cs) * inv_a0;
    b2 = 1.0f * inv_a0;
    a1 = (-2.0f * cs) * inv_a0;
    a2 = (1.0f - alpha) * inv_a0;
}

float SimitlAdapter::NotchFilter::Step(float x) noexcept {
    const float y = b0 * x + z1;
    z1            = b1 * x - a1 * y + z2;
    z2            = b2 * x - a2 * y;
    return y;
}

SimitlAdapter::SimitlAdapter() : SimitlAdapter(SimitlPidConfig{}) {}

SimitlAdapter::SimitlAdapter(const SimitlPidConfig& cfg) : cfg_(cfg) {
    vtable_.init               = &VtInit;
    vtable_.advance_clock_us   = &VtAdvanceClockUs;
    vtable_.inject_imu_sample  = &VtInjectImuSample;
    vtable_.deliver_crsf_frame = &VtDeliverCrsfFrame;
    vtable_.run_scheduler_tick = &VtRunSchedulerTick;
    vtable_.shutdown           = &VtShutdown;
    vtable_.user_ctx           = this;
}

SimitlAdapter::~SimitlAdapter() {
    if (g_active_simitl == this) {
        g_active_simitl = nullptr;
    }
}

const FpvFirmwareVTable* SimitlAdapter::BindAndGetVTable() noexcept {
    g_active_simitl = this;
    return &vtable_;
}

const char* SimitlAdapter::GetSimitl8kHzPatchText() noexcept {
    return kSimitl8kHzPatchText;
}

bool SimitlAdapter::WriteSimitl8kHzPatch(const char* output_path) {
    if (!output_path || output_path[0] == '\0') return false;
    std::ofstream ofs(output_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    ofs << kSimitl8kHzPatchText;
    return ofs.good();
}

void SimitlAdapter::Init(const char* eeprom_path, FpvImuModel imu_model, FpvBlackboxRing* bbl_sink) {
    stats_                = SimitlAdapterStats{};
    stats_.imu_model      = imu_model;
    bbl_sink_             = bbl_sink;
    eeprom_path_          = eeprom_path ? eeprom_path : "";
    pending_delta_us_     = 0;
    last_crsf_rx_us_      = 0;
    has_rc_lock_          = false;
    arm_switch_prev_      = false;
    arm_blocked_high_thr_ = false;

    std::memset(gyro_raw_dps_, 0, sizeof(gyro_raw_dps_));
    std::memset(gyro_filt_dps_, 0, sizeof(gyro_filt_dps_));
    std::memset(acc_g_, 0, sizeof(acc_g_));
    std::memset(rc_target_norm_, 0, sizeof(rc_target_norm_));
    std::memset(prev_setpoint_, 0, sizeof(prev_setpoint_));
    std::memset(pid_i_, 0, sizeof(pid_i_));
    std::memset(prev_gyro_d_, 0, sizeof(prev_gyro_d_));
    std::memset(dterm_filt_, 0, sizeof(dterm_filt_));

    for (int i = 0; i < 4; ++i) {
        rc_pt3_[i].Reset(0.0f);
    }
    for (int ax = 0; ax < 3; ++ax) {
        for (int m = 0; m < 4; ++m) {
            rpm_notches_[ax][m].Reset();
        }
    }
    for (int i = 0; i < 16; ++i) {
        stats_.last_crsf_ch[i] = (i == 2 || i >= 4) ? FPV_CRSF_CHANNEL_MIN : FPV_CRSF_CHANNEL_MID;
    }

#if defined(REALDRONE_WITH_SIMITL_BETAFLIGHT)
    stats_.using_real_simitl = true;
    std::memset(&g_simitl_state, 0, sizeof(g_simitl_state));
    if (!eeprom_path_.empty()) {
        bfb_switch_eeprom(eeprom_path_.c_str());
    }
    // Configure SimITL's patched packet loss callback and IMU target looptime
    SimITL::BF::setRcPacketLossHook(&SimitlPacketLossHook);
    SimITL::BF::setRcPacketRate(1000.0f); // Let FpvMultiRateScheduler own exact ELRS gating
    char* cli_out = nullptr;
    if (imu_model == FPV_IMU_BMI270_3P2KHZ) {
        bfb_cli_run("set pid_process_denom = 1\nset dshot_bidir = ON\nsave noreboot", &cli_out);
    } else {
        bfb_cli_run("set pid_process_denom = 1\nset dshot_bidir = ON\nsave noreboot", &cli_out);
    }
    if (cli_out) bfb_free(cli_out);
#else
    stats_.using_real_simitl = false;
#endif

    if (bbl_sink_ && bbl_sink_->data) {
        WriteBlackboxHeader();
    }
}

void SimitlAdapter::AdvanceClockUs(uint64_t delta_us) {
    pending_delta_us_ += delta_us;
    stats_.total_clock_us += delta_us;
    if (delta_us < stats_.min_delta_us) stats_.min_delta_us = delta_us;
    if (delta_us > stats_.max_delta_us) stats_.max_delta_us = delta_us;

    if (delta_us == 125ULL) {
        stats_.delta_125_count++;
    } else if (delta_us == 312ULL) {
        stats_.delta_312_count++;
    } else if (delta_us == 313ULL) {
        stats_.delta_313_count++;
    } else {
        stats_.other_delta_count++;
    }
}

void SimitlAdapter::InjectImuSample(const float gyro_dps[3],
                                    const float acc_g[3],
                                    float       vbat_sag_v,
                                    float       vbat_ocv_v,
                                    float       ibat_a,
                                    const float erpm[4]) {
    if (gyro_dps) {
        gyro_raw_dps_[0] = gyro_dps[0];
        gyro_raw_dps_[1] = gyro_dps[1];
        gyro_raw_dps_[2] = gyro_dps[2];
    }
    if (acc_g) {
        acc_g_[0] = acc_g[0];
        acc_g_[1] = acc_g[1];
        acc_g_[2] = acc_g[2];
    }
    vbat_sag_v_ = vbat_sag_v;
    vbat_ocv_v_ = vbat_ocv_v;
    ibat_a_     = ibat_a;

    const float sample_hz = (stats_.imu_model == FPV_IMU_BMI270_3P2KHZ) ? 3200.0f : 8000.0f;
    const float pole_pairs = static_cast<float>(std::max(1u, cfg_.motor_pole_pairs));
    if (erpm) {
        for (int m = 0; m < 4; ++m) {
            stats_.last_erpm[m]     = erpm[m];
            // Betaflight RPM filter converts eRPM -> mechanical Hz = eRPM / (60 * pole_pairs)
            const float fund_hz     = std::max(0.0f, erpm[m]) / (60.0f * pole_pairs);
            stats_.last_notch_hz[m] = fund_hz;
            if (cfg_.enable_rpm_notch && fund_hz >= 80.0f && fund_hz <= 0.45f * sample_hz) {
                for (int ax = 0; ax < 3; ++ax) {
                    rpm_notches_[ax][m].Configure(fund_hz, sample_hz, cfg_.rpm_notch_q);
                }
            } else {
                for (int ax = 0; ax < 3; ++ax) {
                    rpm_notches_[ax][m].Configure(0.0f, sample_hz, cfg_.rpm_notch_q);
                }
            }
        }
    }

#if defined(REALDRONE_WITH_SIMITL_BETAFLIGHT)
    constexpr float kDeg2Rad = kPiF / 180.0f;
    constexpr float kGToMps2 = 9.80665f;
    // Map body-frame gyro/acc into SimITL's expected SimState vectors
    g_simitl_state.gyro[0] = gyro_raw_dps_[1] * kDeg2Rad;
    g_simitl_state.gyro[1] = -gyro_raw_dps_[2] * kDeg2Rad;
    g_simitl_state.gyro[2] = -gyro_raw_dps_[0] * kDeg2Rad;
    g_simitl_state.acc[0]  = acc_g_[1] * kGToMps2;
    g_simitl_state.acc[1]  = acc_g_[2] * kGToMps2;
    g_simitl_state.acc[2]  = -acc_g_[0] * kGToMps2;

    g_simitl_state.batteryState.batVoltageSag = vbat_sag_v_;
    g_simitl_state.batteryState.batVoltage    = vbat_ocv_v_;
    g_simitl_state.batteryState.amperage      = ibat_a_;
    if (erpm) {
        float mech_rpm[4];
        for (int m = 0; m < 4; ++m) {
            mech_rpm[m] = erpm[m] / pole_pairs;
        }
        SimITL::BF::simSetMotorRpm(mech_rpm, 4);
    }
#endif
}

void SimitlAdapter::DeliverCrsfFrame(const FpvCrsfPacket* pkt, bool dropped) {
    if (dropped || !pkt) {
        stats_.crsf_frames_dropped++;
        stats_.consecutive_drops++;
        if (stats_.consecutive_drops >= cfg_.failsafe_drops) {
            stats_.failsafe_active = true;
            stats_.armed           = false;
        }
#if defined(REALDRONE_WITH_SIMITL_BETAFLIGHT)
        g_simitl_drop_next_packet = true;
        float dummy[16]{};
        SimITL::BF::setRcData(dummy);
        if (stats_.failsafe_active) {
            SimITL::BF::setRcFailsafe(true);
        }
#endif
        return;
    }

    stats_.crsf_frames_received++;
    stats_.consecutive_drops = 0;
    stats_.failsafe_active   = false;
    stats_.last_lq_percent   = pkt->lq_percent;
    stats_.last_rssi_dbm     = pkt->rssi_dbm;
    stats_.last_snr_db       = pkt->snr_db;

    // Measure actual CRSF inter-arrival interval to auto-adapt PT3 rc_smoothing cutoff
    if (has_rc_lock_ && stats_.total_clock_us > last_crsf_rx_us_) {
        const float dt_us = static_cast<float>(stats_.total_clock_us - last_crsf_rx_us_);
        stats_.last_rc_interval_us += 0.15f * (dt_us - stats_.last_rc_interval_us);
        const float rx_hz             = 1e6f / std::clamp(stats_.last_rc_interval_us, 500.0f, 50000.0f);
        // Betaflight PT3 auto-factor ~0.45 * rx_rate_hz
        stats_.rc_smoothing_cutoff_hz = std::clamp(0.45f * rx_hz, 20.0f, 250.0f);
    }
    last_crsf_rx_us_ = stats_.total_clock_us;
    has_rc_lock_     = true;

    float norm_ch[16]{};
    for (int i = 0; i < 16; ++i) {
        stats_.last_crsf_ch[i] = pkt->ch_11bit[i];
        norm_ch[i]             = FpvCrsf11BitToNorm(pkt->ch_11bit[i]);
    }

    rc_target_norm_[0] = norm_ch[0];                                         // Roll [-1..+1]
    rc_target_norm_[1] = norm_ch[1];                                         // Pitch [-1..+1]
    rc_target_norm_[2] = std::clamp(0.5f * (norm_ch[2] + 1.0f), 0.0f, 1.0f); // Unipolar Throttle [0..1]
    rc_target_3d_thr_  = std::clamp(norm_ch[2], -1.0f, 1.0f);                // Bidirectional 3D Throttle [-1..+1]
    rc_target_norm_[3] = norm_ch[3];                                         // Yaw [-1..+1]

    // AUX1 (ch 4) = ARM, AUX2 (ch 5) = LEVEL/ANGLE, AUX3 (ch 6) = 3D Bidirectional, AUX4 (ch 7) = Turtle
    const bool arm_sw    = (pkt->ch_11bit[4] >= 1400u);
    const bool angle_sw  = (pkt->ch_11bit[5] >= 1400u);
    const bool mode3d_sw = (pkt->ch_11bit[6] >= 1400u);
    const bool turtle_sw = (pkt->ch_11bit[7] >= 1400u);
    if (arm_sw && !arm_switch_prev_) {
        arm_blocked_high_thr_ = (cfg_.require_low_thr_arm && !mode3d_sw && rc_target_norm_[2] > 0.05f);
    }
    if (!arm_sw) {
        arm_blocked_high_thr_ = false;
    }
    arm_switch_prev_          = arm_sw;
    stats_.armed              = arm_sw && !arm_blocked_high_thr_ && !stats_.failsafe_active;
    stats_.mode_3d_active     = mode3d_sw;
    stats_.angle_mode_active  = angle_sw && !mode3d_sw;
    stats_.turtle_mode_active = stats_.armed && turtle_sw;

#if defined(REALDRONE_WITH_SIMITL_BETAFLIGHT)
    g_simitl_drop_next_packet = false;
    SimITL::BF::setRcFailsafe(false);
    SimITL::BF::setRcData(norm_ch);
    bfb_rc_link_stats(static_cast<int>(pkt->lq_percent),
                      static_cast<int>(pkt->rf_mode),
                      static_cast<int>(pkt->rssi_dbm),
                      static_cast<int>(pkt->snr_db),
                      static_cast<int>(pkt->tx_power_mw));
#endif
}

void SimitlAdapter::RunSchedulerTick(float out_motor_throttle_0_1[4]) {
    stats_.tick_count++;
    const uint64_t dt_us = pending_delta_us_ ? pending_delta_us_
                                             : (stats_.imu_model == FPV_IMU_BMI270_3P2KHZ ? 313ULL : 125ULL);
    pending_delta_us_    = 0;

#if defined(REALDRONE_WITH_SIMITL_BETAFLIGHT)
    SimITL::BF::update(dt_us, g_simitl_state);
    stats_.armed              = bfb_is_armed();
    stats_.failsafe_active    = bfb_failsafe_active();
    stats_.turtle_mode_active = (bfb_crash_flip_active() != 0);
    for (int m = 0; m < 4; ++m) {
        stats_.last_motors[m] = std::clamp(g_simitl_state.motorsState[m].pwm, 0.0f, 1.0f);
    }
#else
    const float dt_s = static_cast<float>(dt_us) * 1e-6f;
    // 1. Gyro low-pass + dynamic RPM notch cascade
    const float rc_g   = 1.0f / (kTwoPiF * std::max(10.0f, cfg_.gyro_lpf_hz));
    const float a_gyro = dt_s / (rc_g + dt_s);
    for (int ax = 0; ax < 3; ++ax) {
        float g = gyro_raw_dps_[ax];
        if (cfg_.enable_rpm_notch) {
            for (int m = 0; m < 4; ++m) {
                g = rpm_notches_[ax][m].Step(g);
            }
        }
        gyro_filt_dps_[ax] += a_gyro * (g - gyro_filt_dps_[ax]);
    }

    // 2. PT3 RC smoothing (auto-tuned from measured ELRS frame cadence)
    const float rc_t  = 1.0f / (kTwoPiF * std::max(10.0f, stats_.rc_smoothing_cutoff_hz));
    const float a_rc  = dt_s / (rc_t + dt_s);
    float smoothed[4]{};
    for (int i = 0; i < 4; ++i) {
        smoothed[i] = rc_pt3_[i].Step(rc_target_norm_[i], a_rc);
    }
    const float smoothed_3d_thr = rc_pt3_3d_thr_.Step(rc_target_3d_thr_, a_rc);

    // Complementary roll/pitch attitude estimate for ANGLE self-leveling mode
    {
        const float acc_norm = std::sqrt(acc_g_[0] * acc_g_[0] + acc_g_[1] * acc_g_[1] + acc_g_[2] * acc_g_[2]);
        est_roll_deg_  += gyro_filt_dps_[0] * dt_s;
        est_pitch_deg_ += gyro_filt_dps_[1] * dt_s;
        if (acc_norm > 0.35f && acc_norm < 2.5f) {
            constexpr float kRad2Deg = 180.0f / kPiF;
            const float acc_roll_deg  = std::atan2(acc_g_[1], acc_g_[2]) * kRad2Deg;
            const float acc_pitch_deg = std::atan2(-acc_g_[0], std::hypot(acc_g_[1], acc_g_[2])) * kRad2Deg;
            const float alpha_att     = std::clamp(dt_s / (0.35f + dt_s), 0.0f, 0.05f);
            est_roll_deg_  += alpha_att * (acc_roll_deg - est_roll_deg_);
            est_pitch_deg_ += alpha_att * (acc_pitch_deg - est_pitch_deg_);
        }
    }

    // 3. Betaflight-style Acro/Angle PIDF + Quad-X Mixer
    if (!stats_.armed || stats_.failsafe_active) {
        for (int ax = 0; ax < 3; ++ax) {
            pid_i_[ax]        = 0.0f;
            dterm_filt_[ax]   = 0.0f;
            prev_gyro_d_[ax]  = gyro_filt_dps_[ax];
            prev_setpoint_[ax] = 0.0f;
        }
        for (int m = 0; m < 4; ++m) {
            stats_.last_motors[m] = 0.0f;
        }
    } else {
        const float rc_d  = 1.0f / (kTwoPiF * std::max(10.0f, cfg_.dterm_lpf_hz));
        const float a_d   = dt_s / (rc_d + dt_s);
        const float sticks[3] = {smoothed[0], smoothed[1], smoothed[3]};
        float       pid_out[3]{};

        for (int ax = 0; ax < 3; ++ax) {
            float sp = sticks[ax] * cfg_.max_rate_dps[ax];
            if (stats_.angle_mode_active && ax < 2) {
                const float target_deg = sticks[ax] * 55.0f;
                const float est_deg    = (ax == 0) ? est_roll_deg_ : est_pitch_deg_;
                sp = std::clamp((target_deg - est_deg) * 5.0f, -cfg_.max_rate_dps[ax], cfg_.max_rate_dps[ax]);
            }
            const float err     = sp - gyro_filt_dps_[ax];
            const float d_gyro  = (gyro_filt_dps_[ax] - prev_gyro_d_[ax]) / std::max(dt_s, 1e-6f);
            const float d_sp    = (sp - prev_setpoint_[ax]) / std::max(dt_s, 1e-6f);
            prev_gyro_d_[ax]    = gyro_filt_dps_[ax];
            prev_setpoint_[ax]  = sp;

            dterm_filt_[ax] += a_d * (d_gyro - dterm_filt_[ax]);
            pid_i_[ax]       = std::clamp(pid_i_[ax] + err * cfg_.ki[ax] * dt_s, -0.35f, 0.35f);

            const float p_term  = cfg_.kp[ax] * err;
            const float d_term  = -cfg_.kd[ax] * dterm_filt_[ax];
            const float ff_term = cfg_.kff[ax] * d_sp;
            pid_out[ax]         = std::clamp(p_term + pid_i_[ax] + d_term + ff_term, -0.55f, 0.55f);
        }

        const float idle = cfg_.motor_idle_0_1;
        if (stats_.mode_3d_active) {
            // Bidirectional 3D mixer: center deadband -> +/-idle, up = +thrust, down = reverse spin
            float thr_3d = 0.0f;
            if (smoothed_3d_thr > 0.03f) {
                thr_3d = idle + (1.0f - idle) * ((smoothed_3d_thr - 0.03f) / 0.97f);
            } else if (smoothed_3d_thr < -0.03f) {
                thr_3d = -idle - (1.0f - idle) * ((-smoothed_3d_thr - 0.03f) / 0.97f);
            }
            // Roll/Pitch/Yaw signs remain invariant under reverse spin in FLU Quad-X
            stats_.last_motors[0] = std::clamp(thr_3d - pid_out[0] + pid_out[1] - pid_out[2], -1.0f, 1.0f);
            stats_.last_motors[1] = std::clamp(thr_3d - pid_out[0] - pid_out[1] + pid_out[2], -1.0f, 1.0f);
            stats_.last_motors[2] = std::clamp(thr_3d + pid_out[0] + pid_out[1] + pid_out[2], -1.0f, 1.0f);
            stats_.last_motors[3] = std::clamp(thr_3d + pid_out[0] - pid_out[1] - pid_out[2], -1.0f, 1.0f);
        } else {
            const float thr = idle + (1.0f - idle) * std::clamp(smoothed[2], 0.0f, 1.0f);
            // Betaflight Quad-X mixer: M0=RR, M1=FR, M2=RL, M3=FL
            stats_.last_motors[0] = std::clamp(thr - pid_out[0] + pid_out[1] - pid_out[2], idle, 1.0f);
            stats_.last_motors[1] = std::clamp(thr - pid_out[0] - pid_out[1] + pid_out[2], idle, 1.0f);
            stats_.last_motors[2] = std::clamp(thr + pid_out[0] + pid_out[1] + pid_out[2], idle, 1.0f);
            stats_.last_motors[3] = std::clamp(thr + pid_out[0] - pid_out[1] - pid_out[2], idle, 1.0f);
        }
    }
#endif

    if (bbl_sink_ && bbl_sink_->data && stats_.armed) {
        WriteBlackboxFrame();
    }

    if (out_motor_throttle_0_1) {
        for (int m = 0; m < 4; ++m) {
            out_motor_throttle_0_1[m] = stats_.last_motors[m];
        }
    }
}

void SimitlAdapter::Shutdown() {
#if defined(REALDRONE_WITH_SIMITL_BETAFLIGHT)
    SimITL::BF::stopSerial();
#endif
    stats_.armed = false;
    for (int m = 0; m < 4; ++m) {
        stats_.last_motors[m] = 0.0f;
    }
}

void SimitlAdapter::WriteBlackboxHeader() {
    static constexpr const char kBblHdr[] =
        "H Product:Blackbox flight data recorder by Nicholas Sherlock\n"
        "H Data version:2\n"
        "H Firmware type:Betaflight\n"
        "H Firmware revision:Betaflight 2025.12 (SimITL libfpv-hetero)\n"
        "H looptime:125\n"
        "H Field I name:loopIteration,time,gyroADC[0],gyroADC[1],gyroADC[2],motor[0],motor[1],motor[2],motor[3],vbatLatest,amperageLatest\n";
    const uint32_t len = static_cast<uint32_t>(sizeof(kBblHdr) - 1u);
    if (FpvBlackboxWriteBytes(bbl_sink_, reinterpret_cast<const uint8_t*>(kBblHdr), len)) {
        stats_.bbl_bytes_written += len;
    }
}

void SimitlAdapter::WriteBlackboxFrame() {
    // Compact fixed-size 36-byte lock-free binary frame matching 8 kHz ~288 KB/s Blackbox throughput
    uint8_t frame[36]{};
    frame[0] = ((stats_.bbl_frames_written & 31u) == 0u) ? static_cast<uint8_t>('I') : static_cast<uint8_t>('P');
    const uint32_t iter = static_cast<uint32_t>(stats_.tick_count & 0xFFFFFFFFULL);
    const uint32_t tus  = static_cast<uint32_t>(stats_.total_clock_us & 0xFFFFFFFFULL);
    std::memcpy(frame + 1, &iter, 4u);
    std::memcpy(frame + 5, &tus, 4u);

    int16_t gyro_q[3];
    for (int ax = 0; ax < 3; ++ax) {
        gyro_q[ax] = static_cast<int16_t>(std::lround(std::clamp(gyro_filt_dps_[ax] * 16.4f, -32767.0f, 32767.0f)));
    }
    std::memcpy(frame + 9, gyro_q, 6u);

    uint16_t mot_q[4];
    for (int m = 0; m < 4; ++m) {
        mot_q[m] = static_cast<uint16_t>(1000 + std::lround(std::clamp(stats_.last_motors[m], 0.0f, 1.0f) * 1000.0f));
    }
    std::memcpy(frame + 15, mot_q, 8u);

    uint16_t erpm_q[4];
    for (int m = 0; m < 4; ++m) {
        erpm_q[m] = static_cast<uint16_t>(std::clamp(stats_.last_erpm[m] * 0.01f, 0.0f, 65535.0f));
    }
    std::memcpy(frame + 23, erpm_q, 8u);

    const uint16_t vbat_cv = static_cast<uint16_t>(std::clamp(vbat_sag_v_ * 100.0f, 0.0f, 65535.0f));
    const int16_t  ibat_ca = static_cast<int16_t>(std::clamp(ibat_a_ * 100.0f, -32767.0f, 32767.0f));
    std::memcpy(frame + 31, &vbat_cv, 2u);
    std::memcpy(frame + 33, &ibat_ca, 2u);
    frame[35] = static_cast<uint8_t>('\n');

    if (FpvBlackboxWriteBytes(bbl_sink_, frame, static_cast<uint32_t>(sizeof(frame)))) {
        stats_.bbl_bytes_written += sizeof(frame);
        stats_.bbl_frames_written++;
    }
}

} // namespace fpv::hil
