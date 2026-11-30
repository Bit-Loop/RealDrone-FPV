/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * RealDrone-FPV (libfpv-hetero) — Stage-4 Portable C11 BossHobby/QUICKSILVER SITL Shim
 */

#include "quicksilver_sitl_shim.h"

#include <math.h>
#include <string.h>

#if defined(REALDRONE_WITH_QUICKSILVER)
#include "core/looptime.h"
#include "core/project.h"
#include "core/scheduler.h"
#include "driver/osd/osd.h"
#include "flight/control.h"
#include "io/simulator.h"
extern float simulator_motor_values[MOTOR_PIN_MAX];
extern void  quicksilver_scheduler_step(void);
#endif

static FpvQuicksilverState g_qs;

static float qs_clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static float qs_crsf_to_norm(uint16_t ch) {
    if (ch < 172u) ch = 172u;
    if (ch > 1811u) ch = 1811u;
    if (ch >= 992u) {
        return (float)(ch - 992u) / (float)(1811u - 992u);
    }
    return -(float)(992u - ch) / (float)(992u - 172u);
}

uint32_t FpvQuicksilverTimeCycles(void) {
    /* 500 MHz virtual cycle clock (2 ns/cycle), matching native/time.c without host wall-clock jitter */
    return (uint32_t)(g_qs.sim_time_ns / 2ULL);
}

uint32_t FpvQuicksilverTimeMicros(void) {
    return (uint32_t)(g_qs.sim_time_us & 0xFFFFFFFFULL);
}

uint32_t FpvQuicksilverTimeMillis(void) {
    return (uint32_t)((g_qs.sim_time_us / 1000ULL) & 0xFFFFFFFFULL);
}

void FpvQuicksilverBlackboxWrite(const uint8_t* data, uint32_t size) {
    if (!data || size == 0u || !g_qs.bbl_sink || !g_qs.bbl_sink->data) {
        return;
    }
    FpvBlackboxWriteBytes(g_qs.bbl_sink, data, size);
    g_qs.bbl_bytes_written += (uint64_t)size;
}

const FpvQuicksilverState* FpvQuicksilverGetState(void) {
    return &g_qs;
}

static void qs_write_bbl_header(void) {
    static const char kHdr[] =
        "H Product:QUICKSILVER SITL (libfpv-hetero)\n"
        "H Data version:2\n"
        "H Field I name:loopIteration,time,gyroADC[0],gyroADC[1],gyroADC[2],motor[0],motor[1],motor[2],motor[3]\n";
    FpvQuicksilverBlackboxWrite((const uint8_t*)kHdr, (uint32_t)(sizeof(kHdr) - 1u));
}

static void qs_write_bbl_frame(void) {
    if (!g_qs.bbl_sink || !g_qs.bbl_sink->data) return;
    /* Fixed 32-byte compact binary log packet inside FpvBlackboxRing */
    uint8_t frame[32];
    frame[0] = (uint8_t)'Q';
    frame[1] = (uint8_t)'S';
    frame[2] = (uint8_t)(g_qs.armed ? 1u : 0u);
    frame[3] = (uint8_t)(g_qs.failsafe ? 1u : 0u);

    const uint32_t loop = g_qs.loop_counter;
    const uint32_t tus  = (uint32_t)(g_qs.sim_time_us & 0xFFFFFFFFULL);
    memcpy(frame + 4, &loop, 4u);
    memcpy(frame + 8, &tus, 4u);

    int16_t gyro_i16[3];
    for (int i = 0; i < 3; ++i) {
        const float scaled = qs_clampf(g_qs.gyro_dps[i] * 16.0f, -32767.0f, 32767.0f);
        gyro_i16[i]        = (int16_t)lroundf(scaled);
    }
    memcpy(frame + 12, gyro_i16, 6u);

    uint16_t mot_u16[4];
    for (int m = 0; m < 4; ++m) {
        mot_u16[m] = (uint16_t)lroundf(qs_clampf(g_qs.motors[m], 0.0f, 1.0f) * 2000.0f);
    }
    memcpy(frame + 18, mot_u16, 8u);

    uint16_t aux_bits = 0u;
    for (uint32_t a = 0u; a < FPV_QS_AUX_COUNT; ++a) {
        if (g_qs.aux[a]) aux_bits |= (uint16_t)(1u << a);
    }
    memcpy(frame + 26, &aux_bits, 2u);

    const uint16_t vbat_cv = (uint16_t)lroundf(qs_clampf(g_qs.vbat_sag_v, 0.0f, 65.0f) * 100.0f);
    memcpy(frame + 28, &vbat_cv, 2u);

    frame[30] = 0u;
    frame[31] = (uint8_t)'\n';
    FpvQuicksilverBlackboxWrite(frame, (uint32_t)sizeof(frame));
}

/* ============================================================================
 * Stage-4 Direct Quicksilver Firmware Hooks (compiled when REALDRONE_WITH_QUICKSILVER)
 * ============================================================================ */
#if defined(REALDRONE_WITH_QUICKSILVER)
float simulator_motor_values[MOTOR_PIN_MAX];

void simulator_init(void) {
    memset(g_qs.osd, ' ', sizeof(g_qs.osd));
    memset(simulator_motor_values, 0, sizeof(simulator_motor_values));
}

void simulator_update(void) {
    if (g_qs.rx_updated) {
        state.rx.roll     = g_qs.rx_roll;
        state.rx.pitch    = g_qs.rx_pitch;
        state.rx.yaw      = g_qs.rx_yaw;
        state.rx.throttle = g_qs.rx_throttle;

        /* Map ALL 12 AUX channels (upstream src/io/simulator.c zeroed AUX_4..11) */
        for (uint32_t a = 0u; a < FPV_QS_AUX_COUNT; ++a) {
            state.aux[AUX_CHANNEL_0 + a] = g_qs.aux[a];
        }
    }

    /* Direct body-frame gyro (rad/s) & accel (g) without Unity swizzle */
    const float deg2rad      = 0.017453292519943295f;
    state.gyro.axis[0]       = state.gyro_raw.axis[0] = g_qs.gyro_dps[0] * deg2rad;
    state.gyro.axis[1]       = state.gyro_raw.axis[1] = g_qs.gyro_dps[1] * deg2rad;
    state.gyro.axis[2]       = state.gyro_raw.axis[2] = g_qs.gyro_dps[2] * deg2rad;
    state.accel_raw.axis[0]  = g_qs.acc_g[0];
    state.accel_raw.axis[1]  = g_qs.acc_g[1];
    state.accel_raw.axis[2]  = g_qs.acc_g[2];
    state.vbat               = g_qs.vbat_sag_v;
    state.vbat_compensated   = g_qs.vbat_ocv_v;
    state.ibat               = g_qs.ibat_a;
    for (int m = 0; m < 4; ++m) {
        state.dshot_rpm[m] = g_qs.dshot_rpm[m];
        g_qs.motors[m]     = qs_clampf(simulator_motor_values[m], 0.0f, 1.0f);
    }

    flags.rx_ready = g_qs.rx_ready ? 1u : 0u;
    flags.failsafe = g_qs.failsafe ? 1u : 0u;
    g_qs.armed     = (flags.arm_state != 0u);
}

bool simulator_rx_check(void) {
    const bool updated = g_qs.rx_updated;
    g_qs.rx_updated    = false;
    return updated;
}

bool simulator_osd_is_ready(void) { return true; }
void simulator_osd_intro(void) { memset(g_qs.osd, ' ', sizeof(g_qs.osd)); }
bool simulator_osd_clear_async(void) { memset(g_qs.osd, ' ', sizeof(g_qs.osd)); return true; }
osd_system_t simulator_osd_check_system(void) { return OSD_SYS_HD; }
uint32_t simulator_osd_can_fit(void) { return 255u; }

bool simulator_osd_push_string(uint8_t attr, uint8_t x, uint8_t y, const uint8_t* data, uint8_t size) {
    (void)attr;
    if (!data || y >= FPV_QS_OSD_ROWS) return false;
    for (uint32_t i = 0u; i < size && (x + i) < FPV_QS_OSD_COLS; ++i) {
        g_qs.osd[y * FPV_QS_OSD_COLS + x + i] = data[i];
    }
    return true;
}

bool simulator_osd_flush(void) { return true; }

/* Deterministic virtual time replacement for third_party/quicksilver/src/driver/mcu/native/time.c */
uint32_t time_cycles(void) { return FpvQuicksilverTimeCycles(); }
uint32_t time_micros(void) { return FpvQuicksilverTimeMicros(); }
uint32_t time_millis(void) { return FpvQuicksilverTimeMillis(); }
#endif /* REALDRONE_WITH_QUICKSILVER */

/* ============================================================================
 * FpvFirmwareVTable Implementation
 * ============================================================================ */
static void qs_vt_init(const char* eeprom_path, FpvImuModel imu_model, FpvBlackboxRing* bbl_sink) {
    (void)eeprom_path;
    memset(&g_qs, 0, sizeof(g_qs));
    g_qs.imu_model = imu_model;
    g_qs.bbl_sink  = bbl_sink;
    memset(g_qs.osd, ' ', sizeof(g_qs.osd));
    for (int i = 0; i < 16; ++i) {
        g_qs.crsf_raw[i] = (i == 2 || i >= 4) ? 172u : 992u;
    }
    if (g_qs.bbl_sink && g_qs.bbl_sink->data) {
        qs_write_bbl_header();
    }
#if defined(REALDRONE_WITH_QUICKSILVER)
    simulator_init();
#endif
}

static void qs_vt_advance_clock_us(uint64_t delta_us) {
    g_qs.last_delta_us = delta_us;
    g_qs.sim_time_us  += delta_us;
    g_qs.sim_time_ns  += delta_us * 1000ULL;
}

static void qs_vt_inject_imu_sample(const float gyro_dps[3],
                                    const float acc_g[3],
                                    float       vbat_sag_v,
                                    float       vbat_ocv_v,
                                    float       ibat_a,
                                    const float erpm[4]) {
    if (gyro_dps) {
        g_qs.gyro_dps[0] = gyro_dps[0];
        g_qs.gyro_dps[1] = gyro_dps[1];
        g_qs.gyro_dps[2] = gyro_dps[2];
    }
    if (acc_g) {
        g_qs.acc_g[0] = acc_g[0];
        g_qs.acc_g[1] = acc_g[1];
        g_qs.acc_g[2] = acc_g[2];
    }
    g_qs.vbat_sag_v = vbat_sag_v;
    g_qs.vbat_ocv_v = vbat_ocv_v;
    g_qs.ibat_a     = ibat_a;
    if (erpm) {
        for (int m = 0; m < 4; ++m) {
            g_qs.dshot_rpm[m] = (erpm[m] > 0.0f) ? (uint32_t)lroundf(erpm[m]) : 0u;
        }
    }
}

static void qs_vt_deliver_crsf_frame(const FpvCrsfPacket* pkt, bool dropped) {
    if (dropped || !pkt) {
        g_qs.crsf_dropped_count++;
        g_qs.consecutive_drops++;
        /* Enter failsafe after 50 consecutive lost frames (100 ms @ 500 Hz) */
        if (g_qs.consecutive_drops >= 50u) {
            g_qs.failsafe = true;
            g_qs.armed    = false;
        }
        return;
    }

    g_qs.crsf_received_count++;
    g_qs.consecutive_drops = 0u;
    g_qs.rx_ready          = true;
    g_qs.rx_updated        = true;
    g_qs.failsafe          = false;

    for (int i = 0; i < 16; ++i) {
        g_qs.crsf_raw[i] = pkt->ch_11bit[i];
    }

    /* AETR stick channels */
    g_qs.rx_roll     = qs_crsf_to_norm(pkt->ch_11bit[0]);
    g_qs.rx_pitch    = qs_crsf_to_norm(pkt->ch_11bit[1]);
    g_qs.rx_throttle = qs_clampf(0.5f * (qs_crsf_to_norm(pkt->ch_11bit[2]) + 1.0f), 0.0f, 1.0f);
    g_qs.rx_yaw      = qs_crsf_to_norm(pkt->ch_11bit[3]);

    /* Populate ALL 12 AUX channels state.aux[0..11] from CRSF ch[4..15] */
    for (uint32_t a = 0u; a < FPV_QS_AUX_COUNT; ++a) {
        g_qs.aux[a] = (pkt->ch_11bit[4u + a] >= 1400u) ? 1u : 0u;
    }

    /* AUX_CHANNEL_0 = arming switch in Quicksilver default profile */
    g_qs.armed = (g_qs.aux[0] != 0u) && !g_qs.failsafe;
}

static void qs_vt_run_scheduler_tick(float out_motor_throttle_0_1[4]) {
    g_qs.loop_counter++;

#if defined(REALDRONE_WITH_QUICKSILVER)
    simulator_update();
    quicksilver_scheduler_step();
#else
    /* Clean standalone Stage-1 Quicksilver-style acro PID + QuadX mixer fallback */
    const float dt = (g_qs.last_delta_us > 0ULL) ? ((float)g_qs.last_delta_us * 1e-6f) : 125e-6f;
    if (!g_qs.armed || g_qs.failsafe) {
        for (int ax = 0; ax < 3; ++ax) {
            g_qs.pid_i[ax]    = 0.0f;
            g_qs.prev_gyro[ax] = g_qs.gyro_dps[ax];
        }
        for (int m = 0; m < 4; ++m) {
            g_qs.motors[m] = 0.0f;
        }
    } else {
        const float max_rate_dps[3] = {670.0f, 670.0f, 500.0f};
        const float kp[3]           = {0.0011f, 0.0012f, 0.0014f};
        const float ki[3]           = {0.0018f, 0.0018f, 0.0016f};
        const float kd[3]           = {0.000018f, 0.000020f, 0.0f};
        const float stick[3]        = {g_qs.rx_roll, g_qs.rx_pitch, g_qs.rx_yaw};

        float pid[3];
        for (int ax = 0; ax < 3; ++ax) {
            const float sp    = stick[ax] * max_rate_dps[ax];
            const float err   = sp - g_qs.gyro_dps[ax];
            const float dgyro = (g_qs.gyro_dps[ax] - g_qs.prev_gyro[ax]) / dt;
            g_qs.prev_gyro[ax] = g_qs.gyro_dps[ax];
            g_qs.pid_i[ax]     = qs_clampf(g_qs.pid_i[ax] + err * ki[ax] * dt, -0.35f, 0.35f);
            pid[ax]            = qs_clampf(kp[ax] * err + g_qs.pid_i[ax] - kd[ax] * dgyro, -0.5f, 0.5f);
        }

        const float idle = 0.055f;
        const float thr  = idle + (1.0f - idle) * g_qs.rx_throttle;
        /* Quicksilver / Betaflight QuadX motor ordering:
         * M0 = Rear Right, M1 = Front Right, M2 = Rear Left, M3 = Front Left */
        g_qs.motors[0] = qs_clampf(thr - pid[0] + pid[1] - pid[2], idle, 1.0f);
        g_qs.motors[1] = qs_clampf(thr - pid[0] - pid[1] + pid[2], idle, 1.0f);
        g_qs.motors[2] = qs_clampf(thr + pid[0] + pid[1] + pid[2], idle, 1.0f);
        g_qs.motors[3] = qs_clampf(thr + pid[0] - pid[1] - pid[2], idle, 1.0f);
    }
#endif

    if (g_qs.armed && g_qs.bbl_sink && g_qs.bbl_sink->data) {
        qs_write_bbl_frame();
    }

    if (out_motor_throttle_0_1) {
        for (int m = 0; m < 4; ++m) {
            out_motor_throttle_0_1[m] = g_qs.motors[m];
        }
    }
}

static void qs_vt_shutdown(void) {
    g_qs.armed    = false;
    g_qs.failsafe = false;
    for (int m = 0; m < 4; ++m) {
        g_qs.motors[m] = 0.0f;
    }
}

static const FpvFirmwareVTable kQuicksilverVTable = {
    qs_vt_init,
    qs_vt_advance_clock_us,
    qs_vt_inject_imu_sample,
    qs_vt_deliver_crsf_frame,
    qs_vt_run_scheduler_tick,
    qs_vt_shutdown,
    NULL
};

const FpvFirmwareVTable* FpvGetQuicksilverVTable(void) {
    return &kQuicksilverVTable;
}
