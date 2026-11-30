/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * RealDrone-FPV (libfpv-hetero) — Stage-4 Portable C11 BossHobby/QUICKSILVER SITL Shim
 *
 * Clean C11 replacement for upstream third_party/quicksilver/src/io/simulator.c:
 *   - Eliminates POSIX-only <pthread.h>, <sys/mman.h>, and shm_open("/tmp/quac_sim")
 *   - Replaces infinite scheduler_run() loop with deterministic single-pass ticking
 *   - Drives time_cycles()/time_micros() deterministically from sim_time_ns
 *   - Maps ALL 12 AUX channels state.aux[0..11] from 11-bit CRSF ch[4..15]
 *   - Routes Blackbox writes lock-free into FpvBlackboxRing (zero fopen/fflush)
 */

#ifndef LIBFPV_HETERO_QUICKSILVER_SITL_SHIM_H
#define LIBFPV_HETERO_QUICKSILVER_SITL_SHIM_H

#include <stdbool.h>
#include <stdint.h>

#include "libfpv_hetero/firmware_vtable.h"

#ifdef __cplusplus
extern "C" {
#endif

#define FPV_QS_AUX_COUNT 12u
#define FPV_QS_OSD_COLS  50u
#define FPV_QS_OSD_ROWS  18u

typedef struct FpvQuicksilverState {
    FpvImuModel      imu_model;
    uint64_t         sim_time_us;
    uint64_t         sim_time_ns;
    uint64_t         last_delta_us;
    uint32_t         loop_counter;

    /* Main 4 stick channels (roll/pitch/yaw in [-1, 1], throttle in [0, 1]) */
    float            rx_roll;
    float            rx_pitch;
    float            rx_yaw;
    float            rx_throttle;

    /* All 12 AUX channels mapped from CRSF ch[4..15] (fixing upstream 4-AUX limit) */
    uint8_t          aux[FPV_QS_AUX_COUNT];
    uint16_t         crsf_raw[16];

    bool             rx_ready;
    bool             rx_updated;
    bool             failsafe;
    bool             armed;
    uint32_t         consecutive_drops;
    uint64_t         crsf_received_count;
    uint64_t         crsf_dropped_count;

    /* Latest IMU & powertrain telemetry */
    float            gyro_dps[3];
    float            acc_g[3];
    float            vbat_sag_v;
    float            vbat_ocv_v;
    float            ibat_a;
    uint32_t         dshot_rpm[4];

    /* PID integrator / derivative state (standalone Stage-1 fallback path) */
    float            pid_i[3];
    float            prev_gyro[3];
    float            motors[4];

    /* 50x18 HD OSD canvas matching Quicksilver simulator_osd_* */
    uint8_t          osd[FPV_QS_OSD_COLS * FPV_QS_OSD_ROWS];

    /* Lock-free Blackbox sink */
    FpvBlackboxRing* bbl_sink;
    uint64_t         bbl_bytes_written;
} FpvQuicksilverState;

/* Returns the C11 FpvFirmwareVTable wired to the portable Quicksilver SITL shim. */
const FpvFirmwareVTable* FpvGetQuicksilverVTable(void);

/* Deterministic virtual time clock (500 MHz virtual cycle counter matching native/time.c). */
uint32_t FpvQuicksilverTimeCycles(void);
uint32_t FpvQuicksilverTimeMicros(void);
uint32_t FpvQuicksilverTimeMillis(void);

/* Route Quicksilver Blackbox device writes straight into FpvBlackboxRing. */
void FpvQuicksilverBlackboxWrite(const uint8_t* data, uint32_t size);

/* Read-only inspection pointer for telemetry / tests. */
const FpvQuicksilverState* FpvQuicksilverGetState(void);

#ifdef __cplusplus
}
#endif

#endif /* LIBFPV_HETERO_QUICKSILVER_SITL_SHIM_H */
