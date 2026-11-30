/* SPDX-License-Identifier: GPL-3.0-or-later OR MIT
 *
 * RealDrone-FPV (libfpv-hetero) — C11 Multi-Rate HIL Scheduler,
 * Async ExpressLRS CRSF Gate & Virtual MEMS IMU Frontend.
 *
 * Implements exact integer-microsecond tracking for:
 *   - ICM-42688-P @ 8,000 Hz (D = 8  from 64 kHz -> 125 us exact)
 *   - BMI270      @ 3,200 Hz (D = 20 from 64 kHz -> alternating 312/313 us,
 *                              625 us exact every 2 ticks, zero cumulative drift)
 *   - Asynchronous 125..1000 Hz ExpressLRS 11-bit CRSF [172..1811] arrival gate
 *     with crystal drift (ppb), Gaussian arrival jitter, and RF packet-loss gating.
 */

#ifndef LIBFPV_HETERO_MULTIRATE_SCHEDULER_H
#define LIBFPV_HETERO_MULTIRATE_SCHEDULER_H

#include <stdbool.h>
#include <stdint.h>

#include "libfpv_hetero/firmware_vtable.h"

#ifdef __cplusplus
extern "C" {
#endif

#define FPV_CRSF_CH_MIN 172u
#define FPV_CRSF_CH_MID 992u
#define FPV_CRSF_CH_MAX 1811u

/* 64 kHz master mechanical/electrical step duration in exact integer nanoseconds */
#define FPV_STEP_64KHZ_NS 15625ULL

/* Supported ExpressLRS packet rate table */
typedef struct FpvElrsLinkModel {
    uint32_t rate_hz;            /* 125, 150, 250, 333, 500, or 1000 Hz */
    int32_t  clock_drift_ppb;    /* Crystal mismatch in parts-per-billion (e.g., +/-20,000 ppb = +/-20 ppm) */
    uint32_t jitter_sigma_ns;    /* 1-sigma arrival jitter [ns] (e.g., 15,000 ns = 15 us) */
    uint32_t uart_latency_ns;    /* CRSF serial framing + UART wire delay [ns] */
    float    packet_loss_prob;   /* Per-packet drop probability [0.0 .. 1.0] (or overridden externally) */
    float    burst_stay_prob;    /* Gilbert-Elliott P(drop | prev dropped) for burst fades [0.0 .. 0.99] */

    /* Internal deterministic PRNG & link statistics state */
    uint64_t rng_state[2];       /* xorshift128+ / splitmix64 seeded state */
    int32_t  prev_jitter_ns;     /* Previous zero-mean offset for bounded jitter delta */
    bool     in_fade_burst;
    uint8_t  lq_window[100];     /* Rolling 100-packet survival ring (exact ELRS LQ definition) */
    uint32_t lq_cursor;
    uint32_t lq_filled;
    uint32_t lq_hits;

    /* Counters for diagnostics & telemetry */
    uint64_t total_slots;
    uint64_t delivered_packets;
    uint64_t dropped_packets;
    uint64_t last_arrival_ns;
    uint64_t min_interval_ns;
    uint64_t max_interval_ns;
} FpvElrsLinkModel;

/* 2nd-order Direct-Form-II Transposed biquad state (per axis) */
typedef struct FpvBiquadDf2t {
    float b0, b1, b2;
    float a1, a2;
    float z1, z2;
} FpvBiquadDf2t;

/* Virtual MEMS IMU frontend: 64 kHz silicone FC grommet filter + AAF + white/GM bias noise */
typedef struct FpvImuFrontend {
    FpvImuModel   model;
    FpvBiquadDf2t grommet_gyro[3];
    FpvBiquadDf2t grommet_acc[3];
    FpvBiquadDf2t aaf_gyro[3];
    FpvBiquadDf2t aaf_acc[3];
    float         gyro_bias_dps[3];
    float         gyro_noise_std_dps;
    float         acc_noise_std_g;
    float         bias_tau_s;
    float         bias_rw_std_dps;
    uint64_t      rng_state[2];
} FpvImuFrontend;

/* Exact 11-bit CRSF conversions matching Betaflight crsf.c (172..992..1811) */
uint16_t FpvFloatToCrsf11Bit(float norm_m1_p1);
float    FpvCrsf11BitToFloat(uint16_t ch_11bit);
float    FpvCrsf11BitToPwmUs(uint16_t ch_11bit);
uint8_t  FpvElrsRateToRfMode(uint32_t rate_hz);

/* Initialize FpvMultiRateScheduler with exact integer decimation (D=8 for 8 kHz, D=20 for 3.2 kHz) */
void FpvSchedulerInit(FpvMultiRateScheduler*   s,
                      const FpvFirmwareVTable* fw,
                      FpvImuModel              imu,
                      uint32_t                 elrs_rate_hz,
                      int32_t                  clock_drift_ppb);

/* Initialize deterministic ExpressLRS link model (jitter + crystal drift + RF loss) */
void FpvElrsLinkInit(FpvElrsLinkModel* link,
                     uint32_t          rate_hz,
                     int32_t           clock_drift_ppb,
                     uint32_t          jitter_sigma_ns,
                     float             packet_loss_prob,
                     uint64_t          seed);

/* Sample next bounded Gaussian arrival jitter delta [ns] and RF packet survival outcome */
int32_t FpvElrsSampleJitterDeltaNs(FpvElrsLinkModel* link);
bool    FpvElrsSamplePacketSurvival(FpvElrsLinkModel* link, bool force_drop);
uint8_t FpvElrsGetLinkQualityPercent(const FpvElrsLinkModel* link);

/* Step the 64 kHz multi-rate scheduler with integrated ELRS jitter/loss gate.
 * Returns true on ticks where the flight controller scheduler ran (8 kHz or 3.2 kHz). */
bool FpvSchedulerStep64kHz(FpvMultiRateScheduler* s,
                           FpvElrsLinkModel*      link,
                           const float            aaf_gyro_dps[3],
                           const float            aaf_acc_g[3],
                           float                  vbat_sag_v,
                           float                  vbat_ocv_v,
                           float                  ibat_a,
                           const float            erpm[4],
                           const FpvCrsfPacket*   latest_tx_state,
                           bool                   force_rf_drop,
                           float                  out_motors[4]);

/* Initialize silicone grommet mount filter + AAF biquads at 64 kHz sample rate */
void FpvImuFrontendInit(FpvImuFrontend* fe,
                        FpvImuModel     model,
                        float           grommet_freq_hz,
                        float           grommet_zeta,
                        uint64_t        seed);

/* Step 64 kHz virtual MEMS IMU filter chain (returns AAF-filtered gyro [dps] and acc [g]) */
void FpvImuFrontendStep64kHz(FpvImuFrontend* fe,
                             const float     raw_gyro_dps[3],
                             const float     raw_acc_g[3],
                             float           out_gyro_dps[3],
                             float           out_acc_g[3]);

#ifdef __cplusplus
}
#endif

#endif /* LIBFPV_HETERO_MULTIRATE_SCHEDULER_H */
