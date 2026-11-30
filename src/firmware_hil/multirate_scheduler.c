/* SPDX-License-Identifier: GPL-3.0-or-later OR MIT
 *
 * RealDrone-FPV (libfpv-hetero) — C11 Multi-Rate HIL Scheduler,
 * Async ExpressLRS CRSF Gate & Virtual MEMS IMU Frontend.
 */

#include "multirate_scheduler.h"

#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static uint64_t splitmix64_next(uint64_t* x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z          = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z          = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint64_t xorshift128p_next(uint64_t s[2]) {
    uint64_t       s1 = s[0];
    const uint64_t s0 = s[1];
    const uint64_t r  = s0 + s1;
    s[0]              = s0;
    s1 ^= s1 << 23;
    s[1] = s1 ^ s0 ^ (s1 >> 18) ^ (s0 >> 5);
    return r;
}

static double rng_uniform01(uint64_t s[2]) {
    /* 53-bit uniform in [0, 1) */
    const uint64_t u = xorshift128p_next(s) >> 11;
    return (double)u * (1.0 / 9007199254740992.0);
}

static double rng_gaussian(uint64_t s[2]) {
    double u1 = rng_uniform01(s);
    double u2 = rng_uniform01(s);
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

static float biquad_step(FpvBiquadDf2t* bq, float x) {
    const float y = bq->b0 * x + bq->z1;
    bq->z1        = bq->b1 * x - bq->a1 * y + bq->z2;
    bq->z2        = bq->b2 * x - bq->a2 * y;
    return y;
}

static void biquad_design_butterworth_lpf(FpvBiquadDf2t* bq, double fs, double fc) {
    memset(bq, 0, sizeof(*bq));
    const double k    = tan(M_PI * fc / fs);
    const double k2   = k * k;
    const double sq2  = 1.4142135623730951;
    const double norm = 1.0 / (1.0 + sq2 * k + k2);
    bq->b0            = (float)(k2 * norm);
    bq->b1            = (float)(2.0 * k2 * norm);
    bq->b2            = (float)(k2 * norm);
    bq->a1            = (float)(2.0 * (k2 - 1.0) * norm);
    bq->a2            = (float)((1.0 - sq2 * k + k2) * norm);
}

/* Bilinear transform of H_mount(s) = (w_g^2 + 2*zeta*w_g*s) / (s^2 + 2*zeta*w_g*s + w_g^2)
 * Unity gain at DC (H(0) = 1), resonant peak near f_g, -20 dB/decade high-frequency rolloff. */
static void biquad_design_grommet_mount(FpvBiquadDf2t* bq, double fs, double f_g, double zeta) {
    memset(bq, 0, sizeof(*bq));
    const double wg = 2.0 * M_PI * f_g;
    const double c  = 2.0 * fs; /* Bilinear pre-warp factor 2/T */
    const double wg2 = wg * wg;
    const double two_z_wg_c = 2.0 * zeta * wg * c;
    const double c2 = c * c;

    const double a0 = c2 + two_z_wg_c + wg2;
    const double a1 = 2.0 * (wg2 - c2);
    const double a2 = c2 - two_z_wg_c + wg2;

    const double b0 = wg2 + two_z_wg_c;
    const double b1 = 2.0 * wg2;
    const double b2 = wg2 - two_z_wg_c;

    const double inv_a0 = 1.0 / a0;
    bq->b0 = (float)(b0 * inv_a0);
    bq->b1 = (float)(b1 * inv_a0);
    bq->b2 = (float)(b2 * inv_a0);
    bq->a1 = (float)(a1 * inv_a0);
    bq->a2 = (float)(a2 * inv_a0);
}

uint16_t FpvFloatToCrsf11Bit(float norm_m1_p1) {
    if (norm_m1_p1 < -1.0f) norm_m1_p1 = -1.0f;
    if (norm_m1_p1 > 1.0f) norm_m1_p1 = 1.0f;
    const float span = (norm_m1_p1 >= 0.0f)
                           ? (float)(FPV_CRSF_CH_MAX - FPV_CRSF_CH_MID)
                           : (float)(FPV_CRSF_CH_MID - FPV_CRSF_CH_MIN);
    const float raw = (float)FPV_CRSF_CH_MID + norm_m1_p1 * span;
    long        v   = lroundf(raw);
    if (v < (long)FPV_CRSF_CH_MIN) v = (long)FPV_CRSF_CH_MIN;
    if (v > (long)FPV_CRSF_CH_MAX) v = (long)FPV_CRSF_CH_MAX;
    return (uint16_t)v;
}

float FpvCrsf11BitToFloat(uint16_t ch_11bit) {
    if (ch_11bit < FPV_CRSF_CH_MIN) ch_11bit = FPV_CRSF_CH_MIN;
    if (ch_11bit > FPV_CRSF_CH_MAX) ch_11bit = FPV_CRSF_CH_MAX;
    if (ch_11bit >= FPV_CRSF_CH_MID) {
        return (float)(ch_11bit - FPV_CRSF_CH_MID) / (float)(FPV_CRSF_CH_MAX - FPV_CRSF_CH_MID);
    }
    return -(float)(FPV_CRSF_CH_MID - ch_11bit) / (float)(FPV_CRSF_CH_MID - FPV_CRSF_CH_MIN);
}

float FpvCrsf11BitToPwmUs(uint16_t ch_11bit) {
    /* Betaflight crsf.c standard linear conversion: 992 -> 1500 us, 172 -> 987.5 us, 1811 -> 2011.875 us */
    return (((float)ch_11bit - 992.0f) * 5.0f / 8.0f) + 1500.0f;
}

uint8_t FpvElrsRateToRfMode(uint32_t rate_hz) {
    if (rate_hz >= 1000u) return 11u; /* ELRS 2.4 GHz F1000 */
    if (rate_hz >= 500u) return 9u;   /* ELRS 2.4 GHz 500 Hz */
    if (rate_hz >= 333u) return 8u;   /* ELRS 2.4 GHz 333 Hz Full */
    if (rate_hz >= 250u) return 7u;   /* ELRS 2.4 GHz 250 Hz */
    if (rate_hz >= 150u) return 6u;   /* ELRS 2.4 GHz 150 Hz */
    return 5u;                        /* ELRS 125 Hz / 100 Hz */
}

void FpvSchedulerInit(FpvMultiRateScheduler*   s,
                      const FpvFirmwareVTable* fw,
                      FpvImuModel              imu,
                      uint32_t                 elrs_rate_hz,
                      int32_t                  clock_drift_ppb) {
    if (!s) return;
    memset(s, 0, sizeof(*s));
    s->fw               = fw;
    s->imu              = imu;
    s->decim_factor     = (imu == FPV_IMU_BMI270_3P2KHZ) ? 20u : 8u;
    s->step_64k         = 0ULL;
    s->sim_time_ns      = 0ULL;
    s->reported_time_us = 0ULL;
    s->elrs_rate_hz     = (elrs_rate_hz >= 50u && elrs_rate_hz <= 2000u) ? elrs_rate_hz : 500u;
    s->clock_drift_ppb  = clock_drift_ppb;

    const uint64_t base_period_ns = 1000000000ULL / s->elrs_rate_hz;
    const int64_t  drift_ns       = ((int64_t)base_period_ns * (int64_t)clock_drift_ppb) / 1000000000LL;
    s->next_crsf_rx_ns            = (uint64_t)((int64_t)base_period_ns + drift_ns);
}

void FpvElrsLinkInit(FpvElrsLinkModel* link,
                     uint32_t          rate_hz,
                     int32_t           clock_drift_ppb,
                     uint32_t          jitter_sigma_ns,
                     float             packet_loss_prob,
                     uint64_t          seed) {
    if (!link) return;
    memset(link, 0, sizeof(*link));
    link->rate_hz          = (rate_hz >= 50u && rate_hz <= 2000u) ? rate_hz : 500u;
    link->clock_drift_ppb  = clock_drift_ppb;
    link->jitter_sigma_ns  = jitter_sigma_ns;
    /* Typical 420 kbaud CRSF 26-byte RC frame wire time ~620 us (or ~260 us @ 1 Mbaud) */
    link->uart_latency_ns  = 260000u;
    if (packet_loss_prob < 0.0f) packet_loss_prob = 0.0f;
    if (packet_loss_prob > 1.0f) packet_loss_prob = 1.0f;
    link->packet_loss_prob = packet_loss_prob;
    link->burst_stay_prob  = 0.0f;

    uint64_t st         = seed ? seed : 0x51A7C0DE12345678ULL;
    link->rng_state[0]  = splitmix64_next(&st);
    link->rng_state[1]  = splitmix64_next(&st);
    link->min_interval_ns = UINT64_MAX;
}

int32_t FpvElrsSampleJitterDeltaNs(FpvElrsLinkModel* link) {
    if (!link || link->jitter_sigma_ns == 0u) return 0;
    const uint64_t base_period_ns = 1000000000ULL / (link->rate_hz ? link->rate_hz : 500u);
    const int64_t  max_offset     = (int64_t)(base_period_ns / 4ULL); /* <= 25% of frame period */
    double         raw_off        = rng_gaussian(link->rng_state) * (double)link->jitter_sigma_ns;
    if (raw_off > (double)max_offset) raw_off = (double)max_offset;
    if (raw_off < -(double)max_offset) raw_off = -(double)max_offset;
    const int32_t next_off = (int32_t)llround(raw_off);
    /* Return differential offset so arrival time jitters around crystal phase without random-walk drift */
    const int32_t delta = next_off - link->prev_jitter_ns;
    link->prev_jitter_ns = next_off;
    return delta;
}

bool FpvElrsSamplePacketSurvival(FpvElrsLinkModel* link, bool force_drop) {
    if (!link) return !force_drop;
    bool survived = true;
    if (force_drop) {
        survived            = false;
        link->in_fade_burst = true;
    } else if (link->packet_loss_prob <= 0.0f) {
        survived            = true;
        link->in_fade_burst = false;
    } else if (link->packet_loss_prob >= 1.0f) {
        survived            = false;
        link->in_fade_burst = true;
    } else {
        const double u = rng_uniform01(link->rng_state);
        if (link->in_fade_burst && link->burst_stay_prob > 0.0f) {
            survived = (u >= (double)link->burst_stay_prob);
        } else {
            survived = (u >= (double)link->packet_loss_prob);
        }
        link->in_fade_burst = !survived;
    }

    /* Update exact 100-packet rolling ELRS LQ window */
    if (link->lq_filled == 100u) {
        link->lq_hits -= link->lq_window[link->lq_cursor];
    } else {
        link->lq_filled++;
    }
    const uint8_t hit             = survived ? 1u : 0u;
    link->lq_window[link->lq_cursor] = hit;
    link->lq_hits += hit;
    link->lq_cursor = (link->lq_cursor + 1u) % 100u;

    link->total_slots++;
    if (survived) {
        link->delivered_packets++;
    } else {
        link->dropped_packets++;
    }
    return survived;
}

uint8_t FpvElrsGetLinkQualityPercent(const FpvElrsLinkModel* link) {
    if (!link || link->lq_filled == 0u) return 100u;
    return (uint8_t)((link->lq_hits * 100u) / link->lq_filled);
}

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
                           float                  out_motors[4]) {
    if (!s || !s->fw) return false;

    const uint64_t next_time_ns  = s->sim_time_ns + FPV_STEP_64KHZ_NS;
    const bool     elrs_due      = (next_time_ns >= s->next_crsf_rx_ns);
    int32_t        jitter_ns     = 0;
    bool           survived      = !force_rf_drop;
    FpvCrsfPacket  gated_packet;
    const FpvCrsfPacket* pkt_ptr = latest_tx_state;

    if (elrs_due && link) {
        if (link->last_arrival_ns > 0ULL && next_time_ns > link->last_arrival_ns) {
            const uint64_t dt = next_time_ns - link->last_arrival_ns;
            if (dt < link->min_interval_ns) link->min_interval_ns = dt;
            if (dt > link->max_interval_ns) link->max_interval_ns = dt;
        }
        link->last_arrival_ns = next_time_ns;
        jitter_ns             = FpvElrsSampleJitterDeltaNs(link);
        survived              = FpvElrsSamplePacketSurvival(link, force_rf_drop);

        if (latest_tx_state) {
            gated_packet            = *latest_tx_state;
            gated_packet.lq_percent = FpvElrsGetLinkQualityPercent(link);
            gated_packet.rf_mode    = FpvElrsRateToRfMode(link->rate_hz);
            pkt_ptr                 = &gated_packet;
        }
    }

    const uint64_t prev_reported_us = s->reported_time_us;
    StepMultiRateSitl64kHz(s,
                           aaf_gyro_dps,
                           aaf_acc_g,
                           vbat_sag_v,
                           vbat_ocv_v,
                           ibat_a,
                           erpm,
                           pkt_ptr,
                           jitter_ns,
                           survived,
                           out_motors);
    return (s->reported_time_us != prev_reported_us);
}

void FpvImuFrontendInit(FpvImuFrontend* fe,
                        FpvImuModel     model,
                        float           grommet_freq_hz,
                        float           grommet_zeta,
                        uint64_t        seed) {
    if (!fe) return;
    memset(fe, 0, sizeof(*fe));
    fe->model = model;

    const double fs     = 64000.0;
    const double fg     = (grommet_freq_hz > 10.0f) ? (double)grommet_freq_hz : 180.0;
    const double zg     = (grommet_zeta > 0.05f) ? (double)grommet_zeta : 0.25;
    const double fc_aaf = (model == FPV_IMU_BMI270_3P2KHZ) ? 1280.0 : 3200.0;

    for (int ax = 0; ax < 3; ++ax) {
        biquad_design_grommet_mount(&fe->grommet_gyro[ax], fs, fg, zg);
        biquad_design_grommet_mount(&fe->grommet_acc[ax], fs, fg, zg);
        biquad_design_butterworth_lpf(&fe->aaf_gyro[ax], fs, fc_aaf);
        biquad_design_butterworth_lpf(&fe->aaf_acc[ax], fs, fc_aaf);
    }

    /* Datasheet noise densities scaled to 64 kHz discrete step bandwidth:
     * ICM-42688-P: 0.0028 dps/sqrt(Hz) * sqrt(32000) ~ 0.50 dps RMS pre-AAF -> ~0.16 dps post-AAF
     * BMI270     : 0.0070 dps/sqrt(Hz) * sqrt(32000) ~ 1.25 dps RMS pre-AAF -> ~0.25 dps post-AAF */
    fe->gyro_noise_std_dps = (model == FPV_IMU_BMI270_3P2KHZ) ? 1.25f : 0.50f;
    fe->acc_noise_std_g    = (model == FPV_IMU_BMI270_3P2KHZ) ? 0.012f : 0.006f;
    fe->bias_tau_s         = 120.0f;
    fe->bias_rw_std_dps    = 0.002f;

    uint64_t st       = seed ? seed : 0x1A2B3C4D5E6F7788ULL;
    fe->rng_state[0]  = splitmix64_next(&st);
    fe->rng_state[1]  = splitmix64_next(&st);
}

void FpvImuFrontendStep64kHz(FpvImuFrontend* fe,
                             const float     raw_gyro_dps[3],
                             const float     raw_acc_g[3],
                             float           out_gyro_dps[3],
                             float           out_acc_g[3]) {
    if (!fe || !raw_gyro_dps || !raw_acc_g || !out_gyro_dps || !out_acc_g) return;

    const float dt    = 1.0f / 64000.0f;
    const float phi_b = expf(-dt / (fe->bias_tau_s > 1.0f ? fe->bias_tau_s : 120.0f));
    const float sig_b = fe->bias_rw_std_dps * sqrtf(1.0f - phi_b * phi_b);

    for (int ax = 0; ax < 3; ++ax) {
        const float mounted_g = biquad_step(&fe->grommet_gyro[ax], raw_gyro_dps[ax]);
        const float mounted_a = biquad_step(&fe->grommet_acc[ax], raw_acc_g[ax]);

        const float ng = (fe->gyro_noise_std_dps > 0.0f)
                             ? (float)(rng_gaussian(fe->rng_state) * (double)fe->gyro_noise_std_dps)
                             : 0.0f;
        const float na = (fe->acc_noise_std_g > 0.0f)
                             ? (float)(rng_gaussian(fe->rng_state) * (double)fe->acc_noise_std_g)
                             : 0.0f;

        if (sig_b > 0.0f) {
            fe->gyro_bias_dps[ax] =
                phi_b * fe->gyro_bias_dps[ax] + (float)(rng_gaussian(fe->rng_state) * (double)sig_b);
        }

        out_gyro_dps[ax] = biquad_step(&fe->aaf_gyro[ax], mounted_g + ng + fe->gyro_bias_dps[ax]);
        out_acc_g[ax]    = biquad_step(&fe->aaf_acc[ax], mounted_a + na);
    }
}
