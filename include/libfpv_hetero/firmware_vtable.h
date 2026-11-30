// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// Canonical C11 / C++20 multi-rate Firmware-in-the-Loop (HIL) VTable, 11-bit CRSF
// ExpressLRS packet contract, lock-free 256 MiB Blackbox SPSC ring, and exact
// integer-microsecond 64 kHz -> 8 kHz / 3.2 kHz scheduler (Workstream 5).
#ifndef LIBFPV_HETERO_FIRMWARE_VTABLE_H
#define LIBFPV_HETERO_FIRMWARE_VTABLE_H

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
#include <atomic>
#define FPV_C_ALIGNAS(N) alignas(N)
typedef std::atomic<uint64_t> fpv_atomic_u64_t;
static_assert(sizeof(std::atomic<uint64_t>) == sizeof(uint64_t),
              "std::atomic<uint64_t> must match 8-byte C11 _Atomic uint64_t ABI");
#define FPV_U64_LOAD_RELAXED(p)   ((p)->load(std::memory_order_relaxed))
#define FPV_U64_LOAD_ACQUIRE(p)   ((p)->load(std::memory_order_acquire))
#define FPV_U64_STORE_RELAXED(p, v) ((p)->store((v), std::memory_order_relaxed))
#define FPV_U64_STORE_RELEASE(p, v) ((p)->store((v), std::memory_order_release))
extern "C" {
#else
#include <stdalign.h>
#include <stdatomic.h>
#define FPV_C_ALIGNAS(N) _Alignas(N)
typedef _Atomic uint64_t fpv_atomic_u64_t;
#define FPV_U64_LOAD_RELAXED(p)   atomic_load_explicit((p), memory_order_relaxed)
#define FPV_U64_LOAD_ACQUIRE(p)   atomic_load_explicit((p), memory_order_acquire)
#define FPV_U64_STORE_RELAXED(p, v) atomic_store_explicit((p), (v), memory_order_relaxed)
#define FPV_U64_STORE_RELEASE(p, v) atomic_store_explicit((p), (v), memory_order_release)
#endif

// =============================================================================
// Virtual MEMS IMU Models (Exact Integer Decimation from 64 kHz Master Clock)
// =============================================================================
typedef enum FpvImuModel {
    FPV_IMU_ICM42688P_8KHZ = 0, // Exact decimation D = 8  from 64 kHz (dt = 125.0 us exact)
    FPV_IMU_BMI270_3P2KHZ  = 1  // Exact decimation D = 20 from 64 kHz (dt = 312.5 us -> 312/313 us)
} FpvImuModel;

// =============================================================================
// 11-bit CRSF / ExpressLRS Radio Frame (172..1811, Center 992)
// =============================================================================
#define FPV_CRSF_CHANNEL_MIN    172u
#define FPV_CRSF_CHANNEL_MID    992u
#define FPV_CRSF_CHANNEL_MAX    1811u
#define FPV_CRSF_CHANNEL_COUNT  16u

typedef struct FpvCrsfPacket {
    uint16_t ch_11bit[FPV_CRSF_CHANNEL_COUNT]; // 11-bit CRSF quantized channels [172..1811]
    uint8_t  lq_percent;                       // Link Quality [0..100]
    uint8_t  rf_mode;                          // ELRS RFMD index
    int8_t   rssi_dbm;                         // Simulated RSSI [dBm]
    int8_t   snr_db;                           // Simulated SNR [dB]
    uint16_t tx_power_mw;                      // Simulated TX power [mW]
} FpvCrsfPacket;

static inline uint16_t FpvQuantizeStickToCrsf11Bit(float norm_neg1_to_pos1) {
    float clamped = norm_neg1_to_pos1;
    if (clamped < -1.0f) clamped = -1.0f;
    if (clamped >  1.0f) clamped =  1.0f;
    // Map [-1, +1] -> [172, 1811] (span = 1639, center 0.0 -> 991.5 rounded to 992)
    float scaled = 991.5f + clamped * 819.5f;
    int32_t q = (int32_t)(scaled + 0.5f);
    if (q < (int32_t)FPV_CRSF_CHANNEL_MIN) q = (int32_t)FPV_CRSF_CHANNEL_MIN;
    if (q > (int32_t)FPV_CRSF_CHANNEL_MAX) q = (int32_t)FPV_CRSF_CHANNEL_MAX;
    return (uint16_t)q;
}

static inline float FpvCrsf11BitToNorm(uint16_t raw_11bit) {
    if (raw_11bit <= FPV_CRSF_CHANNEL_MIN) return -1.0f;
    if (raw_11bit >= FPV_CRSF_CHANNEL_MAX) return  1.0f;
    return ((float)raw_11bit - 991.5f) / 819.5f;
}

// =============================================================================
// Lock-Free 256 MiB SPSC Blackbox (.bbl) Ring Buffer
// =============================================================================
#define FPV_BBL_RING_BYTES (256u * 1024u * 1024u) // 256 MiB default slice inside DDR5 arena
#define FPV_BBL_RING_MASK  (FPV_BBL_RING_BYTES - 1u)

typedef struct FpvBlackboxRing {
    FPV_C_ALIGNAS(64) fpv_atomic_u64_t write_pos;      // Producer: CCD1 SITL thread
    FPV_C_ALIGNAS(64) fpv_atomic_u64_t read_pos;       // Consumer: async disk flusher
    FPV_C_ALIGNAS(64) uint64_t         dropped_bytes;  // Written only by producer on overflow
    uint8_t*                           data;           // Sub-slice of non-pageable DDR5 arena
    uint64_t                           capacity_bytes; // Power-of-2; 0 defaults to FPV_BBL_RING_BYTES
} FpvBlackboxRing;

static inline uint64_t FpvBlackboxCapacity(const FpvBlackboxRing* rb) {
    return (rb && rb->capacity_bytes != 0ULL) ? rb->capacity_bytes : (uint64_t)FPV_BBL_RING_BYTES;
}

static inline void FpvBlackboxRingInit(FpvBlackboxRing* rb, uint8_t* buffer, uint64_t capacity_pow2) {
    if (!rb) return;
    FPV_U64_STORE_RELAXED(&rb->write_pos, 0ULL);
    FPV_U64_STORE_RELAXED(&rb->read_pos, 0ULL);
    rb->dropped_bytes  = 0ULL;
    rb->data           = buffer;
    rb->capacity_bytes = (capacity_pow2 != 0ULL) ? capacity_pow2 : (uint64_t)FPV_BBL_RING_BYTES;
}

static inline uint64_t FpvBlackboxAvailableBytes(const FpvBlackboxRing* rb) {
    if (!rb || !rb->data) return 0ULL;
    const uint64_t w = FPV_U64_LOAD_ACQUIRE(&rb->write_pos);
    const uint64_t r = FPV_U64_LOAD_RELAXED(&rb->read_pos);
    return (w >= r) ? (w - r) : 0ULL;
}

static inline bool FpvBlackboxWriteBytes(FpvBlackboxRing* rb, const uint8_t* src, uint32_t len) {
    if (!rb || !rb->data || (!src && len > 0u)) return false;
    if (len == 0u) return true;

    const uint64_t cap  = FpvBlackboxCapacity(rb);
    const uint64_t mask = cap - 1ULL;
    const uint64_t w    = FPV_U64_LOAD_RELAXED(&rb->write_pos);
    const uint64_t r    = FPV_U64_LOAD_ACQUIRE(&rb->read_pos);

    if ((w - r) + (uint64_t)len > cap) {
        rb->dropped_bytes += (uint64_t)len;
        return false;
    }

    const uint64_t off   = w & mask;
    const uint64_t first = cap - off;
    if ((uint64_t)len <= first) {
        memcpy(rb->data + off, src, (size_t)len);
    } else {
        memcpy(rb->data + off, src, (size_t)first);
        memcpy(rb->data, src + first, (size_t)((uint64_t)len - first));
    }

    FPV_U64_STORE_RELEASE(&rb->write_pos, w + (uint64_t)len);
    return true;
}

static inline uint32_t FpvBlackboxReadBytes(FpvBlackboxRing* rb, uint8_t* dst, uint32_t max_len) {
    if (!rb || !rb->data || !dst || max_len == 0u) return 0u;

    const uint64_t cap  = FpvBlackboxCapacity(rb);
    const uint64_t mask = cap - 1ULL;
    const uint64_t r    = FPV_U64_LOAD_RELAXED(&rb->read_pos);
    const uint64_t w    = FPV_U64_LOAD_ACQUIRE(&rb->write_pos);
    const uint64_t avail = (w >= r) ? (w - r) : 0ULL;
    if (avail == 0ULL) return 0u;

    const uint32_t to_read = (avail < (uint64_t)max_len) ? (uint32_t)avail : max_len;
    const uint64_t off     = r & mask;
    const uint64_t first   = cap - off;
    if ((uint64_t)to_read <= first) {
        memcpy(dst, rb->data + off, (size_t)to_read);
    } else {
        memcpy(dst, rb->data + off, (size_t)first);
        memcpy(dst + first, rb->data, (size_t)((uint64_t)to_read - first));
    }

    FPV_U64_STORE_RELEASE(&rb->read_pos, r + (uint64_t)to_read);
    return to_read;
}

// =============================================================================
// Portable Firmware Backend VTable (Betaflight SimITL / QUICKSILVER / Mock PID)
// =============================================================================
typedef struct FpvFirmwareVTable {
    void (*init)(const char* eeprom_path, FpvImuModel imu_model, FpvBlackboxRing* bbl_sink);
    void (*advance_clock_us)(uint64_t delta_us); // Exact integer us for SimITL BF::micros_passed
    void (*inject_imu_sample)(const float gyro_dps[3], const float acc_g[3],
                              float vbat_sag_v, float vbat_ocv_v, float ibat_a,
                              const float erpm[4]);
    void (*deliver_crsf_frame)(const FpvCrsfPacket* pkt, bool dropped);
    void (*run_scheduler_tick)(float out_motor_throttle_0_1[4]);
    void (*shutdown)(void); // Optional teardown hook (may be NULL)
    void* user_ctx;         // Optional backend opaque pointer (may be NULL)
} FpvFirmwareVTable;

// =============================================================================
// Exact Integer-Microsecond Multi-Rate 64 kHz -> 8 kHz / 3.2 kHz Scheduler
// =============================================================================
typedef struct FpvMultiRateScheduler {
    const FpvFirmwareVTable* fw;
    FpvImuModel              imu;
    uint32_t                 decim_factor;        // 8 (ICM-42688-P 8 kHz) or 20 (BMI270 3.2 kHz)
    uint64_t                 step_64k;
    uint64_t                 sim_time_ns;         // Exact integer ns (15,625 ns per 64 kHz sub-step)
    uint64_t                 reported_time_us;    // Cumulative us handed to BF::micros_passed (0 drift!)
    uint64_t                 next_crsf_rx_ns;     // Next asynchronous ELRS frame arrival timestamp [ns]
    uint32_t                 elrs_rate_hz;        // 125..1000 Hz configurable packet rate
    int32_t                  clock_drift_ppb;     // TX/RX crystal clock drift [parts-per-billion]
    uint64_t                 imu_ticks_dispatched;
    uint64_t                 crsf_frames_delivered;
    uint64_t                 crsf_frames_dropped;
} FpvMultiRateScheduler;

static inline uint32_t FpvImuDecimationFactor(FpvImuModel imu) {
    return (imu == FPV_IMU_BMI270_3P2KHZ) ? 20u : 8u;
}

static inline void FpvMultiRateSchedulerInit(
    FpvMultiRateScheduler* s,
    const FpvFirmwareVTable* fw,
    FpvImuModel imu,
    uint32_t elrs_rate_hz,
    int32_t clock_drift_ppb)
{
    if (!s) return;
    memset(s, 0, sizeof(*s));
    s->fw              = fw;
    s->imu             = imu;
    s->decim_factor    = FpvImuDecimationFactor(imu);
    s->elrs_rate_hz    = (elrs_rate_hz != 0u) ? elrs_rate_hz : 500u;
    s->clock_drift_ppb = clock_drift_ppb;
    s->next_crsf_rx_ns = 1000000000ULL / (uint64_t)s->elrs_rate_hz;
}

// Advances one 64 kHz (15,625 ns) physics sub-step:
//   1. Fires asynchronous ExpressLRS CRSF arrival gate (125..1000 Hz + drift + jitter + RF loss).
//   2. Fires exact integer-microsecond IMU/PID tick at 8 kHz (125 us) or 3.2 kHz (312/313 us).
static inline void StepMultiRateSitl64kHz(
    FpvMultiRateScheduler* s,
    const float aaf_gyro_dps[3],
    const float aaf_acc_g[3],
    float vbat_sag_v,
    float vbat_ocv_v,
    float ibat_a,
    const float erpm[4],
    const FpvCrsfPacket* latest_tx_state,
    int32_t jitter_ns,
    bool packet_survived_rf,
    float out_motors[4])
{
    if (!s) return;
    s->step_64k++;
    s->sim_time_ns += 15625ULL;

    // 1. Asynchronous ExpressLRS arrival gate (drives patched RX_FRAME_COMPLETE / RX_FRAME_DROPPED)
    if (s->sim_time_ns >= s->next_crsf_rx_ns) {
        const uint64_t rate_hz        = (s->elrs_rate_hz != 0u) ? (uint64_t)s->elrs_rate_hz : 500ULL;
        const uint64_t base_period_ns = 1000000000ULL / rate_hz;
        const int64_t  drift_ns       = ((int64_t)base_period_ns * (int64_t)s->clock_drift_ppb) / 1000000000LL;
        int64_t        step_ns        = (int64_t)base_period_ns + drift_ns + (int64_t)jitter_ns;
        if (step_ns < 100000LL) {
            step_ns = 100000LL; // Guard against extreme negative jitter underflow (100 us floor)
        }
        s->next_crsf_rx_ns += (uint64_t)step_ns;

        if (s->fw && s->fw->deliver_crsf_frame) {
            s->fw->deliver_crsf_frame(latest_tx_state, !packet_survived_rf);
        }
        if (packet_survived_rf) {
            s->crsf_frames_delivered++;
        } else {
            s->crsf_frames_dropped++;
        }
    }

    // 2. Integer-exact 8 kHz (D=8 -> 125 us) or 3.2 kHz (D=20 -> alternating 312/313 us) gyro latch
    const uint32_t decim = (s->decim_factor != 0u) ? s->decim_factor : FpvImuDecimationFactor(s->imu);
    if ((s->step_64k % (uint64_t)decim) == 0ULL) {
        const uint64_t target_us = s->sim_time_ns / 1000ULL;
        const uint64_t delta_us  = target_us - s->reported_time_us;
        s->reported_time_us      = target_us;
        s->imu_ticks_dispatched++;

        if (s->fw) {
            if (s->fw->advance_clock_us) {
                s->fw->advance_clock_us(delta_us);
            }
            if (s->fw->inject_imu_sample) {
                s->fw->inject_imu_sample(aaf_gyro_dps, aaf_acc_g, vbat_sag_v, vbat_ocv_v, ibat_a, erpm);
            }
            if (s->fw->run_scheduler_tick) {
                s->fw->run_scheduler_tick(out_motors);
            }
        }
    }
}

#ifdef __cplusplus
} // extern "C"
#endif

#endif // LIBFPV_HETERO_FIRMWARE_VTABLE_H
