// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// Lock-free 8 kHz .bbl Blackbox SPSC ring + async disk flusher and
// F9 Instant Rewind rolling 6-DOF/damage/wake snapshot ring inside the DDR5 arena.
#pragma once

#include "libfpv_hetero/firmware_vtable.h"
#include "libfpv_hetero/gpu_types.h"
#include "libfpv_hetero/types.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

namespace fpv::daemon {

// Compact 64-byte structured 8 kHz binary Blackbox record for fast lock-free logging
// (in addition to raw Betaflight .bbl byte streams written via FpvFirmwareVTable).
struct alignas(64) BlackboxFrame8kHz {
    uint32_t magic;           // 0x4C424246 ("FBBL")
    uint32_t loop_iteration;
    uint64_t time_us;
    int16_t  gyro_adc[3];     // 10 * deg/s
    int16_t  acc_smooth[3];   // 1000 * g
    int16_t  rc_cmd[4];       // Roll, Pitch, Yaw, Throttle
    uint16_t motor_cmd[4];    // [0..2000]
    uint16_t erpm[4];         // eRPM / 10
    uint16_t vbat_mv;
    int16_t  ibat_ca;         // Centi-amps (0.01 A)
    uint16_t flags;
    uint16_t crc16;
};

static_assert(sizeof(BlackboxFrame8kHz) == 64, "BlackboxFrame8kHz must be exactly 64 bytes");

uint16_t ComputeBlackboxFrameCrc16(const BlackboxFrame8kHz& frame) noexcept;

// =============================================================================
// Lock-Free 8 kHz .bbl SPSC Ring + Asynchronous File Writer
// =============================================================================
class AsyncBlackboxWriter {
public:
    AsyncBlackboxWriter() = default;
    ~AsyncBlackboxWriter();

    AsyncBlackboxWriter(const AsyncBlackboxWriter&) = delete;
    AsyncBlackboxWriter& operator=(const AsyncBlackboxWriter&) = delete;

    // Bind FpvBlackboxRing to an external non-pageable DDR5 arena slice (capacity must be pow2).
    bool initExternal(uint8_t* buffer, uint64_t capacity_pow2);

    // Allocate an owned heap backing buffer (convenient for standalone tests).
    bool initOwned(uint64_t capacity_pow2);

    // Exposes raw C11 FpvBlackboxRing* for FpvFirmwareVTable::init(..., bbl_sink).
    FpvBlackboxRing*       ring() noexcept { return &ring_; }
    const FpvBlackboxRing* ring() const noexcept { return &ring_; }

    // Producer-side lock-free writes (safe on CCD1 Core 8/9; zero syscalls)
    bool writeRaw(const uint8_t* src, uint32_t len) noexcept;
    bool writeFrame8kHz(const BlackboxFrame8kHz& frame) noexcept;

    // Starts background consumer thread flushing bytes sequentially to output_path.
    bool startAsyncFileWriter(const std::string& output_path, uint32_t flush_interval_ms = 5);

    // Stops background thread after draining all remaining unread bytes to disk.
    void stopAsyncFileWriter();

    // Direct synchronous drain (useful when async writer thread is not running).
    uint32_t drainTo(uint8_t* dst, uint32_t max_len) noexcept;

    bool     isAsyncRunning() const noexcept { return running_.load(std::memory_order_acquire); }
    uint64_t capacityBytes() const noexcept { return FpvBlackboxCapacity(&ring_); }
    uint64_t availableBytes() const noexcept { return FpvBlackboxAvailableBytes(&ring_); }
    uint64_t droppedBytes() const noexcept { return ring_.dropped_bytes; }
    uint64_t totalBytesFlushed() const noexcept { return total_flushed_.load(std::memory_order_acquire); }

private:
    void flusherLoop(void* file_handle, uint32_t flush_interval_ms);

    FpvBlackboxRing      ring_{};
    std::vector<uint8_t> owned_storage_;
    std::atomic<bool>    running_{false};
    std::atomic<bool>    stop_requested_{false};
    std::atomic<uint64_t> total_flushed_{0ULL};
    std::thread          flusher_thread_;
};

// =============================================================================
// F9 Instant Rewind Rolling State Snapshot Ring
// =============================================================================
struct alignas(64) RewindSnapshot {
    uint64_t             snapshot_index;
    uint64_t             sim_time_ns;
    DroneState6DOF       state;
    gpu::RfChannelState  rf_state;
    gpu::RotorWakeProbe64 wake_probe;
    Vec3f                ambient_wind_mps;
    uint32_t             valid;
    uint32_t             reserved[2];
};

static_assert(std::is_trivially_copyable_v<RewindSnapshot> && std::is_standard_layout_v<RewindSnapshot>);

class InstantRewindBuffer {
public:
    InstantRewindBuffer() = default;
    ~InstantRewindBuffer() = default;

    InstantRewindBuffer(const InstantRewindBuffer&) = delete;
    InstantRewindBuffer& operator=(const InstantRewindBuffer&) = delete;

    // Bind rolling snapshot storage to an external slice of the 2.0 GiB DDR5 arena.
    bool initExternal(void* memory, std::size_t bytes, uint32_t capture_hz = 200u);

    // Allocate owned rolling snapshot buffer for standalone tests.
    bool initOwned(std::size_t capacity_snapshots, uint32_t capture_hz = 200u);

    void clear() noexcept;

    // Unconditionally appends snapshot into the circular ring (O(1), overwrites oldest when full).
    void record(const RewindSnapshot& snap) noexcept;

    // Appends only if at least (1e9 / capture_hz) ns elapsed since the last recorded snapshot.
    bool recordIfDue(const RewindSnapshot& snap) noexcept;

    // Non-destructive preview (used while F9 is held to scrub backward smoothly).
    bool peekBackSeconds(double seconds_back, RewindSnapshot& out_snap) const noexcept;

    // Destructive rewind: restores snapshot closest to (latest - seconds_back) and trims future entries.
    bool rewindBySeconds(double seconds_back, RewindSnapshot& out_snap) noexcept;

    // Commits rewind to exact target timestamp (when F9 is released), trimming future entries.
    bool commitRewindTo(uint64_t target_sim_time_ns, RewindSnapshot& out_snap) noexcept;

    bool        empty() const noexcept { return count_ == 0; }
    std::size_t count() const noexcept { return count_; }
    std::size_t capacity() const noexcept { return capacity_; }
    uint32_t    captureHz() const noexcept { return capture_hz_; }
    uint64_t    oldestSimTimeNs() const noexcept;
    uint64_t    latestSimTimeNs() const noexcept;
    double      historyDurationSeconds() const noexcept;

private:
    const RewindSnapshot& atLogical(std::size_t logical_idx) const noexcept;
    std::size_t           findNearestLogicalIndex(uint64_t target_sim_time_ns) const noexcept;

    RewindSnapshot*             slots_               = nullptr;
    std::vector<RewindSnapshot> owned_slots_;
    std::size_t                 capacity_            = 0;
    std::size_t                 head_                = 0; // Index of oldest valid entry
    std::size_t                 count_               = 0; // Number of valid entries [0..capacity_]
    uint32_t                    capture_hz_          = 200u;
    uint64_t                    capture_interval_ns_ = 5000000ULL;
    uint64_t                    last_recorded_ns_    = 0ULL;
    uint64_t                    next_snapshot_idx_   = 1ULL;
};

} // namespace fpv::daemon
